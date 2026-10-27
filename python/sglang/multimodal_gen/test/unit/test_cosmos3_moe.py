# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Cosmos3.5 sparse-MoE DiT pieces (CPU only)."""

import types

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.cosmos3video import (
    Cosmos3VideoArchConfig,
    _build_cosmos3_param_names_mapping,
)
from sglang.multimodal_gen.runtime.loader.rank_local_checkpoint import permute_shape
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.models.dits.cosmos3_moe import (
    Cosmos3GroupedExperts,
    Cosmos3MoEConfig,
    Cosmos3SparseMoE,
    cosmos3_route,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    compute_mrope_position_ids_sound,
)


def _map(name: str, use_moe: bool = True):
    fn = get_param_names_mapping(_build_cosmos3_param_names_mapping(True, use_moe))
    return fn(name)


# --- checkpoint key mapping (names from the Cosmos3.5 Ultra/Super index) ---


@pytest.mark.parametrize(
    "src,dst",
    [
        (
            "layers.3.mlp.experts.gate_up_proj",
            "language_model.layers.3.mlp.experts.w13_weight",
        ),
        (
            "layers.3.mlp.experts.down_proj",
            "language_model.layers.3.mlp.experts.w2_weight",
        ),
        ("layers.3.mlp.gate.weight", "language_model.layers.3.mlp.gate.weight"),
        (
            "layers.3.mlp_moe_gen.experts.gate_up_proj",
            "gen_layers.3.mlp.experts.w13_weight",
        ),
        (
            "layers.3.mlp_moe_gen.experts.down_proj",
            "gen_layers.3.mlp.experts.w2_weight",
        ),
        ("layers.3.mlp_moe_gen.gate.weight", "gen_layers.3.mlp.gate.weight"),
        ("layers.3.mlp_moe_gen.expert_bias", "gen_layers.3.mlp.expert_bias"),
        (
            "layers.3.mlp_moe_gen.shared_expert.gate_up_proj.weight",
            "gen_layers.3.mlp.shared_expert.gate_up_proj.weight",
        ),
        (
            "layers.3.mlp_moe_gen.shared_expert.down_proj.weight",
            "gen_layers.3.mlp.shared_expert.down_proj.weight",
        ),
    ],
)
def test_moe_checkpoint_keys_map_without_merging(src, dst):
    key, idx, total = _map(src)
    assert key == dst
    assert idx is None and total is None


def test_dense_mapping_unchanged_without_moe():
    key, idx, total = _map("layers.2.mlp_moe_gen.gate_proj.weight", use_moe=False)
    assert (key, idx, total) == ("gen_layers.2.mlp.gate_up_proj.weight", 0, 2)


def test_arch_config_rebuilds_mapping_from_use_moe():
    arch = Cosmos3VideoArchConfig()
    arch.use_moe = True
    arch.__post_init__()
    key, _, _ = get_param_names_mapping(arch.param_names_mapping)(
        "layers.0.mlp.experts.down_proj"
    )
    assert key == "language_model.layers.0.mlp.experts.w2_weight"


# --- router ---


def _reference_route(logits, top_k, activation, bias):
    # Cosmos3PackedSparseMoE.forward (diffusers-cosmos3), routing part.
    logits = logits.to(torch.float32)
    scores = (
        torch.sigmoid(logits) if activation == "sigmoid" else torch.softmax(logits, -1)
    )
    selection = scores
    if bias is not None:
        selection = (scores if activation == "sigmoid" else logits) + bias
    idx = torch.topk(selection, top_k, dim=-1).indices
    w = scores.gather(1, idx)
    return w / w.sum(dim=-1, keepdim=True), idx


@pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_router_matches_reference(activation, with_bias):
    torch.manual_seed(0)
    logits = torch.randn(64, 128, dtype=torch.bfloat16)
    bias = torch.randn(128) * 0.1 if with_bias else None
    w, ids = cosmos3_route(logits, 8, activation, bias)
    ref_w, ref_ids = _reference_route(logits, 8, activation, bias)
    assert w.dtype == torch.float32 and ids.dtype == torch.int32
    torch.testing.assert_close(ids.long(), ref_ids)
    torch.testing.assert_close(w, ref_w)
    torch.testing.assert_close(w.sum(-1), torch.ones(64))


def test_bias_changes_selection_not_weights():
    logits = torch.zeros(1, 4)
    logits[0, 0] = 1.0
    bias = torch.tensor([-10.0, 0.0, 0.0, 0.0])
    w, ids = cosmos3_route(logits, 1, "sigmoid", bias)
    assert ids.item() != 0
    assert w.item() == pytest.approx(1.0)


# --- experts (torch fallback vs the reference per-expert loop) ---


def test_grouped_experts_match_reference_packed_layout():
    torch.manual_seed(0)
    E, H, I, T, K = 8, 16, 12, 10, 2
    # Checkpoint layout, as stored by the I4 packed schema.
    gate_up = torch.randn(E, H, 2 * I)
    down = torch.randn(E, I, H)
    tokens = torch.randn(T, H)
    w, ids = cosmos3_route(torch.randn(T, E), K, "softmax", None)

    ref = torch.zeros_like(tokens)
    for e in range(E):
        t_idx, s_idx = torch.where(ids == e)
        if t_idx.numel() == 0:
            continue
        g, u = (tokens[t_idx] @ gate_up[e]).chunk(2, dim=-1)
        out = (torch.nn.functional.silu(g) * u) @ down[e]
        ref.index_add_(0, t_idx, out * w[t_idx, s_idx, None])

    # What preprocess_loaded_state_dict hands the model.
    experts = Cosmos3GroupedExperts(E, H, I)
    experts.w13_weight.data.copy_(gate_up.transpose(-2, -1))
    experts.w2_weight.data.copy_(down.transpose(-2, -1))
    got = experts(tokens, w, ids)
    torch.testing.assert_close(got, ref)


def test_rank_local_expert_permutation_matches_streaming_transpose():
    # The rank-local loader (param permutation) and the streaming loader
    # (preprocess transpose) must hand the grouped GEMM the same layout.
    E, H, I = 4, 6, 5
    with torch.device("meta"):
        experts = Cosmos3GroupedExperts(E, H, I)
    checkpoint = {
        "w13_weight": torch.randn(E, H, 2 * I),
        "w2_weight": torch.randn(E, I, H),
    }
    for name, stored in checkpoint.items():
        param = getattr(experts, name)
        permutation = param.rank_local_source_permutation
        assert permute_shape(tuple(stored.shape), permutation) == tuple(param.shape)
        torch.testing.assert_close(
            stored.permute(permutation), stored.transpose(-2, -1)
        )


def test_moe_config_validation():
    with pytest.raises(ValueError):
        Cosmos3MoEConfig(num_experts=4, top_k=8, intermediate_size=8)
    with pytest.raises(ValueError):
        Cosmos3MoEConfig(num_experts=4, top_k=2, intermediate_size=8, activation="relu")


# --- sound mRoPE with the 3.5 base compression factor (I4 test values) ---


def test_sound_mrope_base_tcf_matches_i4_sequence_packing_test():
    kwargs = dict(
        grid_t=4,
        temporal_offset=4,
        sound_latent_fps=24.0,
        device=torch.device("cpu"),
        base_fps=24.0,
        temporal_compression_factor_sound=1,
    )
    none_ids, _ = compute_mrope_position_ids_sound(**kwargs)
    four_ids, _ = compute_mrope_position_ids_sound(
        **kwargs, sound_base_temporal_compression_factor=4
    )
    torch.testing.assert_close(none_ids[0], torch.tensor([4.0, 5.0, 6.0, 7.0]))
    torch.testing.assert_close(four_ids[0], torch.tensor([4.0, 4.25, 4.5, 4.75]))
