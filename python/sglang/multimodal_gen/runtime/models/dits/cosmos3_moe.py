# SPDX-License-Identifier: Apache-2.0
"""Sparse MoE MLP for the Cosmos3.5 DiT (UND and GEN pathways).

Semantics follow ``Cosmos3PackedSparseMoE`` in diffusers-cosmos3 (the I4 packed
checkpoint schema): FP32 router scores (softmax or sigmoid), top-k selection on
the scores plus an optional selection-only ``expert_bias``, top-k weights
renormalised to sum to one, SwiGLU experts, and an optional dense shared expert
(GEN pathway only) added to the routed output.

Expert weights are grouped ``[E, 2I, H]`` / ``[E, H, I]`` (gate then up on dim 1),
the layout sglang's Triton ``fused_experts`` expects. The checkpoint stores
``[E, H, 2I]`` / ``[E, I, H]``. The rank-local FSDP loader transposes each
rank's expert slice (``rank_local_source_permutation``); the streaming loader
gets a lazy transposed view from the transformer's
``preprocess_loaded_state_dict``. Experts are replicated across TP ranks (the
hidden states are already replicated after each attention all-reduce) and are
sharded on the expert dimension by FSDP/HSDP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.utils.common import add_prefix

ROUTER_ACTIVATIONS = ("softmax", "sigmoid")


@dataclass(frozen=True)
class Cosmos3MoEConfig:
    """Per-pathway MoE hyper-parameters."""

    num_experts: int
    top_k: int
    intermediate_size: int
    activation: str = "softmax"
    use_correction_bias: bool = False
    shared_expert_intermediate_size: int | None = None

    def __post_init__(self) -> None:
        if self.activation not in ROUTER_ACTIVATIONS:
            raise ValueError(
                f"Unsupported Cosmos3.5 router activation: {self.activation!r}"
            )
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(
                f"Invalid Cosmos3.5 MoE top_k={self.top_k} for "
                f"num_experts={self.num_experts}"
            )


def cosmos3_route(
    router_logits: torch.Tensor,
    top_k: int,
    activation: str,
    expert_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 renormalised top-k weights ``[T, k]`` and int32 ids ``[T, k]``.

    ``expert_bias`` only affects which experts are selected, never their weights.
    With softmax routing the bias is added to the raw logits (not the scores),
    exactly as the reference does.
    """
    logits = router_logits.to(torch.float32)
    scores = torch.sigmoid(logits) if activation == "sigmoid" else logits.softmax(-1)
    selection = scores
    if expert_bias is not None:
        selection = (scores if activation == "sigmoid" else logits) + expert_bias.to(
            torch.float32
        )
    topk_ids = torch.topk(selection, top_k, dim=-1).indices
    topk_weights = scores.gather(1, topk_ids)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids.to(torch.int32)


class Cosmos3SharedExpert(nn.Module):
    """Dense SwiGLU shared expert with the checkpoint-native fused gate/up."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Cosmos3GroupedExperts(nn.Module):
    """Grouped expert weights in the ``fused_experts`` layout."""

    # Checkpoint dims in parameter order: the rank-local FSDP loader reads only
    # this rank's experts in checkpoint layout and transposes that slice.
    CHECKPOINT_PERMUTATION = (0, 2, 1)

    def __init__(
        self, num_experts: int, hidden_size: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.w13_weight = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size),
            requires_grad=False,
        )
        for param in (self.w13_weight, self.w2_weight):
            set_weight_attrs(
                param, {"rank_local_source_permutation": self.CHECKPOINT_PERMUTATION}
            )

    def make_weights_contiguous_(self) -> None:
        """Materialize transposed checkpoint views loaded without FSDP sharding."""
        for name, param in self.named_parameters(recurse=False):
            if isinstance(param.data, DTensor) or param.is_contiguous():
                continue
            setattr(
                self,
                name,
                nn.Parameter(param.data.contiguous(), requires_grad=False),
            )

    def _forward_triton(
        self,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        topk_output = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=torch.empty(0, device=tokens.device),
        )
        runner_config = MoeRunnerConfig(
            num_experts=self.num_experts,
            num_local_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size_per_partition=self.intermediate_size,
            top_k=topk_ids.shape[1],
            activation="silu",
            is_gated=True,
            inplace=False,
            apply_router_weight_on_input=False,
            routed_scaling_factor=None,
            gate_up_interleaved=False,
        )
        return fused_experts(
            tokens.contiguous(),
            self.w13_weight,
            self.w2_weight,
            topk_output,
            runner_config,
        )

    def _forward_torch(
        self,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(tokens)
        for expert_idx in range(self.num_experts):
            token_idx, slot_idx = torch.where(topk_ids == expert_idx)
            if token_idx.numel() == 0:
                continue
            gate, up = F.linear(tokens[token_idx], self.w13_weight[expert_idx]).chunk(
                2, dim=-1
            )
            out = F.linear(F.silu(gate) * up, self.w2_weight[expert_idx])
            output.index_add_(
                0,
                token_idx,
                out * topk_weights[token_idx, slot_idx, None].to(out.dtype),
            )
        return output

    def forward(
        self,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        # A module call (not a parameter read) so an FSDP unit on the experts
        # gathers them only around the grouped GEMM.
        if tokens.is_cuda:
            return self._forward_triton(tokens, topk_weights, topk_ids)
        return self._forward_torch(tokens, topk_weights, topk_ids)


class Cosmos3SparseMoE(nn.Module):
    """Router + grouped experts (+ optional shared expert)."""

    def __init__(
        self,
        hidden_size: int,
        moe_config: Cosmos3MoEConfig,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = moe_config.num_experts
        self.top_k = moe_config.top_k
        self.intermediate_size = moe_config.intermediate_size
        self.activation = moe_config.activation

        # The router is tiny and numerically sensitive: never quantised.
        self.gate = ReplicatedLinear(
            hidden_size,
            self.num_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        # FP32 so the selection bias keeps its full precision regardless of the
        # model dtype the loader casts parameters to.
        self.register_buffer(
            "expert_bias",
            torch.zeros(self.num_experts, dtype=torch.float32)
            if moe_config.use_correction_bias
            else None,
            persistent=moe_config.use_correction_bias,
        )
        self.experts = Cosmos3GroupedExperts(
            self.num_experts, hidden_size, self.intermediate_size
        )
        self.shared_expert = (
            Cosmos3SharedExpert(
                hidden_size,
                moe_config.shared_expert_intermediate_size,
                prefix=add_prefix("shared_expert", prefix),
                quant_config=quant_config,
            )
            if moe_config.shared_expert_intermediate_size is not None
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, original_shape[-1])
        router_logits, _ = self.gate(tokens)
        topk_weights, topk_ids = cosmos3_route(
            router_logits, self.top_k, self.activation, self.expert_bias
        )
        out = self.experts(tokens, topk_weights, topk_ids).to(tokens.dtype)
        if self.shared_expert is not None:
            out = out + self.shared_expert(tokens)
        return out.reshape(original_shape)
