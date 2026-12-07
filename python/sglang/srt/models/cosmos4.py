"""Inference for the Cosmos4 Ultra text checkpoint exported from Megatron."""

import re
from collections.abc import Iterable
from functools import partial

import torch
import torch.nn.functional as F
from sglang.srt.configs.cosmos4 import Cosmos4TextConfig
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
from sglang.srt.runtime_context import get_exec, get_parallel
from torch import nn

_QKV = re.compile(r"(model\.layers\.\d+\.self_attn)\.([qkv])_proj\.(weight|bias)")
_MLP = re.compile(
    r"(model\.layers\.\d+\.mlp(?:\.shared_expert)?)\.(gate|up)_proj\.weight"
)
_EXPERT = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(gate|up|down)_proj")


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # Megatron uses NeoX-style rotation with FP32 arithmetic and one final cast.
    first, second = x.float().chunk(2, dim=-1)
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin), dim=-1
    ).to(x.dtype)


class Cosmos4Attention(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, layer_id: int, prefix: str):
        super().__init__()
        self.tp_rank = get_parallel().attn_tp_rank
        self.head_dim = config.head_dim
        sliding = config.layer_types[layer_id] == "sliding_attention"
        self.use_rope = sliding or config.full_attention_rope
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=config.attention_bias,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.qkv_proj.q_proj_shard_size
        self.kv_size = self.qkv_proj.kv_proj_shard_size
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            parallel_group="attn_tp",
            prefix=add_prefix("o_proj", prefix),
        )
        self.q_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            if config.use_qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            if config.use_qk_norm
            else nn.Identity()
        )
        self.register_parameter("sink_logit", None)
        if config.use_attention_sinks:
            dtype = (
                torch.float32
                if get_exec().kernel.attention_backend == "trtllm_mha"
                else torch.bfloat16
            )
            self.sink_logit = nn.Parameter(
                torch.empty(self.num_heads, dtype=dtype), requires_grad=False
            )
            set_weight_attrs(self.sink_logit, {"weight_loader": self._load_sink})
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            # SGLang counts only the keys strictly to the left of the query.
            sliding_window_size=config.sliding_window - 1 if sliding else -1,
            prefix=add_prefix("attn", prefix),
        )

    def _load_sink(self, param: nn.Parameter, weight: torch.Tensor):
        start = self.tp_rank * self.num_heads
        default_weight_loader(param, weight.narrow(0, start, self.num_heads))

    def forward(self, hidden_states, cos, sin, forward_batch):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        num_tokens = hidden_states.shape[0]
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(
            num_tokens, self.num_heads, self.head_dim
        )
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(
            num_tokens, self.num_kv_heads, self.head_dim
        )
        if self.use_rope:
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        output = self.attn(
            q.reshape(num_tokens, self.q_size),
            k.reshape(num_tokens, self.kv_size),
            v.contiguous(),
            forward_batch,
            sinks=self.sink_logit,
        )
        output, _ = self.o_proj(output)
        return output


class Cosmos4Router(nn.Module):
    def __init__(self, config: Cosmos4TextConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size))
        self.expert_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            return torch.mm(x, self.weight.t(), out_dtype=torch.float32)
        return F.linear(x.float(), self.weight.float())


class Cosmos4MoE(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, layer_id: int, prefix: str):
        super().__init__()
        if (
            config.scoring_func != "sigmoid"
            or not config.router_bias_for_selection_only
        ):
            raise ValueError(
                "Cosmos4 requires sigmoid routing with a selection-only bias"
            )
        if config.num_shared_experts not in (0, 1):
            raise ValueError("Cosmos4 supports at most one shared expert")
        self.router = Cosmos4Router(config)
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            scoring_func=config.scoring_func,
            correction_bias=self.router.expert_bias,
        )
        self.latent_down_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            prefix=add_prefix("latent_down_proj", prefix),
        )
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            top_k=config.num_experts_per_tok,
            # The latent norm sees the sum across all expert shards.
            reduce_results=True,
            activation=config.hidden_act,
            routed_scaling_factor=config.routed_scaling_factor,
            prefix=add_prefix("experts", prefix),
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)
        self.latent_norm = (
            RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
            if config.use_latent_norm
            else nn.Identity()
        )
        self.latent_up_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("latent_up_proj", prefix),
        )
        self.shared_expert = (
            Qwen2MoeMLP(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                config.hidden_act,
                prefix=add_prefix("shared_expert", prefix),
            )
            if config.num_shared_experts
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routing = self.topk(hidden_states, self.router(hidden_states))
        latent, _ = self.latent_down_proj(hidden_states)
        routed = self.experts(latent, routing)
        output, _ = self.latent_up_proj(self.latent_norm(routed))
        if self.shared_expert is not None:
            output = output + self.shared_expert(hidden_states)
        return output


class Cosmos4DecoderLayer(nn.Module):
    def __init__(self, idx: int, prefix: str, *, config: Cosmos4TextConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Cosmos4Attention(config, idx, add_prefix("self_attn", prefix))
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        mlp_prefix = add_prefix("mlp", prefix)
        self.mlp = (
            Qwen2MoeMLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_act,
                prefix=mlp_prefix,
            )
            if idx in config.mlp_only_layers
            else Cosmos4MoE(config, idx, mlp_prefix)
        )

    def forward(self, hidden_states, cos, sin, forward_batch):
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), cos, sin, forward_batch
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Cosmos4Model(nn.Module):
    def __init__(self, config: Cosmos4TextConfig, prefix: str):
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.embed_tokens = (
            VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("embed_tokens", prefix),
            )
            if self.pp_group.is_first_rank
            else PPMissingLayer()
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            partial(Cosmos4DecoderLayer, config=config),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        exponents = (
            torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
        )
        self.register_buffer(
            "inv_freq",
            1.0 / (float(config.rope_theta) ** exponents),
            persistent=False,
        )

    def forward(
        self, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
    ):
        if self.pp_group.is_first_rank:
            hidden_states = (
                self.embed_tokens(input_ids) if input_embeds is None else input_embeds
            )
        else:
            hidden_states = pp_proxy_tensors["hidden_states"]
        angles = positions.float().unsqueeze(-1) * self.inv_freq
        cos, sin = angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)
        for layer_id in range(self.start_layer, self.end_layer):
            hidden_states = self.layers[layer_id](
                hidden_states, cos, sin, forward_batch
            )
        if not self.pp_group.is_last_rank:
            return PPProxyTensors({"hidden_states": hidden_states})
        return self.norm(hidden_states)


class Cosmos4ForCausalLM(nn.Module):
    def __init__(
        self,
        config: Cosmos4TextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        if quant_config is not None or config.tie_word_embeddings:
            raise ValueError("Cosmos4 expects unquantized, untied model weights")
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.model = Cosmos4Model(config, add_prefix("model", prefix))
        self.lm_head = (
            ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
            )
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        self.logits_processor = LogitsProcessor(config)

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_attention_sliding_window_size(self):
        return self.config.sliding_window - 1

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ):
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )
        if not self.pp_group.is_last_rank:
            return hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        shards = {}
        for name, weight in weights:
            layer = get_layer_id(name)
            if layer is not None and not self.start_layer <= layer < self.end_layer:
                continue
            if (
                name.startswith("model.embed_tokens.")
                and not self.pp_group.is_first_rank
            ):
                continue
            if (
                name.startswith(("model.norm.", "lm_head."))
                and not self.pp_group.is_last_rank
            ):
                continue
            if match := _QKV.fullmatch(name):
                prefix, shard, kind = match.groups()
                target = f"{prefix}.qkv_proj.{kind}"
                param = params[target]
                param.weight_loader(param, weight, shard)
                shards.setdefault(target, set()).add(shard)
                if shards[target] == {"q", "k", "v"}:
                    loaded.add(target)
            elif match := _MLP.fullmatch(name):
                prefix, part = match.groups()
                target = f"{prefix}.gate_up_proj.weight"
                param = params[target]
                param.weight_loader(param, weight, 0 if part == "gate" else 1)
                shards.setdefault(target, set()).add(part)
                if shards[target] == {"gate", "up"}:
                    loaded.add(target)
            elif match := _EXPERT.fullmatch(name):
                prefix, part = match.groups()
                shard = {"gate": "w1", "up": "w3", "down": "w2"}[part]
                target = f"{prefix}.{'w2' if part == 'down' else 'w13'}_weight"
                experts = self.get_submodule(prefix)
                param = params[target]
                latent_size = self.config.moe_latent_size
                expert_width = self.config.moe_intermediate_size
                expert_shape = (
                    (latent_size, expert_width)
                    if part == "down"
                    else (expert_width, latent_size)
                )
                expected_shape = (self.config.num_experts, *expert_shape)
                if weight.shape != expected_shape:
                    raise ValueError(
                        f"Invalid Cosmos4 expert stack {name}: "
                        f"expected {expected_shape}, got {tuple(weight.shape)}"
                    )
                for expert_id, expert_weight in enumerate(weight.unbind(0)):
                    experts.weight_loader(
                        param, expert_weight, target, shard, expert_id
                    )
                shards.setdefault(target, set()).add(part)
                if shards[target] in ({"down"}, {"gate", "up"}):
                    loaded.add(target)
            else:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        missing = params.keys() - loaded
        if missing:
            raise ValueError(
                f"Missing {len(missing)} Cosmos4 parameters: {sorted(missing)[:8]}"
            )
        return loaded


EntryClass = Cosmos4ForCausalLM
