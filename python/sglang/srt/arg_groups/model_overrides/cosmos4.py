from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import attn_dp_enabled_of

_ATTENTION_BACKENDS = ("triton", "trtllm_mha", "fa3", "fa4")


@_register_for("Cosmos4ForCausalLM")
def _cosmos4_overrides(server_args, hf_config):
    cfg = resolving_view(server_args)
    if (
        cfg.moe_a2a_backend != "none"
        or attn_dp_enabled_of(cfg)
        or cfg.attn_cp_size > 1
        or cfg.dcp_size > 1
        or cfg.enable_prefill_cp
    ):
        raise ValueError(
            "Cosmos4 requires local MoE dispatch and tensor-parallel attention"
        )
    if cfg.moe_runner_backend not in ("auto", "triton"):
        raise ValueError("Cosmos4 requires the Triton MoE runner")

    overrides = {}
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "triton"

    requested = {
        backend
        for backend in (
            cfg.attention_backend,
            cfg.prefill_attention_backend,
            cfg.decode_attention_backend,
        )
        if backend is not None
    }
    if requested - set(_ATTENTION_BACKENDS):
        raise ValueError(
            f"Cosmos4 requires a sink-aware attention backend in {_ATTENTION_BACKENDS}"
        )
    if "trtllm_mha" in requested and len(requested) > 1:
        raise ValueError("Cosmos4 cannot mix trtllm_mha with another attention backend")
    if cfg.attention_backend is None:
        overrides["attention_backend"] = (
            "trtllm_mha" if "trtllm_mha" in requested else "triton"
        )
    return overrides
