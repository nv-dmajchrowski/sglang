from transformers import PretrainedConfig


class Cosmos4TextConfig(PretrainedConfig):
    model_type = "cosmos4_text"

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=13824,
        num_hidden_layers=94,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        use_qk_norm=True,
        attention_bias=False,
        sliding_window=512,
        full_attention_interval=6,
        full_attention_rope=False,
        layer_types=None,
        rope_theta=10000.0,
        use_attention_sinks=True,
        mlp_only_layers=None,
        moe_intermediate_size=1536,
        moe_latent_size=2048,
        use_latent_norm=True,
        num_experts=512,
        num_experts_per_tok=16,
        num_shared_experts=1,
        shared_expert_intermediate_size=1536,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        router_bias_for_selection_only=True,
        tie_word_embeddings=False,
        **kwargs,
    ):
        kwargs.setdefault("architectures", ["Cosmos4ForCausalLM"])
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.use_qk_norm = use_qk_norm
        self.attention_bias = attention_bias
        self.sliding_window = sliding_window
        self.full_attention_interval = full_attention_interval
        self.full_attention_rope = full_attention_rope
        self.rope_theta = rope_theta
        self.use_attention_sinks = use_attention_sinks
        self.learnable_sink = use_attention_sinks
        self.mlp_only_layers = [0] if mlp_only_layers is None else mlp_only_layers
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.use_latent_norm = use_latent_norm
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.router_bias_for_selection_only = router_bias_for_selection_only

        if layer_types is None:
            layer_types = [
                (
                    "full_attention"
                    if layer % full_attention_interval == 0
                    else "sliding_attention"
                )
                for layer in range(1, num_hidden_layers + 1)
            ]
        if len(layer_types) != num_hidden_layers or set(layer_types) - {
            "full_attention",
            "sliding_attention",
        }:
            raise ValueError(
                "Cosmos4 layer_types must specify one attention type per layer"
            )
        self.layer_types = layer_types
