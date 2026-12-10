"""Megatron layer spec for Moonlight-16B-A3B (MLA without query compression), passed as --spec moonlight_spec get_moonlight_spec.

With q_lora_rank=None and --qk-layernorm, this Megatron's QKNormConfigResolver swaps linear_q_proj for a fused
RMSNorm+linear (an extra "Q norm" on the already input-normed hidden states). DeepSeek-V2-Lite / Moonlight have no such
norm: HF applies q_proj directly to input_layernorm's output and normalizes only the KV latent (kv_a_layernorm, which
Megatron fuses into linear_kv_up_proj). The extra norm would change the model and has no HF weight to load, so this
spec keeps the resolver's choices except linear_q_proj, which stays the spec's plain column-parallel linear.
"""
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.mla_qk_norm_config import QKNormConfigResolver
from megatron.core.transformer.multi_latent_attention import MLASelfAttention


class MoonlightMLASelfAttention(MLASelfAttention):
    def _resolve_qk_norm_config(self, submodules):
        resolved = QKNormConfigResolver(self.config, submodules).resolve()
        if self.config.q_lora_rank is None:
            assert submodules.linear_q_proj is not None
            resolved['linear_q_proj'] = submodules.linear_q_proj
        return resolved


def get_moonlight_spec(args, config, vp_stage):
    kwargs = {'use_transformer_engine': True}
    if vp_stage is not None:
        kwargs['vp_stage'] = vp_stage
    spec = get_gpt_decoder_block_spec(config, **kwargs)
    # Dense and MoE layers share ModuleSpec objects, so swap each distinct attention spec once.
    for layer in spec.layer_specs:
        attn = layer.submodules.self_attention
        if attn.module is MLASelfAttention:
            attn.module = MoonlightMLASelfAttention
    kinds = {layer.submodules.self_attention.module for layer in spec.layer_specs}
    assert kinds == {MoonlightMLASelfAttention}, f'unexpected attention modules {kinds}'
    return spec
