"""Megatron model args for moonshotai/Moonlight-16B-A3B (DeepseekV3ForCausalLM layout).

Not shipped in Miles' scripts/models; the recipe points model_args_utils at this directory. Derived from Miles'
deepseek-v3.py with Moonlight's config.json: 27 layers (layer 0 dense), hidden 2048, 16 heads of MLA without query
compression (q_lora_rank null: Megatron's linear_q_proj = HF q_proj), kv_lora_rank 512, plain RoPE (rope_scaling
null, theta 5e4), 64 routed experts (top 6, width 1408) + 2 shared experts (2816), sigmoid scores with expert bias
(noaux_tc), one group (no group-limited routing), routed scaling 2.446, normalized top-k, vocab 163840, untied.
"""
from model_args_utils import moe_layer_freq

NUM_LAYERS = 27
FIRST_K_DENSE_REPLACE = 1


def model_args() -> str:
    return (
        "--disable-bias-linear "
        f"--num-layers {NUM_LAYERS} "
        "--hidden-size 2048 "
        "--ffn-hidden-size 11264 "
        "--num-attention-heads 16 "
        "--kv-channels 128 "
        "--normalization RMSNorm "
        "--norm-epsilon 1e-5 "
        "--position-embedding-type rope "
        "--rope-type rope "
        "--rotary-base 50000 "
        "--no-rope-fusion "
        "--swiglu "
        "--untie-embeddings-and-output-weights "
        "--vocab-size 163840 "
        "--multi-latent-attention "
        "--kv-lora-rank 512 "
        "--qk-head-dim 128 "
        "--qk-pos-emb-head-dim 64 "
        "--v-head-dim 128 "
        "--qk-layernorm "
        # plain linear_q_proj (no extra Q norm); moonlight_spec.py is on PYTHONPATH (recipe dir)
        "--spec moonlight_spec get_moonlight_spec "
        "--attention-softmax-in-fp32 "
        # moe
        "--num-experts 64 "
        f"--moe-layer-freq {moe_layer_freq(nlayers=NUM_LAYERS, first_k_dense_replace=FIRST_K_DENSE_REPLACE)} "
        "--moe-ffn-hidden-size 1408 "
        "--moe-router-topk 6 "
        "--moe-shared-expert-intermediate-size 2816 "
        "--moe-router-pre-softmax "
        "--moe-router-score-function sigmoid "
        "--moe-router-enable-expert-bias "
        "--moe-router-load-balancing-type seq_aux_loss "
        "--moe-token-dispatcher-type alltoall "
        "--moe-aux-loss-coeff 0 "
        "--moe-router-bias-update-rate 0 "
        "--moe-grouped-gemm "
        "--moe-router-topk-scaling-factor 2.446 "
        "--moe-router-dtype fp32 "
        "--moe-permute-fusion "
    )
