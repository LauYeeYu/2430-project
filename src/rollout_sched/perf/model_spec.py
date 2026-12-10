"""Architecture numbers of a decoder-only transformer, read from a HF config.

Dense models, and DeepSeek-V2/V3-style models (e.g. Moonlight-16B-A3B) with mixture-of-experts
(MoE) MLPs after ``first_dense_layers`` dense ones and multi-head latent attention (MLA). The
MoE and MLA fields are 0 for a dense model with standard attention.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    hidden: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate: int  # dense MLP (MoE models: of the first_dense_layers)
    vocab: int
    dtype_bytes: int = 2
    # MoE: routed experts, active ones per token, shared experts, one expert's MLP width
    n_experts: int = 0
    experts_per_tok: int = 0
    n_shared_experts: int = 0
    moe_intermediate: int = 0
    first_dense_layers: int = 0
    # MLA: KV latent and decoupled RoPE key (both cached), per-head no-RoPE query/key and value
    kv_lora_rank: int = 0
    qk_rope_dim: int = 0
    qk_nope_dim: int = 0
    v_head_dim: int = 0
    q_lora_rank: int = 0  # 0: queries projected from the hidden state directly

    @classmethod
    def from_hf_config(cls, path: str | Path, name: str | None = None) -> "ModelSpec":
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        cfg = json.loads(path.read_text())
        hidden = cfg["hidden_size"]
        n_q = cfg["num_attention_heads"]
        moe, mla = cfg.get("n_routed_experts") or 0, cfg.get("kv_lora_rank") or 0
        if moe and cfg.get("moe_layer_freq", 1) != 1:
            raise ValueError("MoE layers interleaved with dense ones are not modeled")
        return cls(
            name=name or cfg.get("_name_or_path") or path.parent.name,
            n_layers=cfg["num_hidden_layers"],
            hidden=hidden,
            n_q_heads=n_q,
            n_kv_heads=cfg.get("num_key_value_heads", n_q),
            head_dim=cfg.get("head_dim") or hidden // n_q,
            intermediate=cfg["intermediate_size"],
            vocab=cfg["vocab_size"],
            n_experts=moe,
            experts_per_tok=cfg["num_experts_per_tok"] if moe else 0,
            n_shared_experts=(cfg.get("n_shared_experts") or 0) if moe else 0,
            moe_intermediate=cfg["moe_intermediate_size"] if moe else 0,
            first_dense_layers=cfg.get("first_k_dense_replace", 0) if moe else 0,
            kv_lora_rank=mla,
            qk_rope_dim=cfg["qk_rope_head_dim"] if mla else 0,
            qk_nope_dim=cfg["qk_nope_head_dim"] if mla else 0,
            v_head_dim=cfg["v_head_dim"] if mla else 0,
            q_lora_rank=(cfg.get("q_lora_rank") or 0) if mla else 0,
        )

    @property
    def moe(self) -> bool:
        return self.n_experts > 0

    @property
    def mla(self) -> bool:
        return self.kv_lora_rank > 0

    @property
    def moe_layers(self) -> int:
        return self.n_layers - self.first_dense_layers if self.moe else 0

    def shard(self, tp: int) -> "ModelSpec":
        """What one of ``tp`` tensor-parallel ranks holds: attention heads, MLP columns (of
        the dense MLP, of every expert and of the shared experts; no expert parallelism) and
        vocabulary split ``tp`` ways; KV heads are replicated when there are fewer than
        ``tp``, and MLA's latent KV always is."""
        if tp == 1:
            return self
        if self.n_q_heads % tp or self.intermediate % tp or self.moe_intermediate % tp:
            raise ValueError(f"{self.name} does not split {tp} ways")
        return replace(self, n_q_heads=self.n_q_heads // tp,
                       n_kv_heads=max(1, self.n_kv_heads // tp),
                       intermediate=self.intermediate // tp,
                       moe_intermediate=self.moe_intermediate // tp, vocab=-(-self.vocab // tp))

    # Linear layers of one dense transformer block as (N, K): out = x[T, K] @ W[K, N].
    @property
    def layer_gemms(self) -> list[tuple[int, int]]:
        h, d = self.hidden, self.head_dim
        return [
            ((self.n_q_heads + 2 * self.n_kv_heads) * d, h),  # qkv_proj
            (h, self.n_q_heads * d),  # o_proj
            (2 * self.intermediate, h),  # gate_up_proj
            (h, self.intermediate),  # down_proj
        ]

    @property
    def layer_params(self) -> int:
        return sum(n * k for n, k in self.layer_gemms)

    @property
    def gemms(self) -> list[tuple[int, int, int]]:
        """Every dense GEMM of the model as (N, K, layers it runs in); routed experts are not
        included. MLA's per-head up-projections of the latent (w_kc, w_vc) come third and
        fourth, as batched GEMMs on the queries (absorbed) or on the cached tokens (MHA)."""
        if not (self.moe or self.mla):
            return [(n, k, self.n_layers) for n, k in self.layer_gemms]
        h, L, hq = self.hidden, self.n_layers, self.n_q_heads
        if self.mla:
            r, rope, qk = self.kv_lora_rank, self.qk_rope_dim, self.qk_nope_dim + self.qk_rope_dim
            q_in = self.q_lora_rank or h
            attn = [(hq * qk, q_in, L),  # q_proj, or q_b_proj after q_a_proj
                    (r + rope + self.q_lora_rank, h, L),  # kv_a_proj_with_mqa (+ q_a_proj)
                    (hq * r, self.qk_nope_dim, L),  # w_kc
                    (hq * self.v_head_dim, r, L),  # w_vc
                    (h, hq * self.v_head_dim, L)]  # o_proj
        else:
            attn = [(n, k, L) for n, k in self.layer_gemms[:2]]
        dense, moe = self.n_layers - self.moe_layers, self.moe_layers
        shared = self.n_shared_experts * self.moe_intermediate
        return attn + [(2 * self.intermediate, h, dense), (h, self.intermediate, dense),
                       (2 * shared, h, moe), (h, shared, moe),  # shared experts
                       (self.n_experts, h, moe)]  # router

    @property
    def expert_params(self) -> int:
        """Weights of one routed expert (gate, up and down projections)."""
        return 3 * self.moe_intermediate * self.hidden

    @property
    def kv_bytes_per_token(self) -> int:
        """KV-cache bytes per token summed over all layers (MLA: the latent and RoPE key,
        the same on every tensor-parallel rank)."""
        if self.mla:
            return self.n_layers * (self.kv_lora_rank + self.qk_rope_dim) * self.dtype_bytes
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * self.dtype_bytes
