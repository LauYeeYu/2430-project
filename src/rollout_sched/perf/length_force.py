"""Make each request of a replay end at a recorded length, inside SGLang.

A replay must reproduce an RL rollout's response lengths without changing its sampling params:
``max_new_tokens`` stays the run's limit, so SGLang reserves memory as in the run, and there is
no ``ignore_eos`` (SGLang reserves a request's whole limit when it is set). ``ForceLength`` is a
custom logit processor (``--enable-custom-logit-processor``): at every step it masks the tokens
that would stop the request, and at the request's target length it leaves only one stop token,
so the request stops there. A target at ``max_new_tokens`` runs into the limit, like a
truncated response.

The index of the output token a row samples comes from the request's KV length,
``kv_committed_len - len(origin_input_ids) + 1``: SGLang sets it when it allocates the step
(prefill: the whole sequence; decode: one more token), before sampling. Two other counts are
wrong: ``len(output_ids)`` can lag a step under the overlap scheduler, and a counter kept in
``custom_params`` counts a token twice when a retraction drops a sampled token that was not yet
committed (SGLang samples it again after recomputing the request). A chunk of a chunked prefill
gives an index <= 0, where nothing is forced.

``install_inplace()`` (scheduler process) runs the processor on the logits in place when every
row of a batch uses it; SGLang would copy the logits out and back, a few hundred MB per step at
1,024 rows.
"""

import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

NEVER = -1  # target of a request that runs to max_new_tokens


def stop_ids(req) -> list[int]:
    """The tokens that end ``req`` (as in SGLang's ``Req._check_token_based_finish``)."""
    ids = set(req.eos_token_ids or ()) | set(req.sampling_params.stop_token_ids or ())
    tok = req.tokenizer
    if tok is not None:
        if tok.eos_token_id is not None:
            ids.add(tok.eos_token_id)
        ids |= set(getattr(tok, "additional_stop_token_ids", None) or ())
    return sorted(int(i) for i in ids)


def token_index(req) -> int:
    """1-based index of the output token that ``req`` samples in the current step."""
    return req.kv.kv_committed_len - len(req.origin_input_ids) + 1


def mask_and_force(logits: torch.Tensor, stops: list[int], force: list[int]) -> torch.Tensor:
    """In place: no row may sample a stop token, except the rows in ``force``, which must sample
    ``stops[0]``. Indexes with Python ints only, so nothing is copied to the GPU."""
    for s in stops:
        logits[:, s] = float("-inf")
    for i in force:
        logits[i] = float("-inf")
        logits[i, stops[0]] = 0.0
    return logits


class ForceLength(CustomLogitProcessor):
    """Rows' ``custom_params`` carry ``target``, the output length to end at (``NEVER``: none)."""

    def __call__(self, logits, custom_param_list=None):
        if not custom_param_list:
            return logits
        force, stops = [], None
        for i, p in enumerate(custom_param_list):
            if not p or "target" not in p:
                continue
            req = p["__req__"]
            if stops is None:
                stops = stop_ids(req)
            if token_index(req) == p["target"]:
                force.append(i)
        return mask_and_force(logits, stops, force) if stops else logits


def install_inplace() -> None:
    """Let SGLang's sampler run ``ForceLength`` on the whole logits tensor if every row uses it."""
    from sglang.srt.layers import sampler

    orig = sampler.apply_custom_logit_processor

    def apply(logits, info, num_tokens_in_batch: int = 1):
        entries = info.custom_logit_processor or {}
        if num_tokens_in_batch == 1 and len(entries) == 1:
            entry = next(iter(entries.values()))
            if isinstance(entry.processor, ForceLength) and len(entry.rows) == logits.shape[0]:
                entry.processor(logits, info.custom_params)
                return
        orig(logits, info, num_tokens_in_batch)

    sampler.apply_custom_logit_processor = apply
