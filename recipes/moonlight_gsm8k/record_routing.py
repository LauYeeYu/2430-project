"""Single-turn generate that records SGLang's routed experts without routing replay (R3).

Miles requests routing only with --use-rollout-routing-replay, which also makes the trainer replay it. This copy of
miles.rollout.generate_hub.single_turn.generate asks the engines for routing on training rollouts (the engines need
enable_return_routed_experts, set through --sglang-config record_routing_sglang.yaml) and moves it out of
sample.rollout_routed_experts, which the trainer would receive, into sample.metadata['routed_experts']: a uint8 array
[prompt + response tokens - 1, 48 layers, top-8] of expert ids (row i = the token at position i). sample.metadata
is written to rollout_data/<id>.pt (--save-rollout-data) and is not sent to the trainer, so training is unchanged.
Selected with --custom-generate-function-path record_routing.generate (recipe directory on PYTHONPATH).
"""
import numpy as np
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_prompt_ids_from_sample,
    compute_request_payload,
    compute_routing_headers,
    update_sample_from_response,
)
from miles.utils.http_utils import post
from miles.utils.types import Sample


async def generate(input: GenerateFnInput, url: str | None = None) -> GenerateFnOutput:
    args = input.args
    sample = input.sample
    sampling_params = input.sampling_params
    assert sample.status in {Sample.Status.PENDING, Sample.Status.ABORTED}, f"{sample.status=}"
    assert not args.use_rollout_routing_replay, 'record_routing is for runs without routing replay'
    assert len(sample.response) == 0, 'record_routing supports single-turn rollouts without partial-rollout resume'
    url = url or f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    payload, halt_status = compute_request_payload(
        args,
        input_ids=compute_prompt_ids_from_sample(input.state, sample),
        sampling_params=sampling_params,
        multimodal_inputs=sample.multimodal_inputs,
        evaluation=input.evaluation,
        kv_cache_namespace=sample.kv_cache_namespace,
    )
    if payload is None:
        sample.status = halt_status
        return GenerateFnOutput(samples=sample)
    if not input.evaluation:
        payload['return_routed_experts'] = True

    output = await post(url, payload, headers=compute_routing_headers(args, sample))
    await update_sample_from_response(args, sample, payload=payload, output=output)

    routed = sample.rollout_routed_experts
    sample.rollout_routed_experts = None
    if not input.evaluation:
        if routed is None:
            raise RuntimeError('Engine returned no routed_experts: is enable_return_routed_experts set on the engines?')
        assert routed.max() < 256, 'expert ids must fit in uint8'
        sample.metadata = dict(sample.metadata or {}, routed_experts=np.ascontiguousarray(routed, dtype=np.uint8))
    return GenerateFnOutput(samples=sample)
