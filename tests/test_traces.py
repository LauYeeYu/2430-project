from rollout_sched.traces import TraceEntry, read_traces, write_traces


def test_roundtrip(tmp_path):
    entries = [
        TraceEntry(epoch=0, step=0, prompt_id="p0", prompt_len=128, output_lens=(512, 2048, 97)),
        TraceEntry(epoch=1, step=5, prompt_id="p0", prompt_len=128, output_lens=(640, 1800, 120)),
    ]
    path = tmp_path / "traces.jsonl"
    write_traces(path, entries)
    assert list(read_traces(path)) == entries
