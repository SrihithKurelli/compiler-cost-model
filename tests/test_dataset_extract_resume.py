from pathlib import Path

import pytest

from looper_cost_model.data import dataset


class _Queue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)

    def get(self):
        return self.items.pop(0)


class _Manager:
    def Queue(self):
        return _Queue()


class _Process:
    def __init__(self, target, args, fail_worker=None):
        self.target = target
        self.args = args
        self.fail_worker = fail_worker
        self.exitcode = None

    def start(self):
        pass

    def join(self):
        worker_id, _, cache_dir = self.args[0].items[0]
        if worker_id == self.fail_worker:
            # Simulate a runner interruption after a partial shard was flushed.
            Path(cache_dir, f"shard_{worker_id}_0.pkl").write_bytes(b"partial")
            self.exitcode = 143
            return
        self.target(*self.args)
        self.exitcode = 0


class _Context:
    def __init__(self, fail_worker=None):
        self.fail_worker = fail_worker

    def Manager(self):
        return _Manager()

    def Process(self, target, args):
        return _Process(target, args, self.fail_worker)


def test_extract_features_resumes_only_incomplete_worker(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    programs = {f"program_{i}": {"program_name": f"program_{i}"} for i in range(4)}
    monkeypatch.setattr(dataset, "_load_programs", lambda _: dict(programs))

    def fake_worker(input_q, output_q):
        worker_id, _, cache_dir = input_q.get()
        Path(cache_dir, f"shard_{worker_id}_0.pkl").write_bytes(b"complete")
        Path(cache_dir, f"worker_{worker_id}.done").write_text("complete\\n")

    monkeypatch.setattr(dataset, "_extract_worker", fake_worker)
    contexts = iter([_Context(fail_worker=1), _Context()])
    monkeypatch.setattr(dataset.multiprocessing, "get_context", lambda _: next(contexts))

    with pytest.raises(RuntimeError, match="incomplete_workers"):
        dataset.extract_features("unused.jsonl.gz", cache, nb_workers=2, seed=42)

    assert (cache / "worker_0.done").is_file()
    assert not (cache / "worker_1.done").exists()

    dataset.extract_features("unused.jsonl.gz", cache, nb_workers=2, seed=42)

    assert (cache / "worker_0.done").is_file()
    assert (cache / "worker_1.done").is_file()
    assert (cache / "shard_0_0.pkl").read_bytes() == b"complete"
    assert (cache / "shard_1_0.pkl").read_bytes() == b"complete"


def test_extract_features_rejects_zero_workers(tmp_path):
    with pytest.raises(ValueError, match="nb_workers"):
        dataset.extract_features("unused.jsonl.gz", tmp_path, nb_workers=0)
