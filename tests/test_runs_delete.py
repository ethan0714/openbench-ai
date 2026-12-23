"""Safe deletion of stored runs and repeat-group indexes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openbench import (
    DatasetLoader,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentManager,
    MockModelProvider,
)
from openbench.cli import main

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "reasoning" / "sample.jsonl"


@pytest.fixture
def runs(tmp_path):
    manager = ExperimentManager(tmp_path / "runs")
    dataset = DatasetLoader.load(str(DATASET), ids=["reasoning_001", "reasoning_002"])
    group = manager.execute_repeated(dataset, MockModelProvider(), 2,
                                     evaluation_config=EvaluationConfig(metric_names=["exact_match"]),
                                     execution_config=ExecutionConfig(use_cache=False))
    return manager, group


def test_delete_group_member_and_last_member_with_missing_index(runs):
    manager, group = runs
    first, last = [r.run_id for r in group.records]
    manager.delete_run(first)
    index_path = manager.root / f"{group.repeat_group_id}.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert [m["run_id"] for m in index["members"]] == [last]
    assert [r.run_id for r in manager.list_runs()] == [last]
    index_path.unlink()
    manager.delete_run(last)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["member_count"] == 0 and index["planned_repetitions"] == 2


def test_delete_single_run(tmp_path):
    manager = ExperimentManager(tmp_path / "runs")
    dataset = DatasetLoader.load(str(DATASET), ids=["reasoning_001"])
    record, _, _ = manager.execute_and_record(dataset, MockModelProvider(),
                                             evaluation_config=EvaluationConfig(metric_names=["exact_match"]),
                                             execution_config=ExecutionConfig(use_cache=False))
    manager.delete_run(record.run_id)
    assert not manager.list_runs()
    with pytest.raises(KeyError):
        manager.delete_run(record.run_id)


def test_delete_preflights_all_ids_and_requires_confirmation(runs, tmp_path, capsys, monkeypatch):
    manager, group = runs
    first, second = [r.run_id for r in group.records]
    args = ["runs", "delete", first, "--experiments-dir", str(manager.root)]
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    for bad in ("missing", "../outside"):
        assert main(["runs", "delete", first, bad, "--experiments-dir", str(manager.root), "--yes"]) == 1
        assert (manager.root / first).is_dir() and (outside / "keep.txt").is_file()
    assert main(["runs", "delete", first, first.removeprefix("run_"), "--experiments-dir", str(manager.root), "--yes"]) == 1
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(args) == 1
    assert (manager.root / first).is_dir()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    assert main(args) == 0
    assert (manager.root / first).is_dir()
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    assert main(args) == 0
    output = capsys.readouterr().out
    assert first in output and "Runs to delete:" in output
    assert not (manager.root / first).exists() and (manager.root / second).is_dir()
    assert main(["runs", "delete", second, "--experiments-dir", str(manager.root), "--yes"]) == 0
    assert not manager.list_runs()


def test_delete_rejects_link_to_directory(runs, tmp_path):
    manager, group = runs
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    link = manager.root / "run_link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    with pytest.raises(KeyError):
        manager.delete_run("run_link")
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (manager.root / group.records[0].run_id).is_dir()
