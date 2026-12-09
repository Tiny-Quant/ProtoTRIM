"""Step 9B: verify CLI-to-runner wiring without training any model.

The actual `runner.run_and_save` integration has already been tested in 9A.2.
This suite tests only CLI parsing, config loading, and argument forwarding.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prototrim2 import cli


@pytest.fixture
def stub_run(monkeypatch, tmp_path):
    sentinel_config = SimpleNamespace(test_sentinel="config loaded")
    completed = tmp_path / "runs" / "ba2motifs" / "run-id"
    received = {"configs": [], "runs": []}

    def load_config_stub(path):
        received["configs"].append(path)
        return sentinel_config

    def run_stub(config, **kwargs):
        assert config is sentinel_config
        received["runs"].append(kwargs)
        return completed

    monkeypatch.setattr(cli, "load_config", load_config_stub)
    monkeypatch.setattr(cli, "run_and_save", run_stub)
    return received, completed


def test_run_loads_config_and_invokes_atomic_runner_once(stub_run, capsys):
    calls, completed = stub_run
    assert cli.main(["run", "--config", "configs/experiments/demo.yaml"]) == 0
    assert calls["configs"] == ["configs/experiments/demo.yaml"]
    assert calls["runs"] == [
        {"split": None, "progress": None, "cpu_threads": None}
    ]
    assert str(completed) in capsys.readouterr().out


def test_archived_train_command_remains_an_alias(stub_run):
    calls, _ = stub_run
    assert cli.main(["train", "--config", "example.yaml"]) == 0
    assert len(calls["runs"]) == 1


def test_optional_split_is_loaded_and_forwarded(stub_run, tmp_path):
    calls, _ = stub_run
    split = {"train_ids": ["a"], "test_ids": ["b"]}
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    assert cli.main([
        "run", "--config", "example.yaml", "--split", str(split_file),
        "--no-progress", "--cpu-threads", "2",
    ]) == 0
    assert calls["runs"] == [
        {"split": split, "progress": False, "cpu_threads": 2}
    ]


@pytest.mark.parametrize("bad_threads", ["0", "-1"])
def test_invalid_thread_count_rejected_before_running(stub_run, bad_threads):
    calls, _ = stub_run
    with pytest.raises(SystemExit) as exception:
        cli.main(["run", "--config", "example.yaml", "--cpu-threads", bad_threads])
    assert exception.value.code == 2
    assert calls["configs"] == []
    assert calls["runs"] == []


def test_run_help_lists_required_arguments(capsys):
    with pytest.raises(SystemExit) as exception:
        cli.main(["run", "--help"])
    assert exception.value.code == 0
    text = capsys.readouterr().out
    assert "--config" in text
    assert "--cpu-threads" in text


def test_missing_config_rejected_before_running(stub_run):
    calls, _ = stub_run
    with pytest.raises(SystemExit) as exception:
        cli.main(["run"])
    assert exception.value.code == 2
    assert calls["configs"] == []
    assert calls["runs"] == []
