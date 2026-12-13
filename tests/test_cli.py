from __future__ import annotations

import json

import pytest

from talent_scout import cli
from talent_scout.config import ConfigError, Settings

from conftest import FakeJobsClient, FakeModels


@pytest.fixture
def offline_cli(monkeypatch, settings):
    """Route the CLI to the offline fakes and the per-test settings."""
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, require_keys=True: settings))
    monkeypatch.setattr("talent_scout.llm.LangChainModels", lambda *a, **k: FakeModels())
    monkeypatch.setattr("talent_scout.adzuna.AdzunaClient", lambda *a, **k: FakeJobsClient())


def _write(tmp_path, data) -> str:
    path = tmp_path / "answers.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    "content,message",
    [
        ('["Software", "approve"]', "JSON object"),
        ('{"clarify": ["Software"]}', "unknown keys"),
        ("{not json", "not valid JSON"),
    ],
)
def test_load_answers_rejects_bad_files(tmp_path, content, message):
    path = tmp_path / "answers.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        cli.load_answers(path)


def test_load_answers_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        cli.load_answers(tmp_path / "missing.json")


def test_load_answers_wraps_single_replies(tmp_path):
    path = _write(tmp_path, {"clarification": "Software, Austin", "plan_review": "approve"})
    assert cli.load_answers(cli.Path(path)) == {"clarification": ["Software, Austin"], "plan_review": ["approve"]}


def test_scripted_replies_never_cross_pause_types():
    respond = cli._scripted({"clarification": ["Software engineer, Austin"]})
    # No plan reply in the file: the plan is approved, and the clarification reply is not consumed.
    assert respond({"type": "plan_review", "plan": {}}) == ("approve", "default")
    assert respond({"type": "clarification", "round": 1, "questions": ["a", "b"]}) == (
        "Software engineer, Austin",
        "answers_file",
    )
    # An extra clarifying round the file did not anticipate gets an empty reply, never a plan answer.
    assert respond({"type": "clarification", "round": 2, "questions": ["c"]}) == ("", "default")
    with pytest.raises(RuntimeError):
        respond({"type": "something_else"})


def test_cli_answers_file_end_to_end(tmp_path, offline_cli):
    answers = _write(
        tmp_path, {"clarification": ["Software engineer, in the Austin metro area only"], "plan_review": ["approve"]}
    )
    out = tmp_path / "out"
    assert cli.main(["run", "Engineer, Texas", "--answers-file", answers, "--out", str(out)]) == 0
    transcript = json.loads((out / "transcript.json").read_text(encoding="utf-8"))
    assert [(p["pause"]["type"], p["source"]) for p in transcript["pauses"]] == [
        ("clarification", "answers_file"),
        ("plan_review", "answers_file"),
    ]
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert brief["role"] == "Software Engineer"
    assert brief["run_notes"]["questions_and_answers"][0]["answer"].startswith("Software engineer")
    assert (out / "brief.md").read_text(encoding="utf-8").startswith("# Talent Market Brief")


def test_cli_without_terminal_runs_until_a_pause(tmp_path, offline_cli, capsys):
    # pytest's stdin is not a terminal. A run that never pauses must still succeed...
    assert cli.main(["run", "Data Analyst, Bangalore", "--auto-approve-plan"]) == 0
    # ...and a run that pauses must stop with a clear instruction instead of hanging.
    assert cli.main(["run", "Engineer, Texas"]) == 1
    assert "--answers-file" in capsys.readouterr().err


def test_cli_warns_when_the_llm_quota_runs_out(tmp_path, offline_cli, monkeypatch, capsys):
    from talent_scout.schemas import BriefNarrative

    monkeypatch.setattr(
        "talent_scout.llm.LangChainModels",
        lambda *a, **k: FakeModels(fail_schemas={BriefNarrative: "429 RESOURCE_EXHAUSTED"}),
    )
    assert cli.main(["run", "Data Analyst, Bangalore", "--auto-approve-plan"]) == 0
    assert "daily quota" in capsys.readouterr().err
