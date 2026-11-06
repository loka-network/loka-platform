"""The git compressor, run against a real repository built for the purpose.

Two things are being checked and only one of them is about the summary being useful. The other
is that the material it was computed over does not come with it: the commit messages, the
author's name and address, and the file contents all exist in the repository below and none of
them may appear in what would be posted. That is the boss's written line — priors, intent
graphs, people graphs and address-book traces do not leave the endpoint — asserted rather than
promised, and it is the kind of property that holds until someone adds one convenient field.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from loka_twin.observers import git_observer

SECRET_MESSAGE = "merge acme-corp billing fix, reported by Zhang Wei"
SECRET_CONTENT = "ACME_API_KEY = 'sk-do-not-leak-this'"
AUTHOR_NAME = "Nobody Realname"
AUTHOR_EMAIL = "nobody@example.invalid"


def _run(repo: str, *args: str, **env: str) -> None:
    subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True,
        env={**os.environ, **env},
    )


@pytest.fixture(scope="module")
def repo() -> str:
    """A small repository with a merged branch, an abandoned one, and secrets in every field
    the compressor must not read."""
    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git is not available")

    directory = tempfile.mkdtemp(prefix="loka_git_observer_")
    _run(directory, "init", "-q", "-b", "main")
    _run(directory, "config", "user.name", AUTHOR_NAME)
    _run(directory, "config", "user.email", AUTHOR_EMAIL)

    def commit(path: str, body: str, message: str, days_ago: int) -> None:
        full = os.path.join(directory, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(body)
        when = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
        _run(directory, "add", "-A")
        _run(directory, "commit", "-q", "-m", message,
             GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)

    commit("src/model.py", "# model\n", "initial", 200)
    commit("configs/train.yaml", "lr: 0.1\n", SECRET_MESSAGE, 120)

    _run(directory, "checkout", "-q", "-b", "abandoned")
    commit("src/experiment.py", SECRET_CONTENT, "try something", 90)

    _run(directory, "checkout", "-q", "main")
    _run(directory, "checkout", "-q", "-b", "shipped")
    commit("configs/train.yaml", "lr: 0.01\n", "tune", 10)
    _run(directory, "checkout", "-q", "main")
    _run(directory, "merge", "-q", "--no-ff", "shipped", "-m", "merge")
    return directory


def test_it_counts_what_was_abandoned(repo: str) -> None:
    """The number the whole source is here for: decisions whose outcome is already known."""
    summary = git_observer.summarise(repo)
    features = summary["features"]
    assert features["branches_abandoned"] == 1       # `abandoned`, untouched for 90 days
    assert features["branches_merged"] >= 2          # main and shipped
    assert features["settled_decisions_available"] >= 3
    assert "没合回来" in features["basis"]


def test_nothing_it_was_computed_from_travels(repo: str) -> None:
    """Messages, authors and file bodies all exist in that repository. None may appear here."""
    posted = json.dumps(git_observer.summarise(repo), ensure_ascii=False)
    for secret in (SECRET_MESSAGE, SECRET_CONTENT, AUTHOR_NAME, AUTHOR_EMAIL,
                   "acme", "Zhang Wei", "sk-do-not-leak-this"):
        assert secret not in posted, f"{secret!r} reached the payload"


def test_no_paths_keeps_the_proportions_and_drops_the_names(repo: str) -> None:
    """For a repository whose directory names are themselves the confidential part."""
    with_paths = json.dumps(git_observer.summarise(repo), ensure_ascii=False)
    without = git_observer.summarise(repo, include_paths=False)
    blind = json.dumps(without, ensure_ascii=False)

    assert "configs" in with_paths
    assert "configs" not in blind and "model.py" not in blind
    assert "%" in without["state_text"]              # the proportions survive
    assert without["features"]["branches_abandoned"] == 1


def test_a_missing_repository_is_an_error_not_an_empty_summary(tmp_path) -> None:
    """Silence here would be indistinguishable from a repository where nothing happened, and
    the twin would read "no abandoned branches" as evidence rather than as a failure."""
    with pytest.raises(RuntimeError):
        git_observer.summarise(str(tmp_path))
