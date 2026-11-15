"""A git repository, compressed to a paragraph.

Run on the user's machine, against a repository they pointed at:

    python -m loka_twin.observers.git_observer --repo ~/work/thing \\
        --twin twin_abc123 --api http://localhost:8100

Git is the first source because it is the only one that comes with outcomes already attached.
Documents say what someone was thinking; a repository says what they did next and whether it
survived. A branch opened at commit 40 and never touched again is a decision whose result is
already known, and a few dozen of those are worth more to calibration than a fortnight of
watching someone type — which is why a twin given a repository stops guessing blind much
sooner than one that was only ever observed.

What leaves the machine is counts, plus — unless ``--no-paths`` is given — a handful of file
and directory names. No diff, no file contents, no commit messages, no author names or
addresses; messages in particular are never parsed, being the field most likely to carry a
customer, a colleague or a ticket title.

Paths are the one judgement call. "model.py has not moved in thirty days" is most of what
makes this summary worth judging on, and a path is not content — but ``clients/acme/`` is a
customer's name, so ``--no-paths`` drops them and keeps the proportions. Run ``--dry-run``
first: it prints the exact object that would be posted, not a description of it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from ..text import t

#: A branch untouched for longer than this, and never merged, is treated as abandoned. Set long
#: enough that a fortnight's holiday does not retire someone's work, short enough that a quarter
#: of drift is visible.
ABANDONED_AFTER_DAYS = 30
#: How far back to look. A year of history is where the settled decisions are; a week of it is
#: just today with more steps.
DEFAULT_SINCE_DAYS = 365


class NotARepository(RuntimeError):
    """What they pointed at is not something this can read. Said, not logged."""


def summarise_remote(url: str, since_days: int = DEFAULT_SINCE_DAYS) -> dict[str, Any]:
    """The same summary, for a repository that is somewhere else.

    Cloned bare and without a working tree into a temporary directory, read, and deleted in
    the same call. Nothing of the repository is kept: what survives is the paragraph and the
    counts, which is the same thing that leaves the machine when the observer is run by hand.

    ``--bare`` rather than a normal clone because no file is ever opened -- the summary is
    built from commit dates, touched paths and branch state -- and a working tree would mean
    writing every file in the repository to disk for no reason.
    """
    if not url.startswith(("http://", "https://", "git@", "ssh://", "git://")):
        raise NotARepository(t("git_observer.not_a_url"))
    with tempfile.TemporaryDirectory(prefix="loka-scan-") as tmp:
        into = os.path.join(tmp, "repo.git")
        try:
            done = subprocess.run(
                # No credential prompt: a private repository has to fail rather than hang on a
                # server with nobody at the keyboard to type a password.
                ["git", "clone", "--bare", "--quiet", "--filter=blob:none", url, into],
                capture_output=True, text=True, check=False, timeout=180,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true"},
            )
        except FileNotFoundError as exc:
            # No git on this machine. Said as a sentence rather than raised as a 500, because
            # the caller is a person who just handed over a repository.
            raise NotARepository(t("git_observer.no_git")) from exc
        if done.returncode != 0:
            raise NotARepository(t("git_observer.clone_failed"))
        return summarise(into, since_days)


def _git(repo: str, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", repo, *args],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _commits(repo: str, since_days: int) -> list[dict[str, Any]]:
    """Commits in the window, as dates and touched paths. Messages are not read.

    The message is the most tempting field here and the one most likely to carry someone else's
    name, a customer, or a ticket title. The counts below answer the questions we actually ask
    without it, so it is never parsed.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%d")
    raw = _git(repo, "log", f"--since={since}", "--date=short",
               "--pretty=format:%H%x09%ad", "--name-only")
    commits: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in raw.splitlines():
        if "\t" in line and len(line.split("\t")[0]) == 40:
            sha, date = line.split("\t", 1)
            current = {"sha": sha, "date": date, "paths": []}
            commits.append(current)
        elif line.strip() and current is not None:
            current["paths"].append(line.strip())
    return commits


def _branches(repo: str) -> list[dict[str, Any]]:
    raw = _git(repo, "for-each-ref", "--format=%(refname:short)%09%(committerdate:iso8601)",
               "refs/heads")
    merged = {
        line.strip().lstrip("* ").strip()
        for line in _git(repo, "branch", "--merged").splitlines()
        if line.strip()
    }
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if "\t" not in line:
            continue
        name, when = line.split("\t", 1)
        last = datetime.fromisoformat(when.strip())
        out.append({
            "name": name,
            "days_since_touched": (datetime.now(last.tzinfo) - last).days,
            "merged": name in merged,
        })
    return out


def summarise(
    repo: str, since_days: int = DEFAULT_SINCE_DAYS, *, include_paths: bool = True
) -> dict[str, Any]:
    if not os.path.isdir(repo):
        raise NotARepository(t("git_observer.no_such_dir"))
    try:
        check = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--git-dir"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError as exc:
        raise NotARepository(t("git_observer.no_git")) from exc
    if check.returncode != 0:
        raise NotARepository(t("git_observer.not_a_repo"))
    return _summarise(repo, since_days, include_paths=include_paths)


def _summarise(
    repo: str, since_days: int = DEFAULT_SINCE_DAYS, *, include_paths: bool = True
) -> dict[str, Any]:
    """The whole of what gets uploaded: a paragraph and the counts behind it.

    ``include_paths=False`` keeps every proportion and drops the names they are attached to,
    for a repository whose directory names are themselves confidential.
    """
    commits = _commits(repo, since_days)
    branches = _branches(repo)

    dirs = Counter(
        path.split("/")[0] for commit in commits for path in commit["paths"] if "/" in path
    )
    touched_at: dict[str, str] = {}
    for commit in commits:                      # commits come newest first
        for path in commit["paths"]:
            touched_at.setdefault(path, commit["date"])

    abandoned = [
        b for b in branches
        if not b["merged"] and b["days_since_touched"] >= ABANDONED_AFTER_DAYS
    ]
    merged = [b for b in branches if b["merged"]]

    total_paths = sum(dirs.values())
    top = dirs.most_common(3)
    stale = sorted(touched_at.items(), key=lambda kv: kv[1])[:3]

    join = t("git_observer.join")
    lines: list[str] = [
        t("git_observer.commits", days=since_days, commits=len(commits)),
        t("git_observer.branches", total=len(branches), merged=len(merged),
          abandoned=len(abandoned), after=ABANDONED_AFTER_DAYS),
    ]
    if top and total_paths:
        if include_paths:
            where = join.join(
                t("git_observer.where_named", name=name, percent=f"{count / total_paths:.0%}")
                for name, count in top
            )
        else:
            where = join.join(
                t("git_observer.where_blind", rank=i, percent=f"{c / total_paths:.0%}")
                for i, (_, c) in enumerate(top, 1)
            )
        lines.append(t("git_observer.where", where=where))
    if stale and include_paths:
        items = t("git_observer.join_items").join(
            t("git_observer.stale_item", path=path, date=date) for path, date in stale
        )
        lines.append(t("git_observer.stale", items=items))
    elif stale:
        lines.append(t("git_observer.stale_blind", count=len(stale), date=stale[0][1]))

    return {
        "state_text": "".join(lines),
        "features": {
            "commits": len(commits),
            "branches": len(branches),
            "branches_merged": len(merged),
            "branches_abandoned": len(abandoned),
            # Each abandoned branch is a decision whose outcome is already known. This is the
            # number that lets a twin start calibrated instead of starting blind.
            "settled_decisions_available": len(abandoned) + len(merged),
            "window_days": since_days,
            "basis": t("git_observer.basis", total=len(branches),
                       abandoned=len(abandoned)),
            "no_intervention": t("git_observer.no_intervention"),
        },
        "trigger": "git_scan",
    }


def post(api: str, twin_id: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    body = json.dumps({"twin_id": twin_id, **payload}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{api.rstrip('/')}/v1/contexts", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help=t("git_observer.cli.repo"))
    parser.add_argument("--twin", help=t("git_observer.cli.twin"))
    parser.add_argument("--api", default="http://localhost:8100")
    parser.add_argument("--since-days", type=int, default=DEFAULT_SINCE_DAYS)
    parser.add_argument("--no-paths", action="store_true",
                        help=t("git_observer.cli.no_paths"))
    parser.add_argument("--dry-run", action="store_true",
                        help=t("git_observer.cli.dry_run"))
    args = parser.parse_args(argv)

    try:
        payload = summarise(args.repo, args.since_days, include_paths=not args.no_paths)
    except RuntimeError as error:
        print(t("git_observer.cli.unreadable", error=error), file=sys.stderr)
        return 2

    if args.dry_run or not args.twin:
        # Printed in full rather than summarised, because "look at exactly what leaves your
        # machine" is only a real offer if this is the same object that gets posted.
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if not args.twin and not args.dry_run:
            print("\n" + t("git_observer.cli.no_twin"), file=sys.stderr)
        return 0

    try:
        result = post(args.api, args.twin, payload)
    except urllib.error.URLError as error:
        print(t("git_observer.cli.send_failed", error=error), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
