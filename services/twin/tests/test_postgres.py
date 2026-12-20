"""The Postgres path, gated on a reachable database.

Skipped unless ``LOKA_TWIN_DSN`` is set, the same way the rest of this repo gates its backend
tests. It exists because the in-memory store passing proves the logic and proves nothing about
the schema: the migration, the jsonb round-trips, the CHECK constraints and — most of all — the
trigger that refuses to let a sealed judgment be edited are all things only a real server can
be asked about.

Run it against the compose Postgres:

    docker compose -f infra/docker-compose.yml up -d postgres
    export LOKA_TWIN_DSN="postgresql://loka:loka@localhost:5433/loka"
    pytest services/twin/tests/test_postgres.py -v

If the seal test below fails, the ledger is editable and nothing built on it means anything.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from loka_twin import identity, settler
from loka_twin import store as store_module
from loka_twin.store import PostgresStore

DSN = os.getenv("LOKA_TWIN_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set LOKA_TWIN_DSN to run the Postgres tests")


@pytest.fixture(scope="module")
def store() -> PostgresStore:
    assert DSN
    instance = PostgresStore(DSN)
    instance.migrate(*store_module.migration_paths())
    return instance


@pytest.fixture
def twin_id(store: PostgresStore) -> str:
    """A fresh twin per test, so a reused database does not make tests depend on each other."""
    tid = f"twin_{uuid.uuid4().hex[:8]}"
    ident = identity.derive(identity.new_private_key(tid.encode()))
    store.create_twin(
        {
            "twin_id": tid,
            "display_name": "pg-test",
            **ident.as_dict(),
            "cold_start_until": datetime.now(timezone.utc),
            "daily_speak_cap": 3,
        }
    )
    return tid


def _judgment(twin_id: str, context_id: str, **overrides: object) -> dict[str, object]:
    now = datetime.now(timezone.utc)
    return {
        "judgment_id": f"j_{uuid.uuid4().hex[:10]}",
        "twin_id": twin_id,
        "context_id": context_id,
        "ontology_version": 1,
        "domain": "判断一件事会不会白做",
        "questions": [{"id": "useful", "options": ["会", "不会"], "from": "bank"}],
        "results": {"useful": {"probabilities": {"会": 0.3, "不会": 0.7}}},
        "conclusion": "这件事做完不会被用上",
        "confidence_raw": 0.7,
        "confidence": 0.7,
        "confidence_state": "provisional",
        "baseline": {"no_intervention": "他会继续跑到第 50 组"},
        "spoke": True,
        "tone": "ask",
        "utterance_text": "这件事做完不会被用上，是吗？",
        "seal_hash": "a" * 64,
        "seal_salt": "b" * 32,
        "due_at": now + timedelta(days=30),
        "verify_by": "30 天内是否被用于论文",
        "created_at": now,
        **overrides,
    }


def _context(store: PostgresStore, twin_id: str) -> str:
    context_id = f"ctx_{uuid.uuid4().hex[:8]}"
    store.add_context(
        {
            "context_id": context_id,
            "twin_id": twin_id,
            "state_text": "老张，ML 研究员。项目已投入 21 天。",
            "features": {"edits_today": 7, "days_invested": 21},
            "trigger": "run_started",
            "observed_at": datetime.now(timezone.utc),
        }
    )
    return context_id


def test_migration_is_idempotent(store: PostgresStore) -> None:
    store.migrate(*store_module.migration_paths())  # a second time


def test_jsonb_round_trips(store: PostgresStore, twin_id: str) -> None:
    """Chinese text, nested objects and None must come back as they went in."""
    version = store.put_ontology(
        {
            "twin_id": twin_id,
            "roles": [{"id": "skeptic", "label": "觉得这事不行的", "stance": "早该停了"}],
            "rules": [{"id": "r1", "check": {"question": "投入超过两周了吗？"}}],
            "permissions": {"cannot_do": ["替我回消息", "动钱"]},
            "source": "guessed",
        }
    )
    assert version == 1
    row = store.get_ontology(twin_id)
    assert row is not None
    assert row["roles"][0]["label"] == "觉得这事不行的"
    assert row["rules"][0]["check"]["question"] == "投入超过两周了吗？"
    assert row["permissions"]["cannot_do"] == ["替我回消息", "动钱"]


def test_ontology_versions_only_ever_increase(store: PostgresStore, twin_id: str) -> None:
    base = {"twin_id": twin_id, "roles": [], "rules": [], "permissions": {},
            "source": "guessed"}
    assert store.put_ontology(base) == 1
    assert store.put_ontology({**base, "source": "user_edited"}) == 2
    assert store.get_ontology(twin_id)["version"] == 2            # latest published
    assert store.get_ontology(twin_id, 1)["source"] == "guessed"  # old one still resolves


def test_a_sealed_judgment_cannot_be_updated(store: PostgresStore, twin_id: str) -> None:
    """The property the whole ledger rests on, asked of the server rather than of ourselves."""
    import psycopg

    row = _judgment(twin_id, _context(store, twin_id))
    store.add_judgment(row)

    with pytest.raises(psycopg.errors.RaiseException):
        store._x(
            "UPDATE judgments SET confidence = 0.99 WHERE judgment_id = %s",
            (row["judgment_id"],),
        )
    with pytest.raises(psycopg.errors.RaiseException):
        store._x("DELETE FROM judgments WHERE judgment_id = %s", (row["judgment_id"],))

    assert store.get_judgment(row["judgment_id"])["confidence"] == pytest.approx(0.7)


def test_a_judgment_id_cannot_be_reused(store: PostgresStore, twin_id: str) -> None:
    import psycopg

    row = _judgment(twin_id, _context(store, twin_id))
    store.add_judgment(row)
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.add_judgment(row)


def test_an_unevaluable_settlement_cannot_claim_a_verdict(
    store: PostgresStore, twin_id: str
) -> None:
    """The CHECK that stops 'we could not look' from being recorded as 'it was wrong'."""
    import psycopg

    row = _judgment(twin_id, _context(store, twin_id))
    store.add_judgment(row)
    with pytest.raises(psycopg.errors.CheckViolation):
        store.add_settlement(
            {"judgment_id": row["judgment_id"], "outcome": "needs_evidence", "correct": False}
        )
    with pytest.raises(psycopg.errors.CheckViolation):
        store.add_settlement(
            {"judgment_id": row["judgment_id"], "outcome": "passed", "correct": None}
        )


def test_the_full_cycle(store: PostgresStore, twin_id: str) -> None:
    context_id = _context(store, twin_id)
    now = datetime.now(timezone.utc)

    sealed = []
    for _index in range(5):
        row = _judgment(
            twin_id, context_id,
            confidence_raw=0.9, confidence=0.9,
            due_at=now - timedelta(days=settler.GRACE_DAYS + 1),
            created_at=now - timedelta(days=40),
        )
        store.add_judgment(row)
        sealed.append(row["judgment_id"])

    assert store.overdue_unsettled(now, twin_id) == 5

    # Three settle cleanly, two have no evidence and must still be marked.
    for judgment_id in sealed[:3]:
        settler.settle_from_evidence(
            store, judgment_id, correct=True, evidence="没有出现在论文里"
        )
    report = settler.run(store, twin_id=twin_id, now=now)
    assert report["marked_needs_evidence"] == 2
    assert report["overdue_unsettled"] == 0          # the invariant grade.py asks for

    stats = {r["domain"]: r for r in store.domain_stats(twin_id)}
    row = stats["判断一件事会不会白做"]
    assert int(row["judged"]) == 5
    assert int(row["settled"]) == 3                   # needs_evidence is not a settlement
    assert int(row["correct"]) == 3
    assert len(store.settled_pairs(twin_id, "判断一件事会不会白做")) == 3


def test_usage_is_metered(store: PostgresStore, twin_id: str) -> None:
    store.add_usage(
        {
            "entry_id": f"use_{uuid.uuid4().hex[:10]}", "twin_id": twin_id,
            "ref_id": "j_x", "purpose": "judge", "provider": "chat", "model": "Qwen3-4B",
            "tokens_in": 412, "tokens_out": 38,
        }
    )
    summary = store.usage_summary(twin_id)
    assert summary["calls"] == 1
    assert summary["tokens_in"] == 412
    assert summary["tokens_out"] == 38               # in and out counted separately


def test_identity_columns_are_unique(store: PostgresStore, twin_id: str) -> None:
    """Two twins must not be able to claim one address."""
    import psycopg

    existing = store.get_twin(twin_id)
    assert existing is not None
    with pytest.raises(psycopg.errors.UniqueViolation):
        store.create_twin(
            {
                "twin_id": f"twin_{uuid.uuid4().hex[:8]}",
                "display_name": "clash",
                "nostr_pubkey": existing["nostr_pubkey"],
                "npub": existing["npub"],
                "eth_address": existing["eth_address"],
                "cold_start_until": datetime.now(timezone.utc),
            }
        )


def test_concurrent_brief_writes_share_one_context(store: PostgresStore, twin_id: str) -> None:
    from concurrent.futures import ThreadPoolExecutor

    row = {
        "context_id": f"ctx_{uuid.uuid4().hex}", "twin_id": twin_id,
        "features": {"reply": "morning"}, "observed_at": datetime.now(timezone.utc),
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        inserted = list(pool.map(lambda _: store.save_brief(row, refresh=False), range(8)))
    assert sum(inserted) == 1
    assert not store.save_brief(row, refresh=True)
    assert store.save_brief(dict(row, features={"reply": "updated"}), refresh=True)
    assert not store.save_brief(row, refresh=False)
    notes = store.list_contexts(twin_id, trigger="note")
    assert [note["features"]["reply"] for note in notes] == ["updated"]
