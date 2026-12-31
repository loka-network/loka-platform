"""Today AI-style Proactive Engine for Loka Twin.

Implements three core proactive mechanisms:
1. Morning Brief & Evening Wrap-up (circadian rhythm, zero spam)
2. Semantic Follow-up Queue (auto-captures commitments & reminders from natural chat)
3. High-value Signal Filtering & Direct-to-Chat Delivery (WS + offline Web Push + thread note)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import re
import threading
from typing import Any
import uuid
from zoneinfo import ZoneInfo

log = logging.getLogger("loka_twin.proactive_engine")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_tz(tz_name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo((tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai")
    except Exception:
        return ZoneInfo("Asia/Shanghai")


def _iso(dt: Any) -> str:
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    return str(dt or "")


# ── Semantic Follow-up Extractor (Chinese + English, zero latency) ──

_REL_MIN_RE = re.compile(r"(\d{1,3})\s*(?:分钟|min(?:ute)?s?)\s*(?:后|之后|later|from now)?", re.I)
_REL_HOUR_RE = re.compile(r"(\d{1,2})\s*(?:个?小时|hours?|hrs?)\s*(?:后|之后|later|from now)?", re.I)
_DAY_RE = re.compile(r"(大后天|后天|明天|明日|明早|明晚|今天|今晚|今日|tomorrow|today|tonight)", re.I)
_DAYS_AHEAD = {"大后天": 3, "后天": 2, "明天": 1, "明日": 1, "明早": 1, "明晚": 1, "tomorrow": 1}
_NEXT_WEEK_RE = re.compile(r"(下周|next\s+week)", re.I)
_WEEKDAY_ZH_RE = re.compile(r"(?:这|本|下)?(?:周|星期)([一二三四五六日天])")
_PART = r"凌晨|早上|早晨|上午|中午|下午|午后|傍晚|晚上|明早|明晚|今晚"
_NUM = r"\d{1,2}|十[一二]?|[一二两三四五六七八九]"
# A bare "一点" is usually "a little", so an hour counts only next to a day or a part of one.
_CLOCK_ZH_RE = re.compile(
    rf"(?:(?P<part>{_PART})|(?:天|日|周[一二三四五六日天]|星期[一二三四五六日天]))\s*的?\s*"
    rf"(?P<hour>{_NUM})\s*(?:点钟?|时|[:：](?P<min>[0-5]\d))(?:(?P<half>半)|(?P<min2>[0-5]?\d)\s*分)?"
)
_CLOCK_RE = re.compile(r"(?<![\d:：])(?P<hour>[01]?\d|2[0-3])[:：](?P<min>[0-5]\d)\s*(?P<ap>am|pm)?", re.I)
_CLOCK_EN_RE = re.compile(r"\b(?P<hour>1[0-2]|0?[1-9])\s*(?P<ap>am|pm)\b", re.I)
_ZH_NUM = {n: i for i, n in enumerate("一二三四五六七八九十", 1)} | {"两": 2, "十一": 11, "十二": 12}
_COMMITMENT_CUE_RE = re.compile(
    r"(提醒我|别忘了|记得|帮我盯着|等.{1,12}(?:回复|回信)|跟进一下|remind\s+me|don't\s+let\s+me\s+forget|follow\s*up\s+(?:with|on))",
    re.I,
)
_WHEN = (rf"(?:大后天|后天|明天|明日|今天|今日|下周|(?:这|本|下)?(?:周|星期)[一二三四五六日天]|{_PART}"
         rf"|(?:{_NUM})\s*(?:点钟?(?:半|[0-5]?\d\s*分)?|[:：][0-5]\d)|\d+\s*(?:分钟|个?小时)(?:之?后)?)")
_REMINDER_LEAD_RE = re.compile(
    rf"^(?:请|帮我|麻烦)?(?:{_WHEN}[\s的，,]*)*(?:提醒我|别忘了|记得)(?:[\s，,]*{_WHEN}的?)*\s*")
_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def _clock_in(text: str) -> tuple[int, int] | None:
    """The time of day a message names, on a 24-hour clock."""
    m = _CLOCK_ZH_RE.search(text) or _CLOCK_RE.search(text) or _CLOCK_EN_RE.search(text)
    if m is None:
        return None
    got = m.groupdict()
    hour = int(got["hour"]) if got["hour"].isdigit() else _ZH_NUM[got["hour"]]
    minute = 30 if got.get("half") else int(got.get("min") or got.get("min2") or 0)
    part, ap = got.get("part") or "", (got.get("ap") or "").lower()
    late = part in ("下午", "午后", "傍晚", "晚上", "明晚", "今晚") or (part == "中午" and hour < 10) or ap == "pm"
    if late and hour < 12:
        hour += 12
    elif hour == 12 and (ap == "am" or part == "凌晨"):
        hour = 0
    elif hour == 12 and part in ("晚上", "明晚", "今晚"):
        hour = 24
    elif not part and not ap and got.get("min") is None and hour < 7:
        hour += 12      # "明天3点" is an afternoon far more often than the middle of the night
    return (hour, minute) if hour <= 24 else None


def extract_followup_from_message(
    text: str,
    *,
    now_utc: datetime | None = None,
    tz_name: str = "Asia/Shanghai",
) -> dict[str, Any] | None:
    """Detect a reminder / commitment in a user's chat message and compute its due timestamp."""
    raw = (text or "").strip()
    if len(raw) < 4 or len(raw) > 500:
        return None
    if not _COMMITMENT_CUE_RE.search(raw):
        return None

    now = now_utc or _utc_now()
    tz = _safe_tz(tz_name)
    local_now = now.astimezone(tz)
    due_local: datetime | None = None

    clock = _clock_in(raw)
    day_match = _DAY_RE.search(raw)
    day_word = day_match.group(1).lower() if day_match else ""
    afternoon = any(k in raw for k in ("下午", "午后", "afternoon"))
    evening = any(k in raw for k in ("晚上", "今晚", "明晚", "傍晚", "tonight", "evening"))

    def on_day(days: int, hour: int, minute: int = 0) -> datetime:
        hour, minute = clock or (hour, minute)
        midnight = (local_now + timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight + timedelta(hours=hour, minutes=minute)

    m_min = _REL_MIN_RE.search(raw)
    m_hr = _REL_HOUR_RE.search(raw)
    if m_min:
        mins = max(1, min(int(m_min.group(1)), 720))
        due_local = local_now + timedelta(minutes=mins)
    elif m_hr:
        hrs = max(1, min(int(m_hr.group(1)), 72))
        due_local = local_now + timedelta(hours=hrs)
    elif _WEEKDAY_ZH_RE.search(raw):
        wd_match = _WEEKDAY_ZH_RE.search(raw)
        assert wd_match is not None
        target_wd = _WEEKDAY_MAP[wd_match.group(1)]
        days_ahead = (target_wd - local_now.weekday()) % 7
        if days_ahead == 0 or "下" in wd_match.group(0):
            days_ahead = days_ahead + 7 if days_ahead <= 0 else days_ahead
            if "下" in wd_match.group(0) and days_ahead < 7:
                days_ahead += 7
        due_local = on_day(days_ahead, 15 if afternoon else 20 if evening else 10)
    elif _NEXT_WEEK_RE.search(raw):
        days_ahead = (7 - local_now.weekday()) or 7
        due_local = on_day(days_ahead, 9, 30)
    elif day_word or clock:
        ahead = _DAYS_AHEAD.get(day_word, 0)
        if ahead or clock or evening:
            due_local = on_day(ahead, 14 if afternoon else 20 if evening else 9)
            if due_local <= local_now:
                due_local += timedelta(days=1)
    if due_local is None:
        # Generic commitment ("等他回邮件告诉我" / "记得跟进张总"): check back in 4 hours or next morning
        candidate = local_now + timedelta(hours=4)
        if candidate.hour >= 22 or candidate.hour < 8:
            candidate = (local_now + timedelta(days=1)).replace(hour=9, minute=30, second=0, microsecond=0)
        due_local = candidate

    # Clean concise title
    title = _REMINDER_LEAD_RE.sub("", raw).strip(" ，,。.!！")
    if len(title) < 2:
        title = raw
    if len(title) > 88:
        title = title[:85].rstrip() + "…"

    return {
        "title": title,
        "context": raw,
        "due_at": due_local.astimezone(timezone.utc),
        "source": "chat",
    }


# ── Persistent Store (Postgres + In-Memory Fallback) ──

class ProactiveStore:
    def __init__(self, pool: Any = None) -> None:
        self._pool = pool
        self._lock = threading.Lock()
        self._settings_mem: dict[str, dict[str, Any]] = {}
        self._followups_mem: dict[str, dict[str, Any]] = {}
        if self._pool is not None:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS twin_proactive_settings (
                        twin_id TEXT PRIMARY KEY,
                        timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
                        morning_brief_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        morning_hour INTEGER NOT NULL DEFAULT 9,
                        evening_brief_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        evening_hour INTEGER NOT NULL DEFAULT 21,
                        last_morning_date TEXT,
                        last_evening_date TEXT,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    CREATE TABLE IF NOT EXISTS twin_followups (
                        id TEXT PRIMARY KEY,
                        twin_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        context TEXT NOT NULL DEFAULT '',
                        due_at TIMESTAMPTZ NOT NULL,
                        source TEXT NOT NULL DEFAULT 'chat',
                        status TEXT NOT NULL DEFAULT 'pending',
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
        except Exception as exc:
            log.warning("ProactiveStore schema init skipped: %s", exc)

    def _default_settings(self, twin_id: str) -> dict[str, Any]:
        return {
            "twin_id": twin_id,
            "timezone": "Asia/Shanghai",
            "morning_brief_enabled": True,
            "morning_hour": 9,
            "evening_brief_enabled": True,
            "evening_hour": 21,
            "last_morning_date": None,
            "last_evening_date": None,
            "updated_at": _utc_now().isoformat(),
        }

    def get_settings(self, twin_id: str) -> dict[str, Any]:
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    row = conn.execute(
                        """
                        SELECT twin_id, timezone, morning_brief_enabled, morning_hour,
                               evening_brief_enabled, evening_hour, last_morning_date,
                               last_evening_date, updated_at
                        FROM twin_proactive_settings WHERE twin_id = %s
                        """,
                        (twin_id,),
                    ).fetchone()
                if row:
                    return {
                        "twin_id": row["twin_id"],
                        "timezone": row["timezone"],
                        "morning_brief_enabled": bool(row["morning_brief_enabled"]),
                        "morning_hour": int(row["morning_hour"]),
                        "evening_brief_enabled": bool(row["evening_brief_enabled"]),
                        "evening_hour": int(row["evening_hour"]),
                        "last_morning_date": row["last_morning_date"],
                        "last_evening_date": row["last_evening_date"],
                        "updated_at": _iso(row["updated_at"]),
                    }
            except Exception as exc:
                log.warning("ProactiveStore.get_settings fallback: %s", exc)
        with self._lock:
            return dict(self._settings_mem.get(twin_id) or self._default_settings(twin_id))

    def upsert_settings(
        self,
        twin_id: str,
        *,
        timezone_name: str | None = None,
        morning_brief_enabled: bool | None = None,
        morning_hour: int | None = None,
        evening_brief_enabled: bool | None = None,
        evening_hour: int | None = None,
    ) -> dict[str, Any]:
        cur = self.get_settings(twin_id)
        if timezone_name is not None:
            cur["timezone"] = timezone_name.strip() or "Asia/Shanghai"
        if morning_brief_enabled is not None:
            cur["morning_brief_enabled"] = bool(morning_brief_enabled)
        if morning_hour is not None:
            cur["morning_hour"] = max(5, min(int(morning_hour), 12))
        if evening_brief_enabled is not None:
            cur["evening_brief_enabled"] = bool(evening_brief_enabled)
        if evening_hour is not None:
            cur["evening_hour"] = max(17, min(int(evening_hour), 23))
        cur["updated_at"] = _utc_now().isoformat()

        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO twin_proactive_settings (
                            twin_id, timezone, morning_brief_enabled, morning_hour,
                            evening_brief_enabled, evening_hour, last_morning_date,
                            last_evening_date, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (twin_id) DO UPDATE SET
                            timezone = EXCLUDED.timezone,
                            morning_brief_enabled = EXCLUDED.morning_brief_enabled,
                            morning_hour = EXCLUDED.morning_hour,
                            evening_brief_enabled = EXCLUDED.evening_brief_enabled,
                            evening_hour = EXCLUDED.evening_hour,
                            updated_at = NOW()
                        """,
                        (
                            twin_id,
                            cur["timezone"],
                            cur["morning_brief_enabled"],
                            cur["morning_hour"],
                            cur["evening_brief_enabled"],
                            cur["evening_hour"],
                            cur.get("last_morning_date"),
                            cur.get("last_evening_date"),
                        ),
                    )
                return self.get_settings(twin_id)
            except Exception as exc:
                log.warning("ProactiveStore.upsert_settings fallback: %s", exc)
        with self._lock:
            self._settings_mem[twin_id] = cur
        return dict(cur)

    def mark_brief_sent(self, twin_id: str, kind: str, local_date: str) -> None:
        col = "last_morning_date" if kind == "morning" else "last_evening_date"
        cur = self.get_settings(twin_id)
        cur[col] = local_date
        cur["updated_at"] = _utc_now().isoformat()
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        f"""
                        INSERT INTO twin_proactive_settings (
                            twin_id, timezone, morning_brief_enabled, morning_hour,
                            evening_brief_enabled, evening_hour, {col}, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (twin_id) DO UPDATE SET
                            {col} = EXCLUDED.{col},
                            updated_at = NOW()
                        """,
                        (
                            twin_id,
                            cur["timezone"],
                            cur["morning_brief_enabled"],
                            cur["morning_hour"],
                            cur["evening_brief_enabled"],
                            cur["evening_hour"],
                            local_date,
                        ),
                    )
                return
            except Exception as exc:
                log.warning("ProactiveStore.mark_brief_sent fallback: %s", exc)
        with self._lock:
            self._settings_mem[twin_id] = cur

    def list_all_settings(self) -> list[dict[str, Any]]:
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT twin_id, timezone, morning_brief_enabled, morning_hour,
                               evening_brief_enabled, evening_hour, last_morning_date,
                               last_evening_date, updated_at
                        FROM twin_proactive_settings
                        """
                    ).fetchall()
                return [
                    {
                        "twin_id": r["twin_id"],
                        "timezone": r["timezone"],
                        "morning_brief_enabled": bool(r["morning_brief_enabled"]),
                        "morning_hour": int(r["morning_hour"]),
                        "evening_brief_enabled": bool(r["evening_brief_enabled"]),
                        "evening_hour": int(r["evening_hour"]),
                        "last_morning_date": r["last_morning_date"],
                        "last_evening_date": r["last_evening_date"],
                        "updated_at": _iso(r["updated_at"]),
                    }
                    for r in rows
                ]
            except Exception:
                pass
        with self._lock:
            return [dict(v) for v in self._settings_mem.values()]

    def create_followup(
        self,
        twin_id: str,
        *,
        title: str,
        due_at: datetime,
        context: str = "",
        source: str = "chat",
    ) -> dict[str, Any]:
        fid = f"fup_{uuid.uuid4().hex[:10]}"
        due_utc = due_at.astimezone(timezone.utc) if due_at.tzinfo else due_at.replace(tzinfo=timezone.utc)
        item = {
            "id": fid,
            "twin_id": twin_id,
            "title": title.strip()[:160],
            "context": context.strip()[:600],
            "due_at": due_utc.isoformat(),
            "source": source,
            "status": "pending",
            "created_at": _utc_now().isoformat(),
        }
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO twin_followups (id, twin_id, title, context, due_at, source, status)
                        VALUES (%s, %s, %s, %s, %s, %s, 'pending')
                        """,
                        (fid, twin_id, item["title"], item["context"], due_utc, source),
                    )
                return item
            except Exception as exc:
                log.warning("ProactiveStore.create_followup fallback: %s", exc)
        with self._lock:
            self._followups_mem[fid] = item
        return dict(item)

    def list_followups(self, twin_id: str, *, include_closed: bool = False) -> list[dict[str, Any]]:
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    if include_closed:
                        rows = conn.execute(
                            """
                            SELECT id, twin_id, title, context, due_at, source, status, created_at
                            FROM twin_followups WHERE twin_id = %s
                            ORDER BY due_at ASC LIMIT 40
                            """,
                            (twin_id,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT id, twin_id, title, context, due_at, source, status, created_at
                            FROM twin_followups
                            WHERE twin_id = %s AND status IN ('pending', 'notified')
                            ORDER BY due_at ASC LIMIT 30
                            """,
                            (twin_id,),
                        ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "twin_id": r["twin_id"],
                        "title": r["title"],
                        "context": r["context"],
                        "due_at": _iso(r["due_at"]),
                        "source": r["source"],
                        "status": r["status"],
                        "created_at": _iso(r["created_at"]),
                    }
                    for r in rows
                ]
            except Exception:
                pass
        with self._lock:
            items = [
                dict(v)
                for v in self._followups_mem.values()
                if v["twin_id"] == twin_id and (include_closed or v["status"] in ("pending", "notified"))
            ]
        items.sort(key=lambda x: x["due_at"])
        return items[:30]

    def update_followup(
        self,
        twin_id: str,
        followup_id: str,
        *,
        status: str | None = None,
        snooze_minutes: int | None = None,
    ) -> dict[str, Any] | None:
        new_due = (_utc_now() + timedelta(minutes=snooze_minutes)) if snooze_minutes else None
        new_status = "pending" if new_due is not None else status
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    if new_due is not None:
                        row = conn.execute(
                            """
                            UPDATE twin_followups
                            SET status = 'pending', due_at = %s
                            WHERE id = %s AND twin_id = %s
                            RETURNING id, twin_id, title, context, due_at, source, status, created_at
                            """,
                            (new_due, followup_id, twin_id),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            """
                            UPDATE twin_followups
                            SET status = %s
                            WHERE id = %s AND twin_id = %s
                            RETURNING id, twin_id, title, context, due_at, source, status, created_at
                            """,
                            (new_status or "done", followup_id, twin_id),
                        ).fetchone()
                if not row:
                    return None
                return {
                    "id": row["id"],
                    "twin_id": row["twin_id"],
                    "title": row["title"],
                    "context": row["context"],
                    "due_at": _iso(row["due_at"]),
                    "source": row["source"],
                    "status": row["status"],
                    "created_at": _iso(row["created_at"]),
                }
            except Exception:
                pass
        with self._lock:
            item = self._followups_mem.get(followup_id)
            if not item or item["twin_id"] != twin_id:
                return None
            if new_due is not None:
                item["due_at"] = new_due.isoformat()
                item["status"] = "pending"
            elif new_status:
                item["status"] = new_status
            return dict(item)

    def due_followups(self, now_utc: datetime | None = None) -> list[dict[str, Any]]:
        now = now_utc or _utc_now()
        if self._pool is not None:
            try:
                with self._pool.connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT id, twin_id, title, context, due_at, source, status, created_at
                        FROM twin_followups
                        WHERE status = 'pending' AND due_at <= %s
                        ORDER BY due_at ASC LIMIT 25
                        """,
                        (now,),
                    ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "twin_id": r["twin_id"],
                        "title": r["title"],
                        "context": r["context"],
                        "due_at": _iso(r["due_at"]),
                        "source": r["source"],
                        "status": r["status"],
                        "created_at": _iso(r["created_at"]),
                    }
                    for r in rows
                ]
            except Exception:
                pass
        now_iso = now.isoformat()
        with self._lock:
            return [
                dict(v)
                for v in self._followups_mem.values()
                if v["status"] == "pending" and v["due_at"] <= now_iso
            ]


# ── Morning / Evening Brief Composer ──

BRIEF_PREFIXES = {"morning": "☀️ 晨间简报 · ", "evening": "🌙 晚间收束 · "}


def compose_daily_brief(
    twin_id: str,
    kind: str,
    *,
    twin_name: str,
    proactive_store: ProactiveStore,
    people_store: Any = None,
    connectors_mod: Any = None,
    llm_backend: Any = None,
    twin_profile: dict[str, Any] | None = None,
    memory_text: str = "",
    recent_history: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Build a Today AI-style Morning Brief or Evening Wrap-up from real live signals."""
    kind = "evening" if kind == "evening" else "morning"
    settings = proactive_store.get_settings(twin_id)
    tz = _safe_tz(settings.get("timezone"))
    local_now = _utc_now().astimezone(tz)
    date_label = local_now.strftime("%m月%d日")

    followups = proactive_store.list_followups(twin_id)
    emails: list[dict[str, Any]] = []
    if connectors_mod is not None:
        try:
            held_mail = connectors_mod.held(twin_id, "mail")
            mail_creds = (held_mail or {}).get("config") if isinstance(held_mail, dict) else None
            if isinstance(mail_creds, dict) and mail_creds.get("method") == "google_oauth":
                from . import gmail_oauth

                emails = gmail_oauth.list_and_read_gmail(
                    mail_creds,
                    query="newer_than:3d",
                    unread_only=True,
                    max_results=5,
                    twin_id=twin_id,
                    connectors_mod=connectors_mod,
                )
        except Exception as exc:
            log.debug("Brief email probe skipped: %s", exc)

    calendar_excerpt = ""
    if connectors_mod is not None:
        try:
            held_cal = connectors_mod.held(twin_id, "calendar")
            cal_cfg = (held_cal or {}).get("config") if isinstance(held_cal, dict) else None
            if isinstance(cal_cfg, dict) and cal_cfg.get("method") == "google_oauth" and cal_cfg.get("access_token"):
                cal_doc = connectors_mod.gcal_fetch(cal_cfg["access_token"], cal_cfg.get("refresh_token"))
                calendar_excerpt = str(cal_doc.get("excerpt") or "")[:600]
        except Exception as exc:
            log.debug("Brief calendar probe skipped: %s", exc)

    contacts_pending: list[dict[str, Any]] = []
    schedules: list[dict[str, Any]] = []
    if people_store is not None:
        try:
            all_contacts = people_store.list_contacts(twin_id)
            contacts_pending = [
                c for c in all_contacts if c.get("status") in ("replied", "drafting", "contacted")
            ][:5]
            schedules = people_store.list_schedules(twin_id)[:4]
        except Exception:
            pass

    # Filter out obvious QA/test noise from followups
    _test_noise_re = re.compile(r"(?:测试\s*[A-Za-z0-9]|17\s*加\s*25|只回复[「\"“]?[A-Z]\s*完成)", re.I)
    followups = [f for f in followups if not _test_noise_re.search(str(f.get("title") or ""))]

    # Filter out system bounces, automated newsletters & deduplicate emails by subject
    _spam_sender_re = re.compile(
        r"(?:mailer-daemon|mail delivery subsystem|postmaster|noreply|no-reply|glassdoor|tl;dv|newsletter|notifications?@|邮件投递子系统)",
        re.I,
    )
    _spam_subj_re = re.compile(r"(?:delivery status notification|投递状态通知|undeliverable|auto-reply)", re.I)
    clean_emails: list[dict[str, Any]] = []
    seen_subjects: set[str] = set()
    for m in emails:
        sender_raw = str(m.get("from") or "")
        subj_raw = str(m.get("subject") or "")
        if _spam_sender_re.search(sender_raw) or _spam_subj_re.search(subj_raw):
            continue
        subj_key = subj_raw.strip().lower()
        if subj_key and subj_key in seen_subjects:
            continue
        if subj_key:
            seen_subjects.add(subj_key)
        clean_emails.append(m)
    emails = clean_emails

    # Filter out past calendar dates (earlier than today)
    today_iso = local_now.strftime("%Y-%m-%d")
    filtered_cal_lines: list[str] = []
    if calendar_excerpt and "No upcoming events" not in calendar_excerpt:
        for raw_ln in calendar_excerpt.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            dm = re.search(r"(\d{4}-\d{2}-\d{2})", s)
            if dm and dm.group(1) < today_iso:
                continue
            filtered_cal_lines.append(s)

    title = BRIEF_PREFIXES[kind] + date_label

    lines: list[str] = [title]
    if kind == "morning":
        lines.append(f"早安，{twin_name}。今天的核心推进重点：")
    else:
        lines.append(f"辛苦了，{twin_name}。今日收束与明日待续：")

    # Surface the user's current main goal/project from 15D memory first
    goal_hint = ""
    if memory_text:
        for ml in memory_text.splitlines():
            clean_ml = ml.strip().lstrip("-•*# ")
            if len(clean_ml) >= 10 and not _test_noise_re.search(clean_ml) and "手头悬着的事" not in clean_ml:
                goal_hint = clean_ml[:120]
                break
    if goal_hint:
        lines.append(f"\n🎯 当前主线：{goal_hint}")

    if filtered_cal_lines:
        lines.append("\n📅 即将到来的日程：")
        for line in filtered_cal_lines[:4]:
            lines.append(line)

    if followups:
        lines.append("\n📌 待跟进事项：")
        for f in followups[:4]:
            lines.append(f"• {f['title']}")

    if emails:
        lines.append(f"\n📧 需要关注的新邮件（{len(emails)} 封）：")
        for m in emails[:4]:
            subj = m.get("subject") or "(无主题)"
            sender = (m.get("from") or "").split("<")[0].strip() or m.get("from") or ""
            lines.append(f"• {sender}：{subj}")

    if contacts_pending:
        lines.append(f"\n🤝 联系人外联动态（{len(contacts_pending)} 位待推进）：")
        for c in contacts_pending[:4]:
            lines.append(f"• {c.get('name', '')}（{c.get('status', '')}）— {c.get('role', '')}")

    cards = build_proactive_cards(
        twin_id,
        twin_profile=twin_profile or {"display_name": twin_name},
        memory_text=memory_text,
        recent_history=recent_history or [],
        people_store=people_store,
        max_radar=2,
    )

    if not followups and not emails and not contacts_pending and not cards:
        if kind == "morning":
            lines.append("\n• 暂时没有积压的紧急邮件或待跟进事项，今天可以专注推进主线工作。")
            lines.append("• 聊天里随口告诉我「明天提醒我… / 2 小时后跟进…」，我会自动帮你盯着进度。")
        else:
            lines.append("\n• 今天所有已知跟进项都已清空，好好休息。")
            lines.append("• 如果明天有要紧的邮件、找人或日程，现在说一句我记进明早晨报里。")
    elif not followups and not emails and not contacts_pending and cards:
        lines.append("\n结合你的身份目标与近期动态，我替你挑出下面几件值得现在关注的行业雷达与下一步动作（可直接点赞、纠正偏好或一键执行）：")

    fallback_body = "\n".join(lines)

    # Optionally polish with LLM for natural personal-assistant tone
    body = fallback_body
    if llm_backend is not None and (followups or emails or contacts_pending):
        try:
            prompt = (
                f"你是 {twin_name} 的私人数字分身（类似 Today AI 的克制、温暖、高效风格）。"
                f"请把下面这些真实信号整理成一份简短清晰的{'晨间简报' if kind == 'morning' else '晚间收束'}，"
                "不超过 180 字，分条列出重点和 1 句下一步建议，不要编造任何未提供的信息：\n\n"
                + fallback_body
            )
            if hasattr(llm_backend, "_call"):
                polished, _, _ = llm_backend._call(
                    system="你是高效克制的私人 AI 助理，用中文输出简洁结构化简报。",
                    user=prompt,
                    max_tokens=500,
                )
                if polished and len(polished.strip()) > 20:
                    body = f"{title}\n\n{polished.strip()}"
        except Exception:
            pass

    return {
        "kind": kind,
        "title": title,
        "body": body,
        "cards": cards,
        "date": local_now.strftime("%Y-%m-%d"),
        "counts": {
            "followups": len(followups),
            "emails": len(emails),
            "contacts": len(contacts_pending),
            "schedules": len(schedules),
            "cards": len(cards),
        },
        "generated_at": _utc_now().isoformat(),
    }


# ── Silent Background Patrol (Gmail new human emails + GitHub commits/PRs + Contact replies) ──

_PATROL_LOCK = threading.Lock()
_SEEN_MAIL_IDS: dict[str, set[str]] = {}
_SEEN_GH_IDS: dict[str, set[str]] = {}

_NOISE_SENDER_RE = re.compile(
    r"(no-?reply|donotreply|mailer-daemon|notifications?@|newsletter|marketing|updates?@|billing@|digest@)",
    re.I,
)


def _is_noise_email(sender: str, subject: str) -> bool:
    if _NOISE_SENDER_RE.search(sender or ""):
        return True
    low_sub = (subject or "").lower()
    return any(k in low_sub for k in ("unsubscribe", "verification code", "验证码", "security alert", "receipt for"))


def patrol_gmail(
    twin_id: str,
    *,
    connectors_mod: Any,
    people_store: Any = None,
    llm_backend: Any = None,
) -> list[dict[str, Any]]:
    """Check connected Gmail for brand-new important unread human emails (anti-spam + baseline seed)."""
    if connectors_mod is None:
        return []
    held_mail = connectors_mod.held(twin_id, "mail")
    mail_creds = (held_mail or {}).get("config") if isinstance(held_mail, dict) else None
    if not isinstance(mail_creds, dict) or mail_creds.get("method") != "google_oauth":
        return []
    try:
        from . import gmail_oauth

        msgs = gmail_oauth.list_and_read_gmail(
            mail_creds,
            query="newer_than:1d",
            unread_only=True,
            max_results=8,
            twin_id=twin_id,
            connectors_mod=connectors_mod,
        )
    except Exception as exc:
        log.debug("patrol_gmail skipped for %s: %s", twin_id, exc)
        return []

    alerts: list[dict[str, Any]] = []
    with _PATROL_LOCK:
        first_run = twin_id not in _SEEN_MAIL_IDS
        seen = _SEEN_MAIL_IDS.setdefault(twin_id, set())
        if first_run:
            for m in msgs:
                if m.get("id"):
                    seen.add(str(m["id"]))
            return []

        fresh = [m for m in msgs if m.get("id") and str(m["id"]) not in seen]
        for m in fresh:
            seen.add(str(m["id"]))

    # Match against Contacts + filter noise
    contacts = []
    if people_store is not None:
        try:
            contacts = people_store.list_contacts(twin_id)
        except Exception:
            contacts = []
    contact_by_email = {
        str((c.get("person") or {}).get("email") or "").strip().lower(): c
        for c in contacts
        if (c.get("person") or {}).get("email")
    }

    for m in fresh[:3]:
        sender = str(m.get("from") or "")
        subject = str(m.get("subject") or "(无主题)")
        snippet = str(m.get("snippet") or "").strip()
        if _is_noise_email(sender, subject):
            continue
        email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", sender)
        sender_addr = email_match.group(0).lower() if email_match else ""
        sender_name = sender.split("<")[0].strip().strip('"') or sender_addr or sender

        matched_contact = contact_by_email.get(sender_addr)
        if matched_contact and people_store is not None:
            cname = str((matched_contact.get("person") or {}).get("name") or sender_name)
            reply_draft = f"Hi {cname}，感谢回复！收到你的信息，我们随时可以约个 15 分钟通话进一步细聊，你看这周什么时间方便？"
            if llm_backend is not None and hasattr(llm_backend, "_call"):
                try:
                    drafted, _, _ = llm_backend._call(
                        system="你是用户的私人数字分身，帮用户起草一封简短自然、礼貌高效的邮件回复（不超过 100 字，不要带主题行）。",
                        user=f"联系人：{cname}\n邮件主题：{subject}\n对方刚刚回复：{snippet}\n请直接输出回复正文：",
                        max_tokens=300,
                    )
                    if drafted and len(drafted.strip()) > 6:
                        reply_draft = drafted.strip()
                except Exception:
                    pass

            existing_msgs = list(matched_contact.get("messages") or [])
            now_label = _utc_now().strftime("%H:%M")
            existing_msgs.append({
                "id": f"m_in_{uuid.uuid4().hex[:8]}",
                "sender": "contact",
                "text": f"[{subject}] {snippet}",
                "at": now_label,
                "status": "received",
                "delivery_status": "received_email",
            })

            auto_mode = matched_contact.get("policy") == "auto_reply" and not matched_contact.get("takeOver")
            if auto_mode:
                from . import outreach_mail

                send_res = outreach_mail.send_outreach_email(
                    sender_addr,
                    subject if subject.lower().startswith("re:") else f"Re: {subject}",
                    reply_draft,
                    imap_config=mail_creds,
                    twin_id=twin_id,
                    connectors_mod=connectors_mod,
                )
                existing_msgs.append({
                    "id": f"m_auto_{uuid.uuid4().hex[:8]}",
                    "sender": "twin",
                    "text": reply_draft,
                    "at": now_label,
                    "status": "sent",
                    "delivery_status": "delivered_email" if send_res.get("delivered") else "email_failed",
                })
                try:
                    people_store.update_contact(
                        twin_id,
                        matched_contact["id"],
                        messages=existing_msgs,
                        status="waiting",
                        unread=False,
                    )
                except Exception:
                    pass
                alerts.append({
                    "source": "proactive-mail",
                    "event_type": "contact_auto_replied",
                    "urgency": "normal",
                    "title": f"🤖 已自动回复 · {cname}",
                    "body": f"🤖 联系人 {cname} 刚回复了邮件《{subject}》：“{snippet[:120]}”\n\n我已按你的全自动授权直接回复：\n“{reply_draft}”",
                    "memory_text": f"联系人 {cname} 回信《{subject}》，分身已自动回复。",
                })
            else:
                existing_msgs.append({
                    "id": f"m_draft_{uuid.uuid4().hex[:8]}",
                    "sender": "twin",
                    "text": reply_draft,
                    "at": now_label,
                    "status": "draft",
                })
                try:
                    people_store.update_contact(
                        twin_id,
                        matched_contact["id"],
                        messages=existing_msgs,
                        status="draft_ready",
                        unread=True,
                    )
                except Exception:
                    pass
                alerts.append({
                    "source": "proactive-mail",
                    "event_type": "contact_reply",
                    "urgency": "high",
                    "title": f"💌 联系人回信 · {cname}",
                    "body": (
                        f"💌 联系人 {cname} 回复了你的邮件《{subject}》：\n“{snippet[:160]}”\n\n"
                        f"我帮你起草好了回复：\n“{reply_draft}”\n\n"
                        f"可以直接发送吗？另外以后 {cname} 再回消息，还需要先问你，还是以后直接自动回复？"
                    ),
                    "memory_text": f"联系人 {cname} 回复邮件《{subject}》：{snippet[:120]}",
                })
        else:
            alerts.append({
                "source": "proactive-mail",
                "event_type": "important_email",
                "urgency": "normal",
                "title": f"📧 新邮件 · {sender_name}",
                "body": f"📧 刚收到来自 {sender_name} 的新邮件《{subject}》：\n“{snippet[:160]}”\n\n需要我帮你总结详情或起草回复吗？",
                "memory_text": f"收到 {sender_name} 的邮件《{subject}》：{snippet[:120]}",
            })
    return alerts


def patrol_github(
    twin_id: str,
    *,
    connectors_mod: Any,
) -> list[dict[str, Any]]:
    """Check connected GitHub for brand-new commits, merged/opened PRs, and issue/PR comments."""
    if connectors_mod is None:
        return []
    gh = connectors_mod.held(twin_id, "git")
    tok = str(((gh or {}).get("config") or {}).get("token") or "")
    if not tok:
        return []
    try:
        import httpx

        headers = {
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "Loka-Twin-Patrol",
        }
        with httpx.Client(timeout=12.0, headers=headers) as client:
            me = client.get("https://api.github.com/user")
            if me.status_code >= 400:
                return []
            login = str(me.json().get("login") or "").strip()
            if not login:
                return []
            ev_resp = client.get(f"https://api.github.com/users/{login}/received_events", params={"per_page": 12})
            if ev_resp.status_code >= 400:
                return []
            events = ev_resp.json()
            if not isinstance(events, list):
                return []
    except Exception as exc:
        log.debug("patrol_github skipped for %s: %s", twin_id, exc)
        return []

    with _PATROL_LOCK:
        first_run = twin_id not in _SEEN_GH_IDS
        seen = _SEEN_GH_IDS.setdefault(twin_id, set())
        if first_run:
            for e in events:
                if e.get("id"):
                    seen.add(str(e["id"]))
            return []
        fresh = [e for e in events if e.get("id") and str(e["id"]) not in seen]
        for e in fresh:
            seen.add(str(e["id"]))

    lines: list[str] = []
    for e in fresh[:5]:
        etype = str(e.get("type") or "")
        actor = str((e.get("actor") or {}).get("login") or "")
        repo = str((e.get("repo") or {}).get("name") or "")
        payload = e.get("payload") or {}
        if etype == "PushEvent":
            commits = payload.get("commits") or []
            if commits:
                msg = str(commits[-1].get("message") or "").splitlines()[0][:80]
                lines.append(f"• {actor} 向 {repo} 提交了 {len(commits)} 个 commit：{msg}")
        elif etype == "PullRequestEvent":
            action = str(payload.get("action") or "")
            pr = payload.get("pull_request") or {}
            title = str(pr.get("title") or "")[:80]
            num = pr.get("number") or ""
            if action == "closed" and pr.get("merged"):
                lines.append(f"• {actor} 在 {repo} 合并了 PR #{num}《{title}》")
            elif action == "opened":
                lines.append(f"• {actor} 在 {repo} 新建了 PR #{num}《{title}》")
        elif etype in ("IssueCommentEvent", "PullRequestReviewCommentEvent"):
            comment_body = str((payload.get("comment") or {}).get("body") or "").splitlines()[0][:80]
            issue_title = str(((payload.get("issue") or payload.get("pull_request") or {}).get("title")) or "")[:60]
            if comment_body:
                lines.append(f"• {actor} 在 {repo}《{issue_title}》下评论：{comment_body}")

    if not lines:
        return []
    summary = "\n".join(lines)
    return [{
        "source": "proactive-github",
        "event_type": "github_activity",
        "urgency": "normal",
        "title": f"🐙 GitHub 新动态（{len(lines)} 条）",
        "body": f"🐙 刚监测到你关注的仓库有新进展：\n{summary}\n\n需要我帮你看具体改动或总结影响吗？",
        "memory_text": f"GitHub 动态：{summary[:180]}",
    }]


# ═══════════ Personalized Project/News Radar + Next-Step Cards + Feedback ═══════════

_SEEN_RADAR_URLS: dict[str, set[str]] = {}
_FEEDBACK_PREFS: dict[str, list[dict[str, str]]] = {}


def record_card_feedback(
    twin_id: str,
    *,
    card_id: str,
    verdict: str,
    correction: str = "",
    card_title: str = "",
    card_kind: str = "",
) -> dict[str, Any]:
    """Store user like/dislike/correction for a proactive card and return a memory line."""
    v = verdict if verdict in ("up", "down", "correct") else "up"
    corr = (correction or "").strip()[:300]
    with _PATROL_LOCK:
        prefs = _FEEDBACK_PREFS.setdefault(twin_id, [])
        prefs.append({
            "card_id": card_id,
            "verdict": v,
            "correction": corr,
            "title": card_title[:120],
            "kind": card_kind[:32],
            "at": _utc_now().isoformat(),
        })
        if len(prefs) > 50:
            del prefs[:-50]

    if v == "up":
        mem = f"用户赞同了主动推荐「{card_title}」（类别：{card_kind or 'radar'}），以后可多关注类似方向。"
    elif v == "down":
        mem = f"用户否定了主动推荐「{card_title}」（类别：{card_kind or 'radar'}），以后减少推送这类泛泛或不相关的内容。"
    else:
        mem = f"用户纠正了分身的主动关注偏好（针对「{card_title}」）：{corr}"
    return {"ok": True, "card_id": card_id, "verdict": v, "correction": corr, "memory_text": mem}


def _extract_radar_topics(
    twin_id: str,
    twin_profile: dict[str, Any],
    memory_text: str,
    recent_history: list[tuple[str, str]],
) -> list[str]:
    """Derive 1-2 concrete search queries tailored to this user's identity, memory, and recent chat."""
    about = str(twin_profile.get("about") or twin_profile.get("resident_context") or "").strip()
    current = str(twin_profile.get("current_thing") or "").strip()
    recent_user = " ".join(txt for role, txt in recent_history[-8:] if role == "user")[:400]
    with _PATROL_LOCK:
        prefs = list(_FEEDBACK_PREFS.get(twin_id, []))[-5:]
    corrections = " ".join(p["correction"] for p in prefs if p.get("correction"))

    combined = " | ".join(x for x in (corrections, current, about, recent_user, memory_text[:300]) if x).strip()
    if not combined:
        return []

    topics: list[str] = []
    if corrections:
        topics.append(corrections[:80])
    if current:
        topics.append(current[:80])
    elif about:
        first_clause = re.split(r"[，,。.;；\n]", about)[0].strip()
        if first_clause:
            topics.append(first_clause[:64])

    if recent_user and len(topics) < 2:
        m = re.search(r"((?:AI|Web3|DePIN|Agent|FP8|PoUW|LLM|SaaS|Crypto|算力|融资|投资|模型)[^\n，。！？,!?]{2,28})", recent_user, re.I)
        if m:
            cand = m.group(1).strip()
            if all(cand.lower() not in t.lower() for t in topics):
                topics.append(cand)

    return [t for t in topics if len(t) >= 2][:2]


def _search_radar_items(query: str, *, limit: int = 4) -> list[dict[str, str]]:
    """Query Exa (recent 7 days) or self-hosted SearXNG for fresh projects/news."""
    import os
    import httpx

    exa_key = os.getenv("LOKA_EXA_API_KEY", "").strip()
    if exa_key:
        try:
            since = (_utc_now() - timedelta(days=7)).strftime("%Y-%m-%dT00:00:00.000Z")
            resp = httpx.post(
                "https://api.exa.ai/search",
                headers={"x-api-key": exa_key, "Content-Type": "application/json"},
                json={
                    "query": f"{query} latest project launch funding news",
                    "numResults": limit,
                    "startPublishedDate": since,
                    "contents": {"text": {"maxCharacters": 360}},
                },
                timeout=12.0,
            )
            if resp.status_code == 200:
                rows = (resp.json() or {}).get("results") or []
                out: list[dict[str, str]] = []
                for r in rows:
                    url = str(r.get("url") or "").strip()
                    title = str(r.get("title") or "").strip()
                    text = str(r.get("text") or "").strip().replace("\n", " ")[:220]
                    if url and title:
                        out.append({"title": title[:110], "url": url, "snippet": text})
                if out:
                    return out
        except Exception as exc:
            log.debug("Exa radar query failed: %s", exc)

    searx = os.getenv("LOKA_SEARXNG_URL", "").strip().rstrip("/")
    if searx:
        try:
            resp = httpx.get(
                f"{searx}/search",
                params={"q": f"{query} news launch", "format": "json", "time_range": "week"},
                timeout=10.0,
            )
            if resp.status_code == 200:
                rows = (resp.json() or {}).get("results") or []
                out = []
                for r in rows[:limit]:
                    url = str(r.get("url") or "").strip()
                    title = str(r.get("title") or "").strip()
                    text = str(r.get("content") or "").strip().replace("\n", " ")[:220]
                    if url and title:
                        out.append({"title": title[:110], "url": url, "snippet": text})
                return out
        except Exception as exc:
            log.debug("SearXNG radar query failed: %s", exc)
    return []


def build_proactive_cards(
    twin_id: str,
    *,
    twin_profile: dict[str, Any],
    memory_text: str = "",
    recent_history: list[tuple[str, str]] | None = None,
    people_store: Any = None,
    max_radar: int = 2,
) -> list[dict[str, Any]]:
    """Generate personalized proactive cards: Next-Step actions + Live Project/News Radar."""
    cards: list[dict[str, Any]] = []
    history = recent_history or []

    # 1. Next-step card from contacts / recent searches
    if people_store is not None:
        try:
            contacts = people_store.list_contacts(twin_id)
            drafts = [c for c in contacts if c.get("status") in ("draft_ready", "drafting")]
            if drafts:
                names = "、".join(str(c.get("person", {}).get("name") or c.get("name") or "") for c in drafts[:3] if (c.get("person", {}).get("name") or c.get("name")))
                cards.append({
                    "id": f"pc_{uuid.uuid4().hex[:8]}",
                    "kind": "next_step",
                    "badge": "下一步建议",
                    "title": f"有 {len(drafts)} 份外联草稿待你确认发送",
                    "why": f"已为 {names or '候选人'} 准备好定制开场白，趁热度发出去更容易拿到回复。",
                    "summary": f"涉及联系人：{names}" if names else "可直接批量确认发送，或先让我微调措辞。",
                    "action_label": "一键发送草稿",
                    "action_prompt": "帮我把待确认的外联草稿展示出来，确认没问题就直接发出去。",
                })
            else:
                searches = people_store.list_searches(twin_id)
                if searches:
                    latest = searches[0]
                    matches = latest.get("matches") or []
                    if matches:
                        top_names = "、".join(str(m.get("name") or "") for m in matches[:3] if m.get("name"))
                        cards.append({
                            "id": f"pc_{uuid.uuid4().hex[:8]}",
                            "kind": "opportunity",
                            "badge": "人脉机会",
                            "title": f"上次找到的 {len(matches)} 位匹配人选还未联系",
                            "why": f"检索「{str(latest.get('query') or '')[:32]}」找到了 {top_names}，建议先给前 2 位写一版定制开场白。",
                            "summary": f"优先推荐：{top_names}",
                            "action_label": "一键起草开场白",
                            "action_prompt": f"帮我给上次找到的 {top_names} 起草定制外联开场白，先给我看内容。",
                        })
        except Exception:
            pass

    # 2. Personalized Project / News Radar cards
    topics = _extract_radar_topics(twin_id, twin_profile, memory_text, history)
    with _PATROL_LOCK:
        seen_urls = _SEEN_RADAR_URLS.setdefault(twin_id, set())

    radar_added = 0
    for topic in topics:
        if radar_added >= max_radar:
            break
        hits = _search_radar_items(topic, limit=4)
        for h in hits:
            if radar_added >= max_radar:
                break
            url = h["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)
            cards.append({
                "id": f"pc_{uuid.uuid4().hex[:8]}",
                "kind": "radar",
                "badge": "行业雷达",
                "title": h["title"],
                "why": f"与你正在关注的「{topic}」高度相关，来自近期全网公开动态。",
                "summary": h["snippet"] or "点击一键深挖，我用内置浏览器读完原文并提炼对你有用的结论。",
                "source_url": url,
                "action_label": "一键深挖解读",
                "action_prompt": f"帮我打开并深入解读这篇最新动态：{url}（标题：{h['title']}），结合我当前做的项目说说有什么机会或启发。",
            })
            radar_added += 1

    return cards
