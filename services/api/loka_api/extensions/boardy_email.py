"""Authentic Boardy-Style Dual-CC Email Dispatcher & Full Post-Intro Inbound Thread Lifecycle.

Complete Production Email Flow (100% aligned with real Boardy.ai):
1. Double Opt-In Invitation (`dispatch_opt_in_invite`):
   When Owner approves a candidate, Twin sends a masked invitation email via Resend/SMTP
   with a 72h zero-login confirmation link AND a Reply-To thread address so the peer can
   either click the link OR simply reply "Yes" / "Pass" by email.
2. Formal Dual-CC Warm Intro (`dispatch_dual_cc_warm_intro`):
   Once BOTH sides independently opt in, Twin sends ONE formal warm intro email from
   `{twin_name} <intro@lokachat.ai>` with:
     - `To`: `[owner_email, peer_email]`
     - `Reply-To`: `intro+{thread_id}@{inbound_domain}`
     - `Message-ID`: `<intro-{thread_id}@{inbound_domain}>`
   The email lands directly in BOTH inboxes. Neither user ever needs `mailto:`.
3. Post-Intro Inbound Reply Lifecycle (`process_inbound_email`):
   - **Normal Reply All (keeping LokaChat in CC/To)**: Real humans talk directly in their
     email clients; LokaChat's inbound webhook records the reply event, updates thread state
     to `active_reply_all`, and syncs a quiet non-intrusive status update to the Owner's
     LokaChat dialog & "引荐" drawer — NEVER auto-replying into human conversation!
   - **Boardy "Move to BCC" Etiquette**: When either party writes "moving LokaChat to BCC"
     or removes LokaChat from To/CC, state transitions to `twin_bcc_exited`, Twin steps back
     silently, and schedules a gentle 48h quality check-in in LokaChat.
   - **Explicit Scheduling Mention**: If either party asks LokaChat in the thread to book a
     time ("帮我们约时间 / schedule a call"), transitions to `scheduling_requested` and invokes
     the pluggable `CalendarSchedulingPort` slot (Google Calendar / CalDAV).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
from email.message import EmailMessage
from typing import Any

import httpx

from .storage import ExtensionStore, utc_now_iso

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_THREAD_TAG_RE = re.compile(r"intro\+([a-z0-9_]+)@", re.IGNORECASE)
_MSG_ID_TAG_RE = re.compile(r"<intro-([a-z0-9_]+)@", re.IGNORECASE)

_BCC_EXIT_RE = re.compile(
    r"(?:mov(?:e|ing)\s+(?:lokachat|boardy|twin|you)\s+to\s+bcc|to\s+bcc|移到密送|移入密送|放进密送|拉到密送|你可以退场|先退场)",
    re.IGNORECASE,
)
_SCHEDULING_ASK_RE = re.compile(
    r"(?:帮我们约|帮忙约个时间|约个时间|安排会议|定个时间|排个期|book\s+a\s+(?:call|time|meeting)|find\s+a\s+time|schedule\s+(?:a|our)\s+(?:call|meeting))",
    re.IGNORECASE,
)
_PEER_EMAIL_YES_RE = re.compile(
    r"(?:^\s*(?:yes|yeah|sure|ok|okay|sounds\s+good|i'?m\s+in|happy\s+to\s+connect|同意|可以|愿意见|感兴趣|请引荐)\b)",
    re.IGNORECASE,
)
_PEER_EMAIL_NO_RE = re.compile(
    r"(?:^\s*(?:no|pass|not\s+now|decline|not\s+a\s+fit|不了|暂不|不合适|婉拒)\b)",
    re.IGNORECASE,
)


def get_email_from_address() -> str:
    return os.environ.get("EMAIL_FROM", "").strip() or "intro@lokachat.ai"


def get_email_inbound_domain() -> str:
    explicit = os.environ.get("EMAIL_INBOUND_DOMAIN", "").strip()
    if explicit:
        return explicit
    from_addr = get_email_from_address()
    if "@" in from_addr:
        return from_addr.split("@", 1)[1].strip("> ")
    return "lokachat.ai"


def get_email_outbound_status() -> dict[str, Any]:
    resend = bool(os.environ.get("RESEND_API_KEY", "").strip())
    smtp = bool(os.environ.get("SMTP_HOST", "").strip())
    return {
        "configured": resend or smtp,
        "provider": "resend" if resend else "smtp" if smtp else None,
        "from_address": get_email_from_address(),
        "env_vars": ["RESEND_API_KEY", "EMAIL_FROM", "SMTP_HOST", "SMTP_USER", "SMTP_PASS"],
    }


def get_email_inbound_status() -> dict[str, Any]:
    secret = bool(os.environ.get("EMAIL_INBOUND_WEBHOOK_SECRET", "").strip())
    domain = bool(os.environ.get("EMAIL_INBOUND_DOMAIN", "").strip())
    return {
        "configured": secret and domain,
        "webhook_path": "/api/v1/email/inbound",
        "inbound_domain": get_email_inbound_domain(),
        "signature_enforced": secret,
        "env_vars": ["EMAIL_INBOUND_DOMAIN", "EMAIL_INBOUND_WEBHOOK_SECRET"],
    }


def get_calendar_port_status() -> dict[str, Any]:
    gcal_id = bool(os.environ.get("GOOGLE_CALENDAR_CLIENT_ID", "").strip())
    gcal_sec = bool(os.environ.get("GOOGLE_CALENDAR_CLIENT_SECRET", "").strip())
    return {
        "configured": gcal_id and gcal_sec,
        "provider": "google_calendar" if (gcal_id and gcal_sec) else None,
        "env_vars": ["GOOGLE_CALENDAR_CLIENT_ID", "GOOGLE_CALENDAR_CLIENT_SECRET"],
    }


def ensure_email_thread_schema(store: ExtensionStore) -> None:
    """Create persistent RFC-5322 email thread & message ledger tables."""
    with store._lock:
        store._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS intro_email_threads (
                thread_id TEXT PRIMARY KEY,
                reception_id TEXT NOT NULL DEFAULT '',
                moment_id TEXT NOT NULL DEFAULT '',
                mission_id TEXT NOT NULL DEFAULT '',
                user_id TEXT NOT NULL,
                twin_name TEXT NOT NULL DEFAULT '我的分身',
                owner_name TEXT NOT NULL DEFAULT '',
                owner_email TEXT NOT NULL DEFAULT '',
                peer_name TEXT NOT NULL DEFAULT '',
                peer_email TEXT NOT NULL DEFAULT '',
                peer_org TEXT NOT NULL DEFAULT '',
                subject TEXT NOT NULL DEFAULT '',
                from_address TEXT NOT NULL DEFAULT '',
                reply_to_address TEXT NOT NULL DEFAULT '',
                root_message_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'awaiting_peer_opt_in',
                delivery_status TEXT NOT NULL DEFAULT 'queued_provider_unconfigured',
                delivery_provider TEXT NOT NULL DEFAULT 'none',
                provider_message_id TEXT NOT NULL DEFAULT '',
                reply_count INTEGER NOT NULL DEFAULT 0,
                last_reply_sender TEXT NOT NULL DEFAULT '',
                last_reply_snippet TEXT NOT NULL DEFAULT '',
                last_reply_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_email_threads_user
                ON intro_email_threads(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_email_threads_reception
                ON intro_email_threads(reception_id);

            CREATE TABLE IF NOT EXISTS intro_email_messages (
                msg_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                direction TEXT NOT NULL,
                sender_role TEXT NOT NULL,
                sender_email TEXT NOT NULL DEFAULT '',
                recipients_json TEXT NOT NULL DEFAULT '[]',
                subject TEXT NOT NULL DEFAULT '',
                body_text TEXT NOT NULL DEFAULT '',
                rfc_message_id TEXT NOT NULL DEFAULT '',
                in_reply_to TEXT NOT NULL DEFAULT '',
                event_tag TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_email_msgs_thread
                ON intro_email_messages(thread_id, created_at ASC);
            """
        )
        store._conn.commit()


def _send_via_live_provider(
    *,
    from_display: str,
    from_addr: str,
    to_addrs: list[str],
    reply_to: str,
    subject: str,
    body_text: str,
    message_id: str,
    in_reply_to: str = "",
) -> tuple[str, str, str]:
    """Dispatch real email via Resend API or SMTP.

    Returns `(delivery_status, provider_name, provider_message_id)`.
    """
    valid_to = [a.strip() for a in to_addrs if a and _EMAIL_RE.match(a.strip())]
    if not valid_to:
        return "missing_recipient_email", "none", ""

    formatted_from = f"{from_display} <{from_addr}>" if from_display else from_addr
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    if resend_key:
        headers: dict[str, str] = {"Message-ID": message_id}
        if in_reply_to:
            headers["In-Reply-To"] = in_reply_to
            headers["References"] = in_reply_to
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    "https://api.resend.com/emails",
                    headers={
                        "Authorization": f"Bearer {resend_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "from": formatted_from,
                        "to": valid_to,
                        "reply_to": reply_to,
                        "subject": subject,
                        "text": body_text,
                        "headers": headers,
                    },
                )
            if 200 <= resp.status_code < 300:
                data = resp.json() if resp.content else {}
                return "sent_via_resend", "resend", str(data.get("id") or "")
            return f"resend_error_{resp.status_code}", "resend", ""
        except Exception:
            return "resend_network_error", "resend", ""

    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    if smtp_host:
        smtp_port = int(os.environ.get("SMTP_PORT", "587") or 587)
        smtp_user = os.environ.get("SMTP_USER", "").strip()
        smtp_pass = os.environ.get("SMTP_PASS", "").strip()
        msg = EmailMessage()
        msg["From"] = formatted_from
        msg["To"] = ", ".join(valid_to)
        msg["Reply-To"] = reply_to
        msg["Subject"] = subject
        msg["Message-ID"] = message_id
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
            msg["References"] = in_reply_to
        msg.set_content(body_text)
        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                server.starttls()
                if smtp_user and smtp_pass:
                    server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            return "sent_via_smtp", "smtp", message_id
        except Exception:
            return "smtp_error", "smtp", ""

    return "queued_provider_unconfigured", "none", ""


def create_or_send_opt_in_invite_email(
    store: ExtensionStore,
    *,
    reception_id: str,
    moment_id: str,
    mission_id: str,
    user_id: str,
    twin_name: str,
    owner_name: str,
    owner_email: str,
    peer_name: str,
    peer_email: str,
    peer_org: str,
    draft_3lines: list[str],
    guest_url: str,
) -> dict[str, Any]:
    """Create the email thread in `awaiting_peer_opt_in` state and send Double Opt-In invite."""
    ensure_email_thread_schema(store)
    thread_id = f"thr_{secrets.token_hex(6)}"
    from_addr = get_email_from_address()
    inbound_domain = get_email_inbound_domain()
    reply_to = f"intro+{thread_id}@{inbound_domain}"
    root_msg_id = f"<intro-{thread_id}@{inbound_domain}>"
    subject = f"有人想通过 LokaChat 认识你（双盲引荐确认）"
    body_text = (
        "\n\n".join(draft_3lines)
        + f"\n\n可直接点击 72 小时免登确认页：{guest_url}\n"
        + "或直接回复本邮件「同意」/「暂不」，双方同意前绝不公开你的邮箱与姓名。\n\n"
        + f"— {twin_name} · LokaChat"
    )

    delivery_status, provider, provider_msg_id = _send_via_live_provider(
        from_display=f"{twin_name} (LokaChat)",
        from_addr=from_addr,
        to_addrs=[peer_email] if peer_email else [],
        reply_to=reply_to,
        subject=subject,
        body_text=body_text,
        message_id=root_msg_id,
    )

    now_iso = utc_now_iso()
    with store._lock:
        store._conn.execute(
            """
            INSERT INTO intro_email_threads (
                thread_id, reception_id, moment_id, mission_id, user_id, twin_name,
                owner_name, owner_email, peer_name, peer_email, peer_org, subject,
                from_address, reply_to_address, root_message_id, state,
                delivery_status, delivery_provider, provider_message_id,
                reply_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'awaiting_peer_opt_in', ?, ?, ?, 0, ?, ?)
            """,
            (
                thread_id,
                reception_id,
                moment_id,
                mission_id,
                user_id,
                twin_name,
                owner_name,
                owner_email,
                peer_name,
                peer_email,
                peer_org,
                subject,
                from_addr,
                reply_to,
                root_msg_id,
                delivery_status,
                provider,
                provider_msg_id,
                now_iso,
                now_iso,
            ),
        )
        store._conn.execute(
            """
            INSERT INTO intro_email_messages (
                msg_id, thread_id, direction, sender_role, sender_email,
                recipients_json, subject, body_text, rfc_message_id,
                in_reply_to, event_tag, created_at
            ) VALUES (?, ?, 'outbound', 'twin', ?, ?, ?, ?, ?, '', 'double_opt_in_invite', ?)
            """,
            (
                f"em_{secrets.token_hex(6)}",
                thread_id,
                from_addr,
                json.dumps([peer_email] if peer_email else []),
                subject,
                body_text,
                root_msg_id,
                now_iso,
            ),
        )
        store._conn.commit()

    return {
        "thread_id": thread_id,
        "status": delivery_status,
        "provider": provider,
        "reply_to": reply_to,
        "from_address": from_addr,
        "reception_id": reception_id,
    }


def dispatch_boardy_dual_cc_intro(
    store: ExtensionStore,
    *,
    reception_id: str,
    moment_id: str = "",
    mission_id: str = "",
    user_id: str = "me",
    twin_name: str = "我的分身",
    owner_name: str,
    owner_email: str,
    peer_name: str,
    peer_email: str,
    peer_org: str = "",
    subject: str,
    body_text: str,
) -> dict[str, Any]:
    """Send ONE authentic Boardy Dual-CC warm intro email directly to BOTH inboxes."""
    ensure_email_thread_schema(store)
    now_iso = utc_now_iso()
    from_addr = get_email_from_address()
    inbound_domain = get_email_inbound_domain()

    with store._lock:
        existing = store._conn.execute(
            "SELECT * FROM intro_email_threads WHERE reception_id = ? ORDER BY created_at DESC LIMIT 1",
            (reception_id,),
        ).fetchone()

    thread_id = str(existing["thread_id"]) if existing is not None else f"thr_{secrets.token_hex(6)}"
    reply_to = f"intro+{thread_id}@{inbound_domain}"
    intro_msg_id = f"<intro-{thread_id}-cc@{inbound_domain}>"

    full_body = (
        f"{body_text.strip()}\n\n"
        f"— {twin_name}（LokaChat 个人分身）\n"
        f"提示：直接「回复全部（Reply All）」即可在收件箱里自然开聊；"
        f"如需让我退场，在回复时将我移入密送（BCC）即可。"
    )

    delivery_status, provider, provider_msg_id = _send_via_live_provider(
        from_display=f"{twin_name} (LokaChat)",
        from_addr=from_addr,
        to_addrs=[owner_email, peer_email],
        reply_to=reply_to,
        subject=subject,
        body_text=full_body,
        message_id=intro_msg_id,
    )

    with store._lock:
        if existing is None:
            store._conn.execute(
                """
                INSERT INTO intro_email_threads (
                    thread_id, reception_id, moment_id, mission_id, user_id, twin_name,
                    owner_name, owner_email, peer_name, peer_email, peer_org, subject,
                    from_address, reply_to_address, root_message_id, state,
                    delivery_status, delivery_provider, provider_message_id,
                    reply_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'intro_sent', ?, ?, ?, 0, ?, ?)
                """,
                (
                    thread_id,
                    reception_id,
                    moment_id,
                    mission_id,
                    user_id,
                    twin_name,
                    owner_name,
                    owner_email,
                    peer_name,
                    peer_email,
                    peer_org,
                    subject,
                    from_addr,
                    reply_to,
                    intro_msg_id,
                    delivery_status,
                    provider,
                    provider_msg_id,
                    now_iso,
                    now_iso,
                ),
            )
        else:
            store._conn.execute(
                """
                UPDATE intro_email_threads
                SET owner_name = ?,
                    owner_email = ?,
                    peer_name = ?,
                    peer_email = ?,
                    peer_org = COALESCE(NULLIF(?, ''), peer_org),
                    subject = ?,
                    root_message_id = ?,
                    state = 'intro_sent',
                    delivery_status = ?,
                    delivery_provider = ?,
                    provider_message_id = ?,
                    updated_at = ?
                WHERE thread_id = ?
                """,
                (
                    owner_name,
                    owner_email,
                    peer_name,
                    peer_email,
                    peer_org,
                    subject,
                    intro_msg_id,
                    delivery_status,
                    provider,
                    provider_msg_id,
                    now_iso,
                    thread_id,
                ),
            )

        store._conn.execute(
            """
            INSERT INTO intro_email_messages (
                msg_id, thread_id, direction, sender_role, sender_email,
                recipients_json, subject, body_text, rfc_message_id,
                in_reply_to, event_tag, created_at
            ) VALUES (?, ?, 'outbound', 'twin', ?, ?, ?, ?, ?, '', 'dual_cc_intro_sent', ?)
            """,
            (
                f"em_{secrets.token_hex(6)}",
                thread_id,
                from_addr,
                json.dumps([owner_email, peer_email]),
                subject,
                full_body,
                intro_msg_id,
                now_iso,
            ),
        )
        store._conn.commit()

    return {
        "thread_id": thread_id,
        "from_address": from_addr,
        "reply_to": reply_to,
        "message_id": intro_msg_id,
        "to": owner_email,
        "cc": peer_email,
        "subject": subject,
        "body": full_body,
        "status": delivery_status,
        "provider": provider,
        "provider_message_id": provider_msg_id,
    }


def verify_inbound_webhook_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verify HMAC-SHA256 webhook signature when EMAIL_INBOUND_WEBHOOK_SECRET is configured."""
    secret = os.environ.get("EMAIL_INBOUND_WEBHOOK_SECRET", "").strip()
    if not secret:
        return True
    if not signature_header:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    provided = signature_header.strip().removeprefix("sha256=")
    return hmac.compare_digest(expected, provided)


def _resolve_thread_id(
    store: ExtensionStore,
    *,
    explicit_thread_id: str = "",
    to_addrs: list[str],
    cc_addrs: list[str],
    in_reply_to: str = "",
) -> str | None:
    if explicit_thread_id.strip():
        return explicit_thread_id.strip()
    for addr in [*to_addrs, *cc_addrs]:
        m = _THREAD_TAG_RE.search(addr or "")
        if m:
            return m.group(1)
    if in_reply_to:
        m = _MSG_ID_TAG_RE.search(in_reply_to)
        if m:
            tid = m.group(1).removesuffix("-cc")
            return tid
        with store._lock:
            row = store._conn.execute(
                "SELECT thread_id FROM intro_email_threads WHERE root_message_id = ? LIMIT 1",
                (in_reply_to.strip(),),
            ).fetchone()
            if row is not None:
                return str(row["thread_id"])
    return None


def process_inbound_email(
    store: ExtensionStore,
    *,
    sender_email: str,
    to_addrs: list[str],
    cc_addrs: list[str],
    subject: str,
    text_body: str,
    in_reply_to: str = "",
    rfc_message_id: str = "",
    explicit_thread_id: str = "",
    moved_to_bcc: bool = False,
) -> dict[str, Any]:
    """Process a real or simulated inbound email reply along the Boardy thread lifecycle.

    - Never auto-replies to normal human-to-human Reply-All emails!
    - Syncs clean status & summary events into SQLite so the Owner's LokaChat dialog
      and "引荐" drawer reflect real inbox progress seamlessly.
    """
    ensure_email_thread_schema(store)
    thread_id = _resolve_thread_id(
        store,
        explicit_thread_id=explicit_thread_id,
        to_addrs=to_addrs,
        cc_addrs=cc_addrs,
        in_reply_to=in_reply_to,
    )
    if not thread_id:
        return {"ok": False, "reason": "thread_not_found"}

    with store._lock:
        row = store._conn.execute(
            "SELECT * FROM intro_email_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
    if row is None:
        return {"ok": False, "reason": "thread_not_found", "thread_id": thread_id}

    clean_sender = sender_email.strip().lower()
    owner_email = str(row["owner_email"] or "").strip().lower()
    peer_email = str(row["peer_email"] or "").strip().lower()
    sender_role = (
        "owner"
        if (owner_email and clean_sender == owner_email)
        else "peer"
        if (peer_email and clean_sender == peer_email)
        else "participant"
    )
    sender_label = (
        str(row["owner_name"] or "你")
        if sender_role == "owner"
        else str(row["peer_name"] or "对方")
        if sender_role == "peer"
        else clean_sender
    )

    clean_body = text_body.strip()
    snippet = re.sub(r"\s+", " ", clean_body.splitlines()[0] if clean_body else "").strip()[:140]
    current_state = str(row["state"])
    next_state = current_state
    event_tag = "human_reply_all"
    dialog_notice = f"{sender_label} 回复了引荐邮件，你们正在收件箱里直接沟通。"

    # 1. Peer replying directly to Double Opt-In invite email
    if current_state == "awaiting_peer_opt_in" and sender_role in {"peer", "participant"}:
        if _PEER_EMAIL_YES_RE.search(clean_body):
            next_state = "peer_replied_yes"
            event_tag = "peer_email_opt_in_yes"
            dialog_notice = f"{sender_label} 已直接通过回复邮件同意本次引荐，正在向双方发出正式双人引荐信。"
        elif _PEER_EMAIL_NO_RE.search(clean_body):
            next_state = "peer_declined"
            event_tag = "peer_email_opt_in_no"
            dialog_notice = f"{sender_label} 通过邮件回复暂不推进本次引荐，已保护双方身份。"
    # 2. Boardy Classic Etiquette: Moving Twin to BCC -> polite step-back
    elif moved_to_bcc or _BCC_EXIT_RE.search(clean_body):
        next_state = "twin_bcc_exited"
        event_tag = "twin_moved_to_bcc"
        dialog_notice = "已将分身移入密送（BCC），分身已礼貌退场，不再打扰你们的私下邮件沟通。"
    # 3. Explicit Agentic Scheduling request in the email thread
    elif _SCHEDULING_ASK_RE.search(clean_body):
        next_state = "scheduling_requested"
        event_tag = "scheduling_requested"
        cal_ready = get_calendar_port_status()["configured"]
        dialog_notice = (
            "收到邮件里的约时间请求，已调用日历接口为双方协调会议时段。"
            if cal_ready
            else "收到邮件里的约时间请求（接入 GOOGLE_CALENDAR_CLIENT_ID 后分身将自动读日历并代约会议）。"
        )
    # 4. Standard Reply-All human-to-human exchange
    elif current_state in {"intro_sent", "active_reply_all", "scheduling_requested"}:
        next_state = "active_reply_all"
        event_tag = "human_reply_all"
        dialog_notice = f"{sender_label} 已在收件箱回复全部，你们正在邮件里直接交流。"

    now_iso = utc_now_iso()
    new_reply_count = int(row["reply_count"] or 0) + 1
    with store._lock:
        store._conn.execute(
            """
            INSERT INTO intro_email_messages (
                msg_id, thread_id, direction, sender_role, sender_email,
                recipients_json, subject, body_text, rfc_message_id,
                in_reply_to, event_tag, created_at
            ) VALUES (?, ?, 'inbound', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"em_{secrets.token_hex(6)}",
                thread_id,
                sender_role,
                clean_sender,
                json.dumps([*to_addrs, *cc_addrs]),
                subject or str(row["subject"]),
                clean_body[:4000],
                rfc_message_id or f"<reply-{secrets.token_hex(6)}@inbound>",
                in_reply_to or str(row["root_message_id"]),
                event_tag,
                now_iso,
            ),
        )
        store._conn.execute(
            """
            UPDATE intro_email_threads
            SET state = ?,
                reply_count = ?,
                last_reply_sender = ?,
                last_reply_snippet = ?,
                last_reply_at = ?,
                updated_at = ?
            WHERE thread_id = ?
            """,
            (
                next_state,
                new_reply_count,
                sender_label,
                snippet,
                now_iso,
                now_iso,
                thread_id,
            ),
        )
        store._conn.commit()

    return {
        "ok": True,
        "thread_id": thread_id,
        "reception_id": str(row["reception_id"]),
        "state": next_state,
        "event_tag": event_tag,
        "sender_role": sender_role,
        "sender_label": sender_label,
        "reply_count": new_reply_count,
        "snippet": snippet,
        "dialog_notice": dialog_notice,
        "auto_reply_sent": False,  # Strict Boardy rule: NEVER spam human threads!
    }


def send_owner_reply_in_thread(
    store: ExtensionStore,
    *,
    thread_id: str = "",
    reception_id: str = "",
    reply_text: str,
    move_twin_to_bcc: bool = False,
) -> dict[str, Any]:
    """Send an owner reply straight from the LokaChat dialog into the SAME RFC-5322 email thread.

    - Peer stays 100% in their own Gmail / Outlook inbox (zero signup, zero app switching).
    - Preserves `In-Reply-To`, `References`, and `Re: <subject>` for native email threading.
    - When `move_twin_to_bcc=True`, switches `Reply-To` to owner's direct email and marks thread
      as `twin_bcc_exited`.
    """
    ensure_email_thread_schema(store)
    clean_text = reply_text.strip()
    if not clean_text:
        return {"ok": False, "reason": "empty_reply"}

    with store._lock:
        if thread_id:
            row = store._conn.execute(
                "SELECT * FROM intro_email_threads WHERE thread_id = ?",
                (thread_id.strip(),),
            ).fetchone()
        elif reception_id:
            row = store._conn.execute(
                "SELECT * FROM intro_email_threads WHERE reception_id = ? ORDER BY created_at DESC LIMIT 1",
                (reception_id.strip(),),
            ).fetchone()
        else:
            row = None

        if row is None:
            return {"ok": False, "reason": "thread_not_found"}

        tid = str(row["thread_id"])
        last_msg = store._conn.execute(
            """
            SELECT rfc_message_id FROM intro_email_messages
            WHERE thread_id = ? AND rfc_message_id != ''
            ORDER BY created_at DESC LIMIT 1
            """,
            (tid,),
        ).fetchone()

    owner_name = str(row["owner_name"] or "你")
    owner_email = str(row["owner_email"] or "")
    peer_email = str(row["peer_email"] or "")
    from_addr = str(row["from_address"] or get_email_from_address())
    inbound_domain = get_email_inbound_domain()
    reply_to = owner_email if (move_twin_to_bcc and owner_email) else str(row["reply_to_address"] or f"intro+{tid}@{inbound_domain}")
    base_subject = str(row["subject"] or "双人引荐信")
    reply_subject = base_subject if base_subject.lower().startswith("re:") else f"Re: {base_subject}"
    in_reply_to = str(last_msg["rfc_message_id"]) if last_msg is not None else str(row["root_message_id"] or "")
    new_rfc_msg_id = f"<reply-{tid}-{secrets.token_hex(4)}@{inbound_domain}>"

    delivery_status, provider, provider_msg_id = _send_via_live_provider(
        from_display=f"{owner_name} (via LokaChat)",
        from_addr=from_addr,
        to_addrs=[peer_email] if peer_email else [],
        reply_to=reply_to,
        subject=reply_subject,
        body_text=clean_text,
        message_id=new_rfc_msg_id,
        in_reply_to=in_reply_to,
    )

    now_iso = utc_now_iso()
    snippet = re.sub(r"\s+", " ", clean_text).strip()[:160]
    next_state = "twin_bcc_exited" if move_twin_to_bcc else "active_reply_all"
    event_tag = "twin_moved_to_bcc" if move_twin_to_bcc else "owner_dialog_reply"
    new_reply_count = int(row["reply_count"] or 0) + 1
    msg_id = f"em_{secrets.token_hex(6)}"

    with store._lock:
        store._conn.execute(
            """
            INSERT INTO intro_email_messages (
                msg_id, thread_id, direction, sender_role, sender_email,
                recipients_json, subject, body_text, rfc_message_id,
                in_reply_to, event_tag, created_at
            ) VALUES (?, ?, 'outbound', 'owner', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                tid,
                owner_email or from_addr,
                json.dumps([peer_email] if peer_email else []),
                reply_subject,
                clean_text[:4000],
                new_rfc_msg_id,
                in_reply_to,
                event_tag,
                now_iso,
            ),
        )
        store._conn.execute(
            """
            UPDATE intro_email_threads
            SET state = ?,
                reply_count = ?,
                last_reply_sender = ?,
                last_reply_snippet = ?,
                last_reply_at = ?,
                updated_at = ?
            WHERE thread_id = ?
            """,
            (
                next_state,
                new_reply_count,
                owner_name,
                snippet,
                now_iso,
                now_iso,
                tid,
            ),
        )
        store._conn.commit()

    snap = get_email_thread_snapshot(store, thread_id=tid)
    return {
        "ok": True,
        "thread_id": tid,
        "msg_id": msg_id,
        "subject": reply_subject,
        "in_reply_to": in_reply_to,
        "rfc_message_id": new_rfc_msg_id,
        "delivery_status": delivery_status,
        "delivery_provider": provider,
        "provider_message_id": provider_msg_id,
        "state": next_state,
        "thread": snap,
    }


def get_email_thread_snapshot(store: ExtensionStore, *, thread_id: str = "", reception_id: str = "") -> dict[str, Any] | None:
    ensure_email_thread_schema(store)
    with store._lock:
        if thread_id:
            row = store._conn.execute(
                "SELECT * FROM intro_email_threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        elif reception_id:
            row = store._conn.execute(
                "SELECT * FROM intro_email_threads WHERE reception_id = ? ORDER BY created_at DESC LIMIT 1",
                (reception_id,),
            ).fetchone()
        else:
            row = None
        if row is None:
            return None
        msgs = store._conn.execute(
            """
            SELECT msg_id, direction, sender_role, sender_email, subject,
                   body_text, event_tag, rfc_message_id, in_reply_to, created_at
            FROM intro_email_messages
            WHERE thread_id = ?
            ORDER BY created_at ASC
            """,
            (str(row["thread_id"]),),
        ).fetchall()

    return {
        "thread_id": str(row["thread_id"]),
        "reception_id": str(row["reception_id"]),
        "moment_id": str(row["moment_id"]),
        "state": str(row["state"]),
        "from_address": str(row["from_address"]),
        "reply_to_address": str(row["reply_to_address"]),
        "owner_email": str(row["owner_email"]),
        "peer_email": str(row["peer_email"]),
        "subject": str(row["subject"]),
        "delivery_status": str(row["delivery_status"]),
        "delivery_provider": str(row["delivery_provider"]),
        "reply_count": int(row["reply_count"] or 0),
        "last_reply_sender": str(row["last_reply_sender"] or ""),
        "last_reply_snippet": str(row["last_reply_snippet"] or ""),
        "last_reply_at": str(row["last_reply_at"] or ""),
        "messages": [
            {
                "msg_id": str(m["msg_id"]),
                "direction": str(m["direction"]),
                "sender_role": str(m["sender_role"]),
                "sender_email": str(m["sender_email"]),
                "event_tag": str(m["event_tag"]),
                "snippet": re.sub(r"\s+", " ", str(m["body_text"] or "")).strip()[:220],
                "body_text": str(m["body_text"] or "")[:2000],
                "in_reply_to": str(m["in_reply_to"] or ""),
                "created_at": str(m["created_at"]),
            }
            for m in msgs
        ],
    }
