"""Real Email Outreach & Inbound Reply Loop for People Finder.

Sends real outreach emails using:
1. The Twin's connected IMAP email credentials (auto-mapped to SMTP SSL/STARTTLS)
2. Optional global SMTP env (`LOKA_SMTP_HOST`, `LOKA_SMTP_USER`, `LOKA_SMTP_PASSWORD`)
3. Optional Resend HTTPS API (`LOKA_RESEND_API_KEY`, `LOKA_OUTREACH_FROM`)

Also scans recent IMAP messages (or webhook-delivered inbound emails) to match
replies from tracked contacts, append them to the contact thread, and draft a
contextual Twin follow-up for user review.
"""
from __future__ import annotations

import email
import email.header
import email.utils
import imaplib
import json
import os
import re
import smtplib
import ssl
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any

SMTP_BY_PROVIDER: dict[str, tuple[str, int, bool]] = {
    # provider: (host, port, use_ssl)
    "gmail": ("smtp.gmail.com", 465, True),
    "qq": ("smtp.qq.com", 465, True),
    "163": ("smtp.163.com", 465, True),
    "126": ("smtp.126.com", 465, True),
    "icloud": ("smtp.mail.me.com", 587, False),
    "feishu": ("smtp.feishu.cn", 465, True),
    "outlook": ("smtp.office365.com", 587, False),
    "office365": ("smtp.office365.com", 587, False),
}

IMAP_BY_PROVIDER: dict[str, str] = {
    "gmail": "imap.gmail.com",
    "qq": "imap.qq.com",
    "163": "imap.163.com",
    "126": "imap.126.com",
    "icloud": "imap.mail.me.com",
    "feishu": "imap.feishu.cn",
    "outlook": "outlook.office365.com",
    "office365": "outlook.office365.com",
}

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def is_valid_email(addr: str | None) -> bool:
    return bool(addr and EMAIL_RE.match(addr.strip()))


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_smtp_config(imap_config: dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve outbound email transport from connected IMAP config or env vars."""
    if imap_config and imap_config.get("user") and imap_config.get("password"):
        provider = str(imap_config.get("provider") or "").strip().lower()
        custom_host = str(imap_config.get("host") or "").strip()
        if provider in SMTP_BY_PROVIDER:
            host, port, use_ssl = SMTP_BY_PROVIDER[provider]
        elif custom_host:
            host = re.sub(r"^imap\.", "smtp.", custom_host, flags=re.I)
            port, use_ssl = 465, True
        else:
            host, port, use_ssl = "", 465, True
        if host:
            return {
                "transport": "smtp",
                "provider": "connected_smtp",
                "host": host,
                "port": port,
                "use_ssl": use_ssl,
                "user": str(imap_config["user"]).strip(),
                "password": str(imap_config["password"]),
                "from_email": str(imap_config["user"]).strip(),
            }

    env_host = os.environ.get("LOKA_SMTP_HOST", "").strip()
    env_user = os.environ.get("LOKA_SMTP_USER", "").strip()
    env_pass = os.environ.get("LOKA_SMTP_PASSWORD", "").strip()
    if env_host and env_user and env_pass:
        port = int(os.environ.get("LOKA_SMTP_PORT", "465"))
        use_ssl = port == 465
        from_email = os.environ.get("LOKA_OUTREACH_FROM", "").strip() or env_user
        return {
            "transport": "smtp",
            "provider": "env_smtp",
            "host": env_host,
            "port": port,
            "use_ssl": use_ssl,
            "user": env_user,
            "password": env_pass,
            "from_email": from_email,
        }

    resend_key = os.environ.get("LOKA_RESEND_API_KEY", "").strip()
    resend_from = os.environ.get("LOKA_OUTREACH_FROM", "").strip()
    if resend_key and resend_from:
        return {
            "transport": "resend",
            "provider": "resend",
            "api_key": resend_key,
            "from_email": resend_from,
            "host": "api.resend.com",
        }

    return None


def email_channel_status(imap_config: dict[str, Any] | None) -> dict[str, Any]:
    if imap_config and imap_config.get("method") == "google_oauth" and imap_config.get("access_token"):
        return {
            "configured": True,
            "provider": "google_oauth",
            "from_email": str(imap_config.get("user") or "Gmail"),
            "host": "gmail.googleapis.com",
        }
    cfg = resolve_smtp_config(imap_config)
    if not cfg:
        return {
            "configured": False,
            "provider": "none",
            "from_email": None,
            "host": None,
        }
    return {
        "configured": True,
        "provider": cfg["provider"],
        "from_email": cfg["from_email"],
        "host": cfg.get("host"),
    }


def _make_message_id(from_email: str) -> str:
    domain = from_email.split("@", 1)[1] if "@" in from_email else "loka.local"
    return f"<loka-{uuid.uuid4().hex}@{domain}>"


def send_outreach_email(
    to_email: str,
    subject: str,
    body: str,
    *,
    imap_config: dict[str, Any] | None = None,
    in_reply_to: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Send a real outreach email via connected SMTP, env SMTP, or Resend."""
    target = (to_email or "").strip()
    if not is_valid_email(target):
        return {
            "delivered": False,
            "channel": "none",
            "from_email": None,
            "to_email": target,
            "subject": subject,
            "message_id": None,
            "error": "invalid_recipient_email",
        }

    # Priority 0: Google OAuth 2.0 Gmail REST API (zero passwords/IMAP!)
    if imap_config and imap_config.get("method") == "google_oauth" and imap_config.get("access_token"):
        from . import gmail_oauth
        return gmail_oauth.send_gmail_oauth(
            imap_config,
            to_email=target,
            subject=(subject or "").strip() or "Quick note from Loka",
            body=body,
            in_reply_to=in_reply_to,
        )

    cfg = resolve_smtp_config(imap_config)
    if cfg is None:
        return {
            "delivered": False,
            "channel": "none",
            "from_email": None,
            "to_email": target,
            "subject": subject,
            "message_id": None,
            "error": "email_not_configured",
        }

    from_email = cfg["from_email"]
    msg_id = _make_message_id(from_email)
    clean_subject = (subject or "").strip() or "Quick note from Loka"

    if cfg["transport"] == "resend":
        payload: dict[str, Any] = {
            "from": from_email,
            "to": [target],
            "subject": clean_subject,
            "text": body,
            "headers": {"Message-ID": msg_id},
        }
        if in_reply_to:
            payload["headers"]["In-Reply-To"] = in_reply_to
            payload["headers"]["References"] = in_reply_to
        req = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {cfg['api_key']}",
                "Content-Type": "application/json",
                "User-Agent": "LokaTwin-Outreach/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
            return {
                "delivered": True,
                "channel": "resend",
                "from_email": from_email,
                "to_email": target,
                "subject": clean_subject,
                "message_id": data.get("id") or msg_id,
                "error": None,
            }
        except Exception as exc:
            return {
                "delivered": False,
                "channel": "resend",
                "from_email": from_email,
                "to_email": target,
                "subject": clean_subject,
                "message_id": None,
                "error": str(exc)[:240],
            }

    # SMTP transport
    msg = EmailMessage()
    msg["From"] = from_email
    msg["To"] = target
    msg["Subject"] = clean_subject
    msg["Message-ID"] = msg_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body)

    try:
        ctx = ssl.create_default_context()
        if cfg["use_ssl"]:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=timeout, context=ctx) as server:
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=timeout) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
        return {
            "delivered": True,
            "channel": "smtp",
            "from_email": from_email,
            "to_email": target,
            "subject": clean_subject,
            "message_id": msg_id,
            "error": None,
        }
    except Exception as exc:
        return {
            "delivered": False,
            "channel": "smtp",
            "from_email": from_email,
            "to_email": target,
            "subject": clean_subject,
            "message_id": None,
            "error": str(exc)[:240],
        }


def _decode_header(raw: str | None) -> str:
    if not raw:
        return ""
    parts = email.header.decode_header(raw)
    out: list[str] = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            out.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            out.append(str(chunk))
    return "".join(out).strip()


def _extract_plain_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp.lower():
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            return payload.decode(charset, errors="replace").strip()
    return ""


def fetch_contact_replies_via_imap(
    imap_config: dict[str, Any],
    contact_emails: set[str],
    *,
    limit: int = 25,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Scan recent IMAP INBOX emails for replies from any tracked contact email."""
    normalized = {e.strip().lower() for e in contact_emails if is_valid_email(e)}
    if not normalized or not imap_config.get("user") or not imap_config.get("password"):
        return []
    provider = str(imap_config.get("provider") or "").strip().lower()
    host = IMAP_BY_PROVIDER.get(provider) or str(imap_config.get("host") or "").strip()
    if not host:
        return []

    replies: list[dict[str, Any]] = []
    try:
        box = imaplib.IMAP4_SSL(host, 993, timeout=timeout)
        try:
            box.login(str(imap_config["user"]).strip(), str(imap_config["password"]))
            status, _ = box.select("INBOX", readonly=True)
            if status != "OK":
                return []
            status, data = box.search(None, "ALL")
            if status != "OK" or not data or not data[0]:
                return []
            uids = data[0].split()[-limit:]
            for uid in reversed(uids):
                st, fetched = box.fetch(uid, "(RFC822)")
                if st != "OK" or not fetched or not isinstance(fetched[0], tuple):
                    continue
                raw_bytes = fetched[0][1]
                parsed = email.message_from_bytes(raw_bytes)
                _, from_addr = email.utils.parseaddr(parsed.get("From", ""))
                from_low = (from_addr or "").strip().lower()
                if from_low not in normalized:
                    continue
                body_text = _extract_plain_body(parsed)
                # Trim quoted reply history for clean chat thread display
                clean_lines = []
                for line in body_text.splitlines():
                    if line.strip().startswith(">") or re.match(r"^On .+ wrote:$", line.strip()):
                        break
                    clean_lines.append(line)
                snippet = "\n".join(clean_lines).strip() or body_text[:800]
                replies.append({
                    "from_email": from_low,
                    "subject": _decode_header(parsed.get("Subject")),
                    "body": snippet[:1500],
                    "message_id": (parsed.get("Message-ID") or "").strip(),
                    "in_reply_to": (parsed.get("In-Reply-To") or "").strip(),
                })
        finally:
            try:
                box.logout()
            except Exception:
                pass
    except Exception:
        return []
    return replies


def ingest_inbound_reply(
    people_store: Any,
    twin_id: str,
    *,
    from_email: str,
    subject: str,
    body: str,
    message_id: str = "",
    in_reply_to: str = "",
) -> dict[str, Any] | None:
    """Match an inbound email to a contact, append it, and draft a Twin follow-up."""
    sender_low = (from_email or "").strip().lower()
    if not sender_low:
        return None
    contacts = people_store.list_contacts(twin_id)
    matched: dict[str, Any] | None = None
    for c in contacts:
        person_email = str((c.get("person") or {}).get("email") or "").strip().lower()
        if person_email and person_email == sender_low:
            matched = c
            break
        if in_reply_to:
            for m in c.get("messages") or []:
                if m.get("email_message_id") and m.get("email_message_id") == in_reply_to:
                    matched = c
                    break
        if matched:
            break

    if matched is None:
        return None

    messages = list(matched.get("messages") or [])
    if message_id and any(m.get("email_message_id") == message_id for m in messages):
        return None  # Already ingested

    inbound_msg = {
        "id": f"m_{uuid.uuid4().hex[:10]}",
        "sender": "contact",
        "text": body.strip() or f"(Email reply: {subject})",
        "at": _utc_iso(),
        "status": "received",
        "delivery_channel": "email",
        "delivery_status": "received_email",
        "email_message_id": message_id or None,
        "subject": subject or None,
    }
    messages.append(inbound_msg)

    # Auto-draft a follow-up from the Twin if user hasn't taken over
    if not matched.get("take_over"):
        person_name = (matched.get("person") or {}).get("name") or "there"
        draft_reply = {
            "id": f"m_{uuid.uuid4().hex[:10]}",
            "sender": "twin",
            "text": (
                f"Thanks for getting back to us, {person_name}! "
                f"Happy to share a brief overview or hop on a quick 15-min call this week — "
                f"let me know what time works best for you."
            ),
            "at": _utc_iso(),
            "status": "draft",
            "subject": f"Re: {subject}" if subject and not subject.lower().startswith("re:") else subject,
        }
        messages.append(draft_reply)

    return people_store.update_contact(
        twin_id,
        matched["id"],
        messages=messages,
        status="needs_reply",
        unread=True,
    )
