"""Self-hosted Native Chrome CDP Live Interactive Browser Viewer (100% free, zero third-party APIs).

Bypasses Steel's buggy open-source /v1/sessions/cast player completely by speaking
standard Chrome DevTools Protocol (CDP) directly over WebSocket to `ws://steel:3000/`:
- Opens/attaches to a real Chromium page target
- Streams live JPEG frames via `Page.startScreencast` + `Page.screencastFrameAck`
- Forwards mouse clicks, drags, wheel scroll, keyboard, and Chinese/English text input via `Input.*`
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import ssl
import struct
from typing import Any
import urllib.parse

log = logging.getLogger("loka_twin.cdp_viewer")

VIEWPORT_W = 1280
VIEWPORT_H = 800


class AsyncCDPClient:
    """Minimal RFC-6455 async WebSocket client for Chrome DevTools Protocol (stdlib only)."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._read_task: asyncio.Task[Any] | None = None
        self._closed = False

    async def connect(self, timeout: float = 10.0) -> None:
        parsed = urllib.parse.urlsplit(self.ws_url)
        host = parsed.hostname or "steel"
        use_tls = parsed.scheme in ("https", "wss")
        port = parsed.port or (443 if use_tls else 3000)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        host_header = (
            f"localhost:{port}"
            if host in ("steel", "127.0.0.1", "localhost")
            else (f"{host}:{port}" if parsed.port else host)
        )
        ssl_ctx = ssl.create_default_context() if use_tls else None
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None),
            timeout=timeout,
        )
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._writer.write(req.encode("ascii"))
        await self._writer.drain()

        header_bytes = await asyncio.wait_for(self._reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        first_line = header_bytes.split(b"\r\n", 1)[0].decode("ascii", errors="ignore")
        if "101" not in first_line:
            raise RuntimeError(f"CDP WebSocket upgrade failed: {first_line}")

        self._read_task = asyncio.create_task(self._read_loop())

    async def _send_frame(self, opcode: int, data: bytes) -> None:
        if self._writer is None or self._closed:
            return
        mask = os.urandom(4)
        frame = bytearray([0x80 | (opcode & 0x0F)])
        n = len(data)
        if n < 126:
            frame.append(0x80 | n)
        elif n < 65536:
            frame.append(0x80 | 126)
            frame.extend(struct.pack("!H", n))
        else:
            frame.append(0x80 | 127)
            frame.extend(struct.pack("!Q", n))
        frame.extend(mask)
        frame.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
        self._writer.write(bytes(frame))
        await self._writer.drain()

    async def _recv_frame(self) -> tuple[int, bytes]:
        assert self._reader is not None
        hdr = await self._reader.readexactly(2)
        opcode = hdr[0] & 0x0F
        masked = bool(hdr[1] & 0x80)
        length = hdr[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", await self._reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
        mask_key = await self._reader.readexactly(4) if masked else b""
        payload = await self._reader.readexactly(length) if length > 0 else b""
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return opcode, payload

    async def _read_loop(self) -> None:
        try:
            chunks: list[bytes] = []
            while not self._closed:
                opcode, payload = await self._recv_frame()
                if opcode == 0x8:  # close
                    break
                if opcode == 0x9:  # ping
                    await self._send_frame(0xA, payload)
                    continue
                if opcode == 0xA:  # pong
                    continue
                if opcode in (0x1, 0x0):
                    chunks.append(payload)
                    text = b"".join(chunks).decode("utf-8", errors="ignore")
                    try:
                        msg = json.loads(text)
                        chunks.clear()
                    except json.JSONDecodeError:
                        continue
                    if "id" in msg:
                        fut = self._pending.pop(int(msg["id"]), None)
                        if fut and not fut.done():
                            fut.set_result(msg)
                    elif "method" in msg:
                        if self._event_queue.full():
                            try:
                                self._event_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        await self._event_queue.put(msg)
        except Exception:
            pass
        finally:
            self._closed = True
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("CDP connection closed"))
            self._pending.clear()
            try:
                self._event_queue.put_nowait({"method": "__closed__"})
            except Exception:
                pass

    async def notify(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> None:
        """Fire-and-forget CDP command (zero RPC wait — ideal for 60fps mouse/wheel/key input)."""
        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"id": req_id, "method": method}
        if params:
            body["params"] = params
        if session_id:
            body["sessionId"] = session_id
        await self._send_frame(0x1, json.dumps(body, ensure_ascii=False).encode("utf-8"))

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"id": req_id, "method": method}
        if params:
            body["params"] = params
        if session_id:
            body["sessionId"] = session_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        await self._send_frame(0x1, json.dumps(body, ensure_ascii=False).encode("utf-8"))
        resp = await asyncio.wait_for(fut, timeout=timeout)
        return resp.get("result") or {}

    async def next_event(self, timeout: float = 30.0) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def close(self) -> None:
        self._closed = True
        if self._read_task:
            self._read_task.cancel()
        if self._writer:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass


async def _own_pages(cdp: AsyncCDPClient, context_id: str) -> list[dict[str, Any]]:
    """The tabs in one browser context.

    One Chromium serves every twin, and a context is what keeps their cookies and tabs apart, so
    nothing here may pick a tab without naming whose. An empty id would match every twin's tabs.
    """
    if not context_id:
        raise RuntimeError("no browser context")
    found = await cdp.call("Target.getTargets")
    return [
        t for t in (found.get("targetInfos") or [])
        if t.get("type") == "page" and t.get("browserContextId") == context_id
        and not str(t.get("url") or "").startswith("devtools://")
    ]


def _session_or_raise(attached: dict[str, Any]) -> str:
    """``call`` drops CDP errors; without a session id later commands would go to the browser."""
    sid = str(attached.get("sessionId") or "")
    if not sid:
        raise RuntimeError("browser tab unavailable")
    return sid


async def context_alive(cdp_ws_url: str, context_id: str) -> bool:
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=5.0)
        found = await cdp.call("Target.getBrowserContexts", timeout=5.0)
        return context_id in (found.get("browserContextIds") or [])
    finally:
        await cdp.close()


async def create_context(cdp_ws_url: str) -> str:
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        made = await cdp.call("Target.createBrowserContext", {"disposeOnDetach": False})
        context_id = str(made.get("browserContextId") or "")
        if not context_id:
            raise RuntimeError("cloud browser refused an isolated context")
        return context_id
    finally:
        await cdp.close()


async def open_in_context(cdp_ws_url: str, context_id: str, url: str) -> None:
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        await cdp.call("Target.createTarget", {"url": url, "browserContextId": context_id})
    finally:
        await cdp.close()


async def stream_cdp_to_websocket(
    websocket: Any,
    *,
    cdp_ws_url: str,
    context_id: str,
    initial_url: str = "",
) -> None:
    """Bridge a FastAPI WebSocket to Chrome CDP screencast + interactive mouse/keyboard input."""
    await websocket.accept()
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        page_targets = await _own_pages(cdp, context_id)
        target_id = ""
        for t in reversed(page_targets):
            if str(t.get("url") or "") not in ("", "about:blank"):
                target_id = str(t["targetId"])
                break
        if not target_id and page_targets:
            target_id = str(page_targets[0]["targetId"])
        if not target_id:
            created = await cdp.call(
                "Target.createTarget",
                {"url": initial_url or "https://www.google.com", "browserContextId": context_id},
            )
            target_id = str(created.get("targetId") or "")

        await cdp.call("Target.activateTarget", {"targetId": target_id})
        attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        sid = _session_or_raise(attached)
        # Several twins have tabs open at once; each must behave as if it were in front.
        await cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, session_id=sid)

        await cdp.call("Page.enable", session_id=sid)
        await cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": VIEWPORT_W,
                "height": VIEWPORT_H,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
            session_id=sid,
        )
        cur_info = next((t for t in page_targets if t.get("targetId") == target_id), None)
        cur_url = str((cur_info or {}).get("url") or "")
        if initial_url and initial_url.startswith(("http://", "https://")) and initial_url.rstrip("/") != cur_url.rstrip("/"):
            await cdp.call("Page.navigate", {"url": initial_url}, session_id=sid)
            cur_url = initial_url

        await cdp.call(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 65,
                "maxWidth": VIEWPORT_W,
                "maxHeight": VIEWPORT_H,
                "everyNthFrame": 1,
            },
            session_id=sid,
        )
        await websocket.send_json({"type": "ready", "width": VIEWPORT_W, "height": VIEWPORT_H})
        if cur_url:
            await websocket.send_json({"type": "url", "url": cur_url})

        snapshot_in_flight = [False]
        last_frame_at = [asyncio.get_running_loop().time()]

        async def _push_snapshot() -> None:
            if snapshot_in_flight[0]:
                return
            snapshot_in_flight[0] = True
            try:
                shot = await cdp.call(
                    "Page.captureScreenshot",
                    {"format": "jpeg", "quality": 58},
                    session_id=sid,
                    timeout=4.0,
                )
                if shot.get("data"):
                    last_frame_at[0] = asyncio.get_running_loop().time()
                    await websocket.send_json({"type": "frame", "data": shot["data"]})
            except Exception:
                pass
            finally:
                snapshot_in_flight[0] = False

        await _push_snapshot()

        async def _cdp_to_client() -> None:
            while True:
                ev = await cdp.next_event(timeout=2.5)
                if ev is None:
                    # Keep canvas crisp when Chrome screencast is completely idle (e.g. static QR login)
                    if asyncio.get_running_loop().time() - last_frame_at[0] >= 2.5:
                        await _push_snapshot()
                        last_frame_at[0] = asyncio.get_running_loop().time()
                    continue
                method = ev.get("method")
                if method == "__closed__":
                    break
                params = ev.get("params") or {}
                if method == "Page.screencastFrame":
                    frame_sid = params.get("sessionId")
                    data_b64 = params.get("data")
                    if frame_sid is not None:
                        await cdp.notify("Page.screencastFrameAck", {"sessionId": frame_sid}, session_id=sid)
                    if data_b64:
                        last_frame_at[0] = asyncio.get_running_loop().time()
                        await websocket.send_json({"type": "frame", "data": data_b64})
                elif method == "Page.frameNavigated":
                    frame = params.get("frame") or {}
                    if not frame.get("parentId") and frame.get("url"):
                        await websocket.send_json({"type": "url", "url": frame["url"]})

        async def _client_to_cdp() -> None:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "resize":
                    rw = max(1024, min(1920, int(msg.get("width") or VIEWPORT_W)))
                    rh = max(680, min(1440, int(msg.get("height") or VIEWPORT_H)))
                    await cdp.notify(
                        "Emulation.setDeviceMetricsOverride",
                        {"width": rw, "height": rh, "deviceScaleFactor": 1, "mobile": False},
                        session_id=sid,
                    )
                    await cdp.notify(
                        "Page.startScreencast",
                        {"format": "jpeg", "quality": 65, "maxWidth": rw, "maxHeight": rh, "everyNthFrame": 1},
                        session_id=sid,
                    )
                    continue
                if kind == "mouse":
                    await cdp.notify(
                        "Input.dispatchMouseEvent",
                        {
                            "type": msg.get("event", "mousePressed"),
                            "x": float(msg.get("x", 0)),
                            "y": float(msg.get("y", 0)),
                            "button": msg.get("button", "left"),
                            "clickCount": int(msg.get("clickCount", 1)),
                        },
                        session_id=sid,
                    )
                elif kind == "wheel":
                    await cdp.notify(
                        "Input.dispatchMouseEvent",
                        {
                            "type": "mouseWheel",
                            "x": float(msg.get("x", 640)),
                            "y": float(msg.get("y", 400)),
                            "deltaX": float(msg.get("deltaX", 0)),
                            "deltaY": float(msg.get("deltaY", 0)),
                        },
                        session_id=sid,
                    )
                elif kind == "key":
                    params_k: dict[str, Any] = {
                        "type": msg.get("event", "keyDown"),
                        "key": str(msg.get("key") or ""),
                    }
                    if msg.get("code"):
                        params_k["code"] = str(msg["code"])
                    if msg.get("text"):
                        params_k["text"] = str(msg["text"])
                    if msg.get("windowsVirtualKeyCode"):
                        params_k["windowsVirtualKeyCode"] = int(msg["windowsVirtualKeyCode"])
                    await cdp.notify("Input.dispatchKeyEvent", params_k, session_id=sid)
                elif kind == "text":
                    txt = str(msg.get("text") or "")
                    if txt:
                        await cdp.notify("Input.insertText", {"text": txt}, session_id=sid)
                elif kind == "navigate":
                    u = str(msg.get("url") or "").strip()
                    if u:
                        await cdp.notify("Page.navigate", {"url": u}, session_id=sid)
                elif kind == "reload":
                    await cdp.notify("Page.reload", {}, session_id=sid)

        t1 = asyncio.create_task(_cdp_to_client())
        t2 = asyncio.create_task(_client_to_cdp())
        done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
    except Exception as exc:
        log.debug("CDP viewer stream ended: %s", exc)
        try:
            await websocket.send_json({"type": "error", "message": str(exc)[:200]})
        except Exception:
            pass
    finally:
        await cdp.close()
        try:
            await websocket.close()
        except Exception:
            pass


async def cdp_read_full_page(
    cdp_ws_url: str,
    url: str,
    *,
    context_id: str,
    max_scrolls: int = 12,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Use real Chrome CDP to open/attach to `url`, auto-scroll through virtualized containers
    (Feishu/Lark, Notion, X, LinkedIn), and stitch together the full deduplicated text."""
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        page_targets = await _own_pages(cdp, context_id)
        target_id = ""
        for t in reversed(page_targets):
            if url and str(t.get("url") or "").startswith(url.split("?")[0]):
                target_id = str(t["targetId"])
                break
        if not target_id and page_targets:
            target_id = str(page_targets[-1]["targetId"])
        if not target_id:
            created = await cdp.call("Target.createTarget", {"url": url, "browserContextId": context_id})
            target_id = str(created.get("targetId") or "")

        await cdp.call("Target.activateTarget", {"targetId": target_id})
        attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        sid = _session_or_raise(attached)
        # Several twins have tabs open at once; each must behave as if it were in front.
        await cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, session_id=sid)
        await cdp.call("Page.enable", session_id=sid)
        await cdp.call("Runtime.enable", session_id=sid)

        cur_info = next((t for t in page_targets if t.get("targetId") == target_id), None)
        if not cur_info or not str(cur_info.get("url") or "").startswith(url.split("?")[0]):
            await cdp.call("Page.navigate", {"url": url}, session_id=sid)
            await asyncio.sleep(2.5)
        else:
            await asyncio.sleep(0.8)

        async def _eval_str(expr: str) -> str:
            r = await cdp.call(
                "Runtime.evaluate",
                {"expression": expr, "returnByValue": True},
                session_id=sid,
                timeout=8.0,
            )
            return str(((r.get("result") or {}).get("value")) or "")

        title = (await _eval_str("document.title || ''")).strip()
        seen_lines: set[str] = set()
        collected: list[str] = []
        total_len = 0

        # Scroll back to top first so we capture from the beginning
        await _eval_str(
            "(() => { window.scrollTo(0, 0); document.querySelectorAll('*').forEach(el => { if (el.scrollHeight > el.clientHeight + 80 && el.clientHeight > 200) el.scrollTop = 0; }); })()"
        )
        await asyncio.sleep(0.4)

        stale_rounds = 0
        for step in range(max_scrolls):
            chunk = await _eval_str("(document.body && document.body.innerText) ? document.body.innerText : ''")
            added_this_round = 0
            for raw_line in chunk.splitlines():
                line = raw_line.strip()
                if not line or line in seen_lines:
                    continue
                seen_lines.add(line)
                collected.append(line)
                total_len += len(line) + 1
                added_this_round += 1
                if total_len >= max_chars:
                    break
            if total_len >= max_chars:
                break
            if step > 0 and added_this_round == 0:
                stale_rounds += 1
                if stale_rounds >= 2:
                    break
            else:
                stale_rounds = 0

            # Scroll BOTH window and any virtualized inner scroll container (Feishu / Notion)
            await _eval_str(
                "(() => { window.scrollBy(0, 650); document.querySelectorAll('*').forEach(el => { if (el.scrollHeight > el.clientHeight + 80 && el.clientHeight > 200) el.scrollTop += 650; }); })()"
            )
            # Not awaited: Chromium may never acknowledge a wheel event on a tab behind another.
            await cdp.notify(
                "Input.dispatchMouseEvent",
                {"type": "mouseWheel", "x": 400, "y": 400, "deltaX": 0, "deltaY": 650},
                session_id=sid,
            )
            await asyncio.sleep(0.55)

        full_text = "\n".join(collected)[:max_chars]
        return {"ok": True, "title": title, "text": full_text, "chars": len(full_text)}
    except Exception as exc:
        return {"ok": False, "title": "", "text": "", "chars": 0, "error": str(exc)[:200]}
    finally:
        await cdp.close()


async def _attach_url(cdp: AsyncCDPClient, url: str, context_id: str) -> tuple[str, str]:
    """Attach to an existing tab or create one and navigate to `url`; returns (target_id, session_id)."""
    page_targets = await _own_pages(cdp, context_id)
    target_id = ""
    base_url = url.split("?")[0].rstrip("/")
    for t in reversed(page_targets):
        if base_url and str(t.get("url") or "").rstrip("/").startswith(base_url):
            target_id = str(t["targetId"])
            break
    if not target_id and page_targets:
        target_id = str(page_targets[-1]["targetId"])
    if not target_id:
        created = await cdp.call("Target.createTarget", {"url": url, "browserContextId": context_id})
        target_id = str(created.get("targetId") or "")

    await cdp.call("Target.activateTarget", {"targetId": target_id})
    attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
    sid = _session_or_raise(attached)
    # Several twins have tabs open at once; each must behave as if it were in front.
    await cdp.call("Emulation.setFocusEmulationEnabled", {"enabled": True}, session_id=sid)
    await cdp.call("Page.enable", session_id=sid)
    await cdp.call("Runtime.enable", session_id=sid)
    cur_info = next((t for t in page_targets if t.get("targetId") == target_id), None)
    if not cur_info or not str(cur_info.get("url") or "").rstrip("/").startswith(base_url):
        await cdp.call("Page.navigate", {"url": url}, session_id=sid)
        await asyncio.sleep(2.4)
    else:
        await asyncio.sleep(0.8)
    return target_id, sid


async def cdp_inspect_social_profile(cdp_ws_url: str, url: str, *, context_id: str) -> dict[str, Any]:
    """Inspect a LinkedIn or X profile in the live Cloud Browser to check login state
    and whether direct DM (`message`) or connection invite (`connect`) is available."""
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        _, sid = await _attach_url(cdp, url, context_id)
        js = """(() => {
          const href = location.href.toLowerCase();
          const txt = (document.body?.innerText || '').slice(0, 2000).toLowerCase();
          const platform = href.includes('linkedin.com') ? 'linkedin' : (href.includes('x.com') || href.includes('twitter.com') ? 'x' : 'other');
          const loginWall = /\\/(login|signin|authwall|checkpoint|i\\/flow\\/login)/.test(href)
            || (platform === 'linkedin' && (txt.includes('join linkedin') || txt.includes('sign in to view')))
            || (platform === 'x' && txt.includes('sign in to x'));
          const btns = Array.from(document.querySelectorAll('button, a[role="button"]'))
            .map(b => (b.innerText || b.getAttribute('aria-label') || '').trim())
            .filter(Boolean);
          const hasMsg = btns.some(t => /^(message|发消息|发私信|私信)$/i.test(t) || /send dm|message /i.test(t))
            || !!document.querySelector('[data-testid="sendDMFromProfile"]');
          const hasConnect = btns.some(t => /^(connect|建立联系|加为好友|邀请)$/i.test(t) || /invite .* to connect/i.test(t));
          const hasPending = btns.some(t => /^(pending|已发送|等待回应)$/i.test(t));
          const hasFollow = btns.some(t => /^(follow|关注)$/i.test(t));
          return JSON.stringify({
            platform,
            current_url: location.href,
            title: document.title || '',
            logged_in: !loginWall,
            can_message: !loginWall && hasMsg,
            can_connect: !loginWall && hasConnect,
            pending: !loginWall && hasPending,
            can_follow: !loginWall && hasFollow,
          });
        })()"""
        r = await cdp.call("Runtime.evaluate", {"expression": js, "returnByValue": True}, session_id=sid, timeout=8.0)
        raw = str(((r.get("result") or {}).get("value")) or "{}")
        info = json.loads(raw)
        if not info.get("logged_in"):
            info["recommended_mode"] = "login_required"
        elif info.get("can_message"):
            info["recommended_mode"] = "dm"
        elif info.get("can_connect"):
            info["recommended_mode"] = "connect_note"
        elif info.get("pending"):
            info["recommended_mode"] = "already_pending"
        else:
            info["recommended_mode"] = "manual"
        info["ok"] = True
        return info
    except Exception as exc:
        return {"ok": False, "logged_in": False, "recommended_mode": "manual", "error": str(exc)[:200]}
    finally:
        await cdp.close()


async def cdp_execute_social_outreach(
    cdp_ws_url: str,
    url: str,
    message: str,
    *,
    context_id: str,
    mode: str = "auto",
) -> dict[str, Any]:
    """Send a DM or Connection Request (with note) on LinkedIn / X using the user's logged-in Cloud Browser."""
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        _, sid = await _attach_url(cdp, url, context_id)

        async def _eval_json(expr: str) -> dict[str, Any]:
            r = await cdp.call("Runtime.evaluate", {"expression": expr, "returnByValue": True}, session_id=sid, timeout=8.0)
            try:
                return json.loads(str(((r.get("result") or {}).get("value")) or "{}"))
            except Exception:
                return {}

        # 1. Check login / CAPTCHA wall first
        check = await _eval_json("""(() => {
          const href = location.href.toLowerCase();
          const txt = (document.body?.innerText || '').slice(0, 2000).toLowerCase();
          const platform = href.includes('linkedin.com') ? 'linkedin' : (href.includes('x.com') || href.includes('twitter.com') ? 'x' : 'other');
          const loginWall = /\\/(login|signin|authwall|checkpoint|i\\/flow\\/login)/.test(href)
            || (platform === 'linkedin' && (txt.includes('join linkedin') || txt.includes('sign in to view')))
            || (platform === 'x' && txt.includes('sign in to x'));
          const captcha = txt.includes('captcha') || txt.includes('verify you are human') || txt.includes('security verification');
          return JSON.stringify({ platform, loginWall, captcha });
        })()""")
        if check.get("loginWall") or check.get("captcha"):
            return {
                "sent": False,
                "status": "login_required",
                "platform": check.get("platform", "social"),
                "reason": "请在右侧云端浏览器里完成登录或安全验证，完成后告诉我「登录好了」，我立刻继续发送。",
            }

        platform = check.get("platform", "other")

        # 2. LinkedIn DM or Connect + Note
        if platform == "linkedin":
            if mode in ("auto", "dm"):
                clicked_msg = await _eval_json("""(() => {
                  const btn = Array.from(document.querySelectorAll('button, a[role="button"]')).find(b => {
                    const t = (b.innerText || b.getAttribute('aria-label') || '').trim();
                    return /^(message|发消息|发私信)$/i.test(t) || /^message\\s/i.test(t);
                  });
                  if (!btn) return JSON.stringify({ ok: false });
                  btn.click();
                  return JSON.stringify({ ok: true });
                })()""")
                if clicked_msg.get("ok"):
                    await asyncio.sleep(1.2)
                    focused = await _eval_json("""(() => {
                      const box = document.querySelector('.msg-form__contenteditable[contenteditable="true"], div[role="textbox"][contenteditable="true"]');
                      if (!box) return JSON.stringify({ ok: false });
                      box.focus();
                      return JSON.stringify({ ok: true });
                    })()""")
                    if focused.get("ok"):
                        await cdp.call("Input.insertText", {"text": message}, session_id=sid)
                        await asyncio.sleep(0.4)
                        sent_res = await _eval_json("""(() => {
                          const sb = document.querySelector('.msg-form__send-button, button[type="submit"].msg-form__send-button');
                          if (sb && !sb.disabled) { sb.click(); return JSON.stringify({ ok: true }); }
                          return JSON.stringify({ ok: false });
                        })()""")
                        if sent_res.get("ok"):
                            return {"sent": True, "action_taken": "linkedin_dm", "platform": "linkedin"}

            if mode in ("auto", "connect_note"):
                clicked_conn = await _eval_json("""(() => {
                  const btn = Array.from(document.querySelectorAll('button')).find(b => {
                    const t = (b.innerText || b.getAttribute('aria-label') || '').trim();
                    return /^(connect|建立联系|加为好友)$/i.test(t) || /invite .* to connect/i.test(t);
                  });
                  if (!btn) return JSON.stringify({ ok: false });
                  btn.click();
                  return JSON.stringify({ ok: true });
                })()""")
                if clicked_conn.get("ok"):
                    await asyncio.sleep(1.0)
                    # Click "Add a note" if present
                    await _eval_json("""(() => {
                      const nb = Array.from(document.querySelectorAll('button')).find(b =>
                        /add a note|添加备注/i.test((b.innerText || b.getAttribute('aria-label') || '').trim())
                      );
                      if (nb) nb.click();
                      return JSON.stringify({ ok: !!nb });
                    })()""")
                    await asyncio.sleep(0.6)
                    focused = await _eval_json("""(() => {
                      const ta = document.querySelector('textarea[name="message"], textarea#custom-message');
                      if (!ta) return JSON.stringify({ ok: false });
                      ta.focus();
                      return JSON.stringify({ ok: true });
                    })()""")
                    if focused.get("ok"):
                        await cdp.call("Input.insertText", {"text": message[:295]}, session_id=sid)
                        await asyncio.sleep(0.4)
                    sent_res = await _eval_json("""(() => {
                      const sb = Array.from(document.querySelectorAll('button')).find(b =>
                        /^(send|send invitation|send without a note|发送|发送邀请)$/i.test((b.innerText || '').trim())
                        && !b.disabled
                      );
                      if (sb) { sb.click(); return JSON.stringify({ ok: true }); }
                      return JSON.stringify({ ok: false });
                    })()""")
                    if sent_res.get("ok"):
                        return {"sent": True, "action_taken": "linkedin_connect_note", "platform": "linkedin"}

        # 3. X (Twitter) DM
        if platform == "x":
            clicked_dm = await _eval_json("""(() => {
              const btn = document.querySelector('[data-testid="sendDMFromProfile"]');
              if (!btn) return JSON.stringify({ ok: false });
              btn.click();
              return JSON.stringify({ ok: true });
            })()""")
            if clicked_dm.get("ok"):
                await asyncio.sleep(1.4)
                focused = await _eval_json("""(() => {
                  const box = document.querySelector('[data-testid="dmComposerTextInput"]');
                  if (!box) return JSON.stringify({ ok: false });
                  box.focus();
                  return JSON.stringify({ ok: true });
                })()""")
                if focused.get("ok"):
                    await cdp.call("Input.insertText", {"text": message}, session_id=sid)
                    await asyncio.sleep(0.4)
                    sent_res = await _eval_json("""(() => {
                      const sb = document.querySelector('[data-testid="dmComposerSendButton"]');
                      if (sb && !sb.disabled) { sb.click(); return JSON.stringify({ ok: true }); }
                      return JSON.stringify({ ok: false });
                    })()""")
                    if sent_res.get("ok"):
                        return {"sent": True, "action_taken": "x_dm", "platform": "x"}

        return {
            "sent": False,
            "status": "needs_user_click",
            "platform": platform,
            "reason": "已在右侧浏览器打开对方主页，但未找到直接可点的私信/加好友按钮（对方可能限制了陌生人私信），你可以在右侧页面确认一下。",
        }
    except Exception as exc:
        return {"sent": False, "status": "error", "reason": str(exc)[:200]}
    finally:
        await cdp.close()


def render_viewer_html(view_token: str) -> str:
    """Full-bleed, zero-chrome interactive HTML5 Canvas viewer (no duplicate URL bar, auto-resizes to pane)."""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Loka Cloud Browser</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; overflow: hidden;
    background: #070b14; color: #e2e8f0;
    font: 12px/1.4 -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
  }}
  .stage {{
    position: fixed; inset: 0;
    background: #070b14; overflow: hidden;
  }}
  canvas {{
    display: block; width: 100%; height: 100%;
    outline: none; cursor: default;
  }}
  .loading-pill {{
    position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
    padding: 5px 12px; border-radius: 999px;
    background: rgba(13, 19, 34, 0.88); border: 1px solid rgba(148,178,232,0.22);
    color: #cbd5e1; font-size: 11.5px; pointer-events: none;
    transition: opacity 220ms ease;
  }}
  .loading-pill.hidden {{ opacity: 0; }}
  .ime {{
    position: fixed; bottom: 8px; left: 8px; opacity: 0; pointer-events: none; width: 1px; height: 1px;
  }}
</style>
</head>
<body>
  <div class="stage">
    <canvas id="cv" width="{VIEWPORT_W}" height="{VIEWPORT_H}" tabindex="0"></canvas>
    <div class="loading-pill" id="pill">正在连接云端浏览器…</div>
    <input class="ime" id="ime" autocomplete="off" />
  </div>
<script>
(() => {{
  const token = {json.dumps(view_token)};
  const cv = document.getElementById('cv');
  const ctx = cv.getContext('2d');
  const pill = document.getElementById('pill');
  const ime = document.getElementById('ime');
  const img = new Image();
  let ws = null;
  let retryMs = 1000;
  let vw = {VIEWPORT_W}, vh = {VIEWPORT_H};
  let resizeTimer = null;

  img.onload = () => {{
    pill.classList.add('hidden');
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
  }};

  function syncSize() {{
    const rect = cv.getBoundingClientRect();
    const cssW = Math.max(360, Math.round(rect.width));
    const cssH = Math.max(360, Math.round(rect.height));
    // Always render remote Chrome at >= 1024px desktop width so Feishu / LinkedIn never collapse to mobile view
    const w = Math.max(1024, cssW);
    const h = Math.max(680, Math.round(w * (cssH / cssW)));
    if (w !== vw || h !== vh) {{
      vw = w; vh = h;
      cv.width = w; cv.height = h;
    }}
    send({{ type: 'resize', width: w, height: h }});
  }}

  function coords(e) {{
    const rect = cv.getBoundingClientRect();
    const x = Math.max(0, Math.min(vw, ((e.clientX - rect.left) / rect.width) * vw));
    const y = Math.max(0, Math.min(vh, ((e.clientY - rect.top) / rect.height) * vh));
    return {{ x: Math.round(x), y: Math.round(y) }};
  }}

  function send(obj) {{
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }}

  function connect() {{
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${{proto}}//${{location.host}}/api/twin/v1/browser/cdp-stream/${{encodeURIComponent(token)}}`;
    pill.textContent = '正在连接云端浏览器…';
    pill.classList.remove('hidden');
    ws = new WebSocket(url);
    ws.onopen = () => {{
      retryMs = 1000;
      syncSize();
    }};
    ws.onmessage = (ev) => {{
      try {{
        const msg = JSON.parse(ev.data);
        if (msg.type === 'frame' && msg.data) {{
          img.src = 'data:image/jpeg;base64,' + msg.data;
        }} else if (msg.type === 'url' && msg.url) {{
          try {{ window.parent.postMessage({{ type: 'loka-browser-url', url: msg.url }}, '*'); }} catch {{}}
        }} else if (msg.type === 'error') {{
          pill.textContent = msg.message || '连接中断';
          pill.classList.remove('hidden');
        }}
      }} catch {{}}
    }};
    ws.onclose = () => {{
      pill.textContent = '正在重连…';
      pill.classList.remove('hidden');
      setTimeout(() => {{ retryMs = Math.min(retryMs * 1.6, 8000); connect(); }}, retryMs);
    }};
  }}

  window.addEventListener('message', (ev) => {{
    if (ev.data && ev.data.type === 'navigate' && ev.data.url) {{
      send({{ type: 'navigate', url: ev.data.url }});
    }}
  }});

  window.addEventListener('resize', () => {{
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(syncSize, 180);
  }});

  cv.addEventListener('mousedown', (e) => {{
    cv.focus();
    const p = coords(e);
    send({{ type: 'mouse', event: 'mousePressed', x: p.x, y: p.y, button: e.button === 2 ? 'right' : 'left', clickCount: e.detail || 1 }});
  }});
  cv.addEventListener('mouseup', (e) => {{
    const p = coords(e);
    send({{ type: 'mouse', event: 'mouseReleased', x: p.x, y: p.y, button: e.button === 2 ? 'right' : 'left', clickCount: e.detail || 1 }});
  }});
  cv.addEventListener('mousemove', (e) => {{
    if (e.buttons) {{
      const p = coords(e);
      send({{ type: 'mouse', event: 'mouseMoved', x: p.x, y: p.y, button: 'left', clickCount: 0 }});
    }}
  }});
  let wheelAccX = 0, wheelAccY = 0, wheelLastPos = {{ x: 400, y: 400 }}, wheelRaf = 0;
  cv.addEventListener('wheel', (e) => {{
    e.preventDefault();
    wheelLastPos = coords(e);
    wheelAccX += e.deltaX;
    wheelAccY += e.deltaY;
    if (!wheelRaf) {{
      wheelRaf = requestAnimationFrame(() => {{
        send({{ type: 'wheel', x: wheelLastPos.x, y: wheelLastPos.y, deltaX: Math.round(wheelAccX), deltaY: Math.round(wheelAccY) }});
        wheelAccX = 0; wheelAccY = 0; wheelRaf = 0;
      }});
    }}
  }}, {{ passive: false }});

  const SPECIAL_KEYS = new Set(['Backspace','Enter','Tab','Escape','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Delete','Home','End']);
  cv.addEventListener('keydown', (e) => {{
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'v') {{
      navigator.clipboard?.readText().then((t) => {{ if (t) send({{ type: 'text', text: t }}); }}).catch(() => {{}});
      return;
    }}
    if (SPECIAL_KEYS.has(e.key)) {{
      e.preventDefault();
      send({{ type: 'key', event: 'keyDown', key: e.key, code: e.code, windowsVirtualKeyCode: e.keyCode }});
      send({{ type: 'key', event: 'keyUp', key: e.key, code: e.code, windowsVirtualKeyCode: e.keyCode }});
    }} else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {{
      e.preventDefault();
      send({{ type: 'text', text: e.key }});
    }}
  }});

  ime.addEventListener('compositionend', () => {{
    if (ime.value) {{ send({{ type: 'text', text: ime.value }}); ime.value = ''; }}
  }});

  connect();
}})();
</script>
</body>
</html>
"""
