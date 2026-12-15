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


async def stream_cdp_to_websocket(
    websocket: Any,
    *,
    cdp_ws_url: str,
    initial_url: str = "",
) -> None:
    """Bridge a FastAPI WebSocket to Chrome CDP screencast + interactive mouse/keyboard input."""
    await websocket.accept()
    cdp = AsyncCDPClient(cdp_ws_url)
    try:
        await cdp.connect(timeout=10.0)
        targets_res = await cdp.call("Target.getTargets")
        page_targets = [
            t for t in (targets_res.get("targetInfos") or [])
            if t.get("type") == "page" and not str(t.get("url") or "").startswith("devtools://")
        ]
        target_id = ""
        for t in reversed(page_targets):
            if str(t.get("url") or "") not in ("", "about:blank"):
                target_id = str(t["targetId"])
                break
        if not target_id and page_targets:
            target_id = str(page_targets[0]["targetId"])
        if not target_id:
            created = await cdp.call("Target.createTarget", {"url": initial_url or "https://www.google.com"})
            target_id = str(created.get("targetId") or "")

        await cdp.call("Target.activateTarget", {"targetId": target_id})
        attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        sid = str(attached.get("sessionId") or "")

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
        if initial_url and cur_url in ("", "about:blank"):
            await cdp.call("Page.navigate", {"url": initial_url}, session_id=sid)
            cur_url = initial_url

        await cdp.call(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 70,
                "maxWidth": VIEWPORT_W,
                "maxHeight": VIEWPORT_H,
                "everyNthFrame": 1,
            },
            session_id=sid,
        )
        await websocket.send_json({"type": "ready", "width": VIEWPORT_W, "height": VIEWPORT_H})
        if cur_url:
            await websocket.send_json({"type": "url", "url": cur_url})

        async def _push_snapshot() -> None:
            try:
                shot = await cdp.call(
                    "Page.captureScreenshot",
                    {"format": "jpeg", "quality": 70},
                    session_id=sid,
                    timeout=5.0,
                )
                if shot.get("data"):
                    await websocket.send_json({"type": "frame", "data": shot["data"]})
            except Exception:
                pass

        await _push_snapshot()

        last_frame_at = [asyncio.get_running_loop().time()]

        async def _cdp_to_client() -> None:
            while True:
                ev = await cdp.next_event(timeout=1.2)
                if ev is None:
                    # Keep canvas crisp even when Chrome screencast is idle (e.g. static page / QR login)
                    if asyncio.get_running_loop().time() - last_frame_at[0] >= 1.2:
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
                        asyncio.create_task(
                            cdp.call("Page.screencastFrameAck", {"sessionId": frame_sid}, session_id=sid)
                        )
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
                if kind == "mouse":
                    await cdp.call(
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
                    await cdp.call(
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
                    await cdp.call("Input.dispatchKeyEvent", params_k, session_id=sid)
                elif kind == "text":
                    txt = str(msg.get("text") or "")
                    if txt:
                        await cdp.call("Input.insertText", {"text": txt}, session_id=sid)
                elif kind == "navigate":
                    u = str(msg.get("url") or "").strip()
                    if u:
                        await cdp.call("Page.navigate", {"url": u}, session_id=sid)
                elif kind == "reload":
                    await cdp.call("Page.reload", {}, session_id=sid)
                if kind in ("mouse", "wheel", "key", "text", "navigate", "reload"):
                    if kind != "mouse" or msg.get("event") == "mouseReleased":
                        asyncio.create_task(_push_snapshot())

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


def render_viewer_html(session_id: str) -> str:
    """Self-contained interactive HTML5 Canvas viewer for our native CDP screencast."""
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
    display: flex; flex-direction: column;
  }}
  .bar {{
    height: 30px; padding: 0 10px;
    display: flex; align-items: center; gap: 8px;
    background: #0d1322; border-bottom: 1px solid rgba(148,178,232,0.14);
    flex-shrink: 0;
  }}
  .dot {{ width: 7px; height: 7px; border-radius: 99px; background: #fbbf24; }}
  .dot.live {{ background: #34d399; box-shadow: 0 0 8px rgba(52,211,153,0.6); }}
  .dot.err {{ background: #f87171; }}
  .status {{ font-size: 11.5px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1; }}
  .btn {{
    border: 1px solid rgba(148,178,232,0.22); background: rgba(255,255,255,0.05);
    color: #cbd5e1; border-radius: 6px; padding: 2px 8px; font-size: 11px; cursor: pointer;
  }}
  .btn:hover {{ background: rgba(255,255,255,0.12); color: #fff; }}
  .stage {{
    flex: 1; position: relative; display: grid; place-items: center;
    background: #05070e; overflow: hidden;
  }}
  canvas {{
    max-width: 100%; max-height: 100%; width: 100%; height: 100%;
    object-fit: contain; outline: none; cursor: default;
  }}
  .ime {{
    position: fixed; bottom: 8px; left: 8px; opacity: 0; pointer-events: none; width: 1px; height: 1px;
  }}
</style>
</head>
<body>
  <div class="bar">
    <span class="dot" id="dot"></span>
    <span class="status" id="status">正在连接云端 Chrome…</span>
    <button class="btn" id="reloadBtn" title="刷新页面">↻ 刷新</button>
  </div>
  <div class="stage">
    <canvas id="cv" width="{VIEWPORT_W}" height="{VIEWPORT_H}" tabindex="0"></canvas>
    <input class="ime" id="ime" autocomplete="off" />
  </div>
<script>
(() => {{
  const sid = {json.dumps(session_id)};
  const cv = document.getElementById('cv');
  const ctx = cv.getContext('2d');
  const dot = document.getElementById('dot');
  const statusEl = document.getElementById('status');
  const ime = document.getElementById('ime');
  const img = new Image();
  let ws = null;
  let retryMs = 1000;
  let vw = {VIEWPORT_W}, vh = {VIEWPORT_H};

  img.onload = () => {{ ctx.drawImage(img, 0, 0, cv.width, cv.height); }};

  function setStatus(cls, text) {{
    dot.className = 'dot ' + cls;
    statusEl.textContent = text;
  }}

  function coords(e) {{
    const rect = cv.getBoundingClientRect();
    const scale = Math.min(rect.width / vw, rect.height / vh);
    const drawW = vw * scale, drawH = vh * scale;
    const ox = rect.left + (rect.width - drawW) / 2;
    const oy = rect.top + (rect.height - drawH) / 2;
    const x = Math.max(0, Math.min(vw, (e.clientX - ox) / scale));
    const y = Math.max(0, Math.min(vh, (e.clientY - oy) / scale));
    return {{ x: Math.round(x), y: Math.round(y) }};
  }}

  function send(obj) {{
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }}

  function connect() {{
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${{proto}}//${{location.host}}/api/twin/v1/browser/cdp-stream/${{encodeURIComponent(sid)}}`;
    setStatus('', '正在连接云端 Chrome…');
    ws = new WebSocket(url);
    ws.onopen = () => {{ retryMs = 1000; setStatus('live', '已连接 · 可直接点击/扫码/输入'); }};
    ws.onmessage = (ev) => {{
      try {{
        const msg = JSON.parse(ev.data);
        if (msg.type === 'frame' && msg.data) {{
          img.src = 'data:image/jpeg;base64,' + msg.data;
        }} else if (msg.type === 'url' && msg.url) {{
          setStatus('live', msg.url);
        }} else if (msg.type === 'error') {{
          setStatus('err', msg.message || '连接中断');
        }}
      }} catch {{}}
    }};
    ws.onclose = () => {{
      setStatus('err', '连接已断开，正在重连…');
      setTimeout(() => {{ retryMs = Math.min(retryMs * 1.6, 8000); connect(); }}, retryMs);
    }};
  }}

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
  cv.addEventListener('wheel', (e) => {{
    e.preventDefault();
    const p = coords(e);
    send({{ type: 'wheel', x: p.x, y: p.y, deltaX: e.deltaX, deltaY: e.deltaY }});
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

  document.getElementById('reloadBtn').addEventListener('click', () => send({{ type: 'reload' }}));
  connect();
}})();
</script>
</body>
</html>
"""
