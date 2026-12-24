"""What keeps one person's twin apart from another's, and from the network it runs in.

The browser half needs a real Chromium to mean anything -- a fake would only repeat the
assumptions -- so it is skipped unless ``LOKA_TEST_CDP_WS`` names one:

    chrome --headless=new --remote-debugging-port=9333 --user-data-dir=$(mktemp -d)
    export LOKA_TEST_CDP_WS=$(curl -s localhost:9333/json/version | jq -r .webSocketDebuggerUrl)

The database half is skipped unless ``LOKA_TWIN_DSN`` is set, like test_postgres.py.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from loka_twin import cdp_viewer, cloud_browser, open_oauth, scout_api, search, twin_v2
from loka_twin.app import app
from starlette.websockets import WebSocketDisconnect

app_module = importlib.import_module("loka_twin.app")
client = TestClient(app)
CDP_WS = os.getenv("LOKA_TEST_CDP_WS", "")
DSN = os.getenv("LOKA_TWIN_DSN", "")
needs_chrome = pytest.mark.skipif(not CDP_WS, reason="set LOKA_TEST_CDP_WS to run the browser tests")
needs_postgres = pytest.mark.skipif(not DSN, reason="set LOKA_TWIN_DSN to run the Postgres tests")


def _twin() -> str:
    return client.post("/v1/twins", json={"display_name": "t"}).json()["twin_id"]


# ═══════════════════════════════════ the cloud browser ═══════════════════════════════════


@pytest.fixture
def steel(monkeypatch):
    """A Steel that answers from memory: sessions are always live, contexts are numbered."""
    made: list[str] = []

    async def create(_ws):
        made.append(f"ctx{len(made)}")
        return made[-1]

    async def alive(_ws, context_id):
        return context_id in made

    async def opened(_ws, _context_id, _url):
        return None

    monkeypatch.setenv("LOKA_STEEL_URL", "http://steel.test")
    monkeypatch.setattr(cloud_browser, "_steel_session_id", "steel-1")
    monkeypatch.setattr(cloud_browser, "_is_steel_session_live", lambda sid: sid == "steel-1")
    monkeypatch.setattr(cloud_browser, "_SESSIONS", {})
    monkeypatch.setattr(cloud_browser, "_STEEL_CONTEXTS", {})
    monkeypatch.setattr(cdp_viewer, "create_context", create)
    monkeypatch.setattr(cdp_viewer, "context_alive", alive)
    monkeypatch.setattr(cdp_viewer, "open_in_context", opened)
    return made


def _stream_target(monkeypatch, token: str):
    """Which context a viewer link streams, or None when the link is refused."""
    seen = {}

    async def stream(websocket, *, cdp_ws_url, context_id, initial_url):
        seen["context"] = context_id
        await websocket.accept()
        await websocket.close()

    monkeypatch.setattr(cdp_viewer, "stream_cdp_to_websocket", stream)
    try:
        with client.websocket_connect(f"/v1/browser/cdp-stream/{token}") as ws:
            ws.receive_text()
    except WebSocketDisconnect:
        pass
    return seen.get("context")


def _token(session: dict) -> str:
    return session["live_view_url"].rsplit("/", 1)[1]


def test_a_viewer_link_opens_only_its_own_twins_browser(steel, monkeypatch) -> None:
    a, b = _twin(), _twin()
    first = client.post(f"/v1/twins/{a}/browser/session", json={}).json()["session"]
    second = client.post(f"/v1/twins/{b}/browser/session", json={}).json()["session"]
    assert _stream_target(monkeypatch, _token(first)) == cloud_browser._STEEL_CONTEXTS[a]
    assert _stream_target(monkeypatch, _token(second)) == cloud_browser._STEEL_CONTEXTS[b]
    assert cloud_browser._STEEL_CONTEXTS[a] != cloud_browser._STEEL_CONTEXTS[b]


def test_a_made_up_or_closed_viewer_link_is_refused(steel, monkeypatch) -> None:
    twin = _twin()
    session = client.post(f"/v1/twins/{twin}/browser/session", json={}).json()["session"]
    for guess in ("nope", session["session_id"], "steel-1", twin):
        assert _stream_target(monkeypatch, guess) is None
        assert client.get(f"/v1/browser/viewer/{guess}").status_code == 404
    token = _token(session)
    assert client.get(f"/v1/browser/viewer/{token}").status_code == 200
    client.delete(f"/v1/twins/{twin}/browser/session")
    assert _stream_target(monkeypatch, token) is None


def test_browser_control_addresses_never_leave_the_server(steel) -> None:
    twin = _twin()
    session = client.post(f"/v1/twins/{twin}/browser/session", json={}).json()["session"]
    assert "cdp_url" not in session and "view_token" not in session
    shown = client.get(f"/v1/twins/{twin}/browser/session").json()["session"]
    assert "cdp_url" not in shown and "view_token" not in shown


def test_a_browser_that_cannot_be_isolated_is_not_shared(steel, monkeypatch) -> None:
    async def refuse(_ws):
        raise RuntimeError("no contexts")

    monkeypatch.setattr(cdp_viewer, "create_context", refuse)
    twin = _twin()
    session = client.post(f"/v1/twins/{twin}/browser/session", json={}).json()["session"]
    assert session["provider"] == "preview" and session["live_view_url"] is None
    assert cloud_browser.steel_target(twin) is None


@pytest.fixture
def site():
    """A page that shows, and sets, the visitor's cookie."""

    class Page(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            cookie = self.headers.get("Cookie") or "none"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            if "login" in self.path:
                self.send_header("Set-Cookie", f"who={self.path.split('=')[1]}; Path=/")
            self.end_headers()
            self.wfile.write(f"<title>site</title><p>cookie is {cookie}</p>".encode())

        def log_message(self, *_args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@needs_chrome
def test_two_twins_in_one_chromium_do_not_share_logins_or_tabs(site) -> None:
    async def run() -> None:
        a, b = await cdp_viewer.create_context(CDP_WS), await cdp_viewer.create_context(CDP_WS)
        assert await cdp_viewer.context_alive(CDP_WS, a)
        await cdp_viewer.open_in_context(CDP_WS, a, f"{site}/login=alice")
        await asyncio.sleep(1.0)
        mine = await cdp_viewer.cdp_read_full_page(CDP_WS, f"{site}/me", context_id=a, max_scrolls=1)
        theirs = await cdp_viewer.cdp_read_full_page(CDP_WS, f"{site}/me", context_id=b, max_scrolls=1)
        assert "who=alice" in mine["text"]
        assert "cookie is none" in theirs["text"]
        gone = await cdp_viewer.cdp_read_full_page(CDP_WS, f"{site}/me", context_id="gone")
        assert not gone["ok"] and not gone["text"]

    asyncio.run(run())


@needs_chrome
def test_the_live_view_shows_the_owners_tab(site) -> None:
    class Socket:
        def __init__(self) -> None:
            self.sent: list[dict] = []

        async def accept(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def send_json(self, data: dict) -> None:
            self.sent.append(data)

        async def receive_text(self) -> str:
            while not any(m["type"] == "frame" for m in self.sent):
                await asyncio.sleep(0.05)
            raise RuntimeError("viewer left")

    async def run() -> None:
        a, b = await cdp_viewer.create_context(CDP_WS), await cdp_viewer.create_context(CDP_WS)
        await cdp_viewer.open_in_context(CDP_WS, a, f"{site}/a")
        await cdp_viewer.open_in_context(CDP_WS, b, f"{site}/b")      # the newest tab is b's
        await asyncio.sleep(1.0)
        socket = Socket()
        await asyncio.wait_for(cdp_viewer.stream_cdp_to_websocket(
            socket, cdp_ws_url=CDP_WS, context_id=a), timeout=20)
        assert [m["url"] for m in socket.sent if m["type"] == "url"] == [f"{site}/a"]
        assert any(m["type"] == "frame" for m in socket.sent)

    asyncio.run(run())


# ═══════════════════════════════════ public links ═════════════════════════════════════════


def test_a_public_link_cannot_reach_inside_the_network(monkeypatch) -> None:
    fetched, kept = [], []

    def check(url: str) -> None:
        if "example.org" not in url:
            raise search.Unsafe(url)

    monkeypatch.setattr(app_module.search, "check_url", check)
    monkeypatch.setattr(app_module.search, "fetch", lambda url, **_kw: fetched.append(url) or {
        "url": url, "title": "Me", "text": "I build things"})
    monkeypatch.setattr(app_module._memory, "ingest", lambda _tid, text, **_kw: kept.append(text))
    client.post("/v1/scout/v2/profile", json={"manual_links": {
        "site": "https://example.org/me", "db": "http://127.0.0.1:5432/", "steel": "http://steel:3000/"}})
    for worker in threading.enumerate():
        if "_ingest_public_links" in worker.name:
            worker.join(timeout=5)
    assert fetched == ["https://example.org/me"]
    assert len(kept) == 1 and "I build things" in kept[0]


@pytest.mark.parametrize("url", ["http://127.0.0.1:8100/health", "http://169.254.169.254/latest/",
                                 "http://10.0.0.5/", "file:///etc/passwd", "http://[::1]/"])
def test_private_addresses_are_unsafe(url: str) -> None:
    with pytest.raises(search.Unsafe):
        search.check_url(url)


# ═══════════════════════════════════ recall ═══════════════════════════════════════════════


def _remember(twin_id: str, kind: str, label: str, summary: str = "") -> None:
    from loka_memory import nodes

    memory = app_module._memory
    node = nodes.new_node(twin_id, kind, label, summary=summary, state="active", at=memory.now(),
                          ontology_version=memory.schema_for(twin_id).version)
    memory.store.put_node(node)


def test_the_agent_recalls_what_the_memory_holds(monkeypatch) -> None:
    twin = _twin()
    _remember(twin, "project", "Orchid launch", "ships in March")
    got = {}

    def run(_twin_id, _prompt, *, memory_recall_fn, **_kw):
        got["lines"] = memory_recall_fn(twin, "Orchid launch")
        yield 'event: done\ndata: {}\n\n'

    monkeypatch.setattr(app_module.agent_runtime, "stream_agent_run", run)
    client.post(f"/v1/twins/{twin}/agent/run", json={"prompt": "how is Orchid launch going"})
    assert "Orchid launch: ships in March" in got["lines"]


def test_a_partner_app_gets_topic_memories_but_not_private_ones() -> None:
    twin = _twin()
    _remember(twin, "project", "Orchid launch", "ships in March")
    _remember(twin, "value", "Orchid matters more than money")
    lines = app_module._partner_memory(twin, "Orchid launch", 8)
    assert lines == ["Orchid launch: ships in March"]


# ═══════════════════════════════════ what survives a restart ══════════════════════════════


def test_the_twins_own_database_setting_is_enough(monkeypatch) -> None:
    for name in ("DATABASE_URL", "TWIN_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOKA_TWIN_DSN", "postgresql://127.0.0.1:1/none")
    for store in (scout_api.ScoutStore, twin_v2.TwinV2Store, open_oauth.OpenOAuthStore):
        monkeypatch.setattr(store, "_try_init_pg", lambda self: False)
        assert store()._dsn == "postgresql://127.0.0.1:1/none"


@needs_postgres
def test_rooms_profiles_and_grants_survive_a_restart(monkeypatch) -> None:
    for name in ("DATABASE_URL", "TWIN_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    owner = f"o_{uuid.uuid4().hex[:8]}"
    scout_api.ScoutStore().save_profile(owner, role="Founder", goal="g")
    twin_v2.TwinV2Store().save_profile(owner, {"twin_name": "Iris"})
    code = open_oauth.OpenOAuthStore().issue_code(
        client_id="c", owner_id=owner, twin_id="t", scopes=[], redirect_uri="https://x")
    assert scout_api.ScoutStore().get_profile(owner)["role"] == "Founder"
    assert twin_v2.TwinV2Store().get_profile(owner)["twin_name"] == "Iris"
    with open_oauth.OpenOAuthStore()._conn() as conn:
        assert conn.execute("SELECT 1 FROM open_oauth_codes WHERE code=%s", (code,)).fetchone()


@needs_postgres
def test_a_failed_read_never_overwrites_a_saved_profile(monkeypatch) -> None:
    owner = f"o_{uuid.uuid4().hex[:8]}"
    store = twin_v2.TwinV2Store(DSN)
    store.save_profile(owner, {"twin_name": "Iris"})
    real, broken = store._pool, [True]

    class Flaky:
        def connection(self):
            if broken and broken.pop():
                raise RuntimeError("dropped")
            return real.connection()

    store._pool = Flaky()
    with pytest.raises(RuntimeError):
        store.save_profile(owner, {"goal": "x"})
    assert store.get_profile(owner)["twin_name"] == "Iris"
