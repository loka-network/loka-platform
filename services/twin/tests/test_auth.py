import importlib
import time

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient
import jwt
import pytest

from loka_memory import Memory
from loka_memory.store import InMemoryStore as SeaStore
from loka_twin.judge import StubBackend
from loka_twin.store import MemoryStore

app_module = importlib.import_module("loka_twin.app")


@pytest.fixture()
def private_api(monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    monkeypatch.setenv("LOKA_TWIN_AUTH_MODE", "privy")
    monkeypatch.setenv("LOKA_TWIN_PRIVY_APP_ID", "test-app")
    monkeypatch.setenv("LOKA_TWIN_PRIVY_VERIFICATION_KEY", public.decode().replace("\n", "\\n"))
    monkeypatch.setenv("LOKA_TWIN_TOKEN", "proxy-secret")
    monkeypatch.setenv("LOKA_RESEARCH_AUTO", "0")
    store = MemoryStore()
    backend = StubBackend()
    monkeypatch.setattr(app_module, "_store", store)
    monkeypatch.setattr(app_module, "_backend", backend)
    monkeypatch.setattr(app_module, "_memory", Memory(SeaStore(), backend))
    monkeypatch.setattr(app_module, "_jobs", {})
    monkeypatch.setattr(app_module.research, "study", lambda *_args, **_kwargs: None)

    def authorization(subject="did:privy:alice", signed_by=key, **claims):
        now = int(time.time())
        payload = {"sub": subject, "aud": "test-app", "iss": "privy.io", "sid": "session",
                   "iat": now, "exp": now + 600, **claims}
        token = jwt.encode(payload, signed_by, algorithm="ES256")
        return {"Authorization": "Bearer proxy-secret", "X-Loka-User-Authorization": f"Bearer {token}"}

    return TestClient(app_module.app), authorization, store


def test_privy_signature_and_gateway_are_required(private_api):
    client, sign, _ = private_api
    proxy = {"Authorization": "Bearer proxy-secret"}
    assert client.get("/v1/auth/config", headers=proxy).json()["app_id"] == "test-app"
    assert client.get("/v1/twins", headers=proxy).status_code == 401
    assert client.get("/v1/twins", headers={**sign(), "Authorization": "Bearer wrong"}).status_code == 401
    for headers in (
        sign(signed_by=ec.generate_private_key(ec.SECP256R1())),
        sign(aud="another-app"), sign(iss="another-issuer"), sign(exp=1),
        sign(sid=""), sign(subject="alice"),
    ):
        assert client.get("/v1/twins", headers=headers).status_code == 401
    assert client.get("/v1/twins", headers=sign()).status_code == 200


def test_every_twin_resource_is_owner_scoped(private_api):
    client, sign, store = private_api
    owner = sign()
    outsider = sign("did:privy:bob")
    twin = client.post("/v1/twins", headers=owner,
                       json={"display_name": "Same name", "owner_subject": "did:privy:bob"}).json()
    twin_id = twin["twin_id"]
    path = f"/v1/twins/{twin_id}"
    assert store.get_twin(twin_id)["owner_subject"] == "did:privy:alice"
    assert client.get("/v1/twins", headers=owner).json()["twins"][0]["twin_id"] == twin_id
    assert client.get("/v1/twins", headers=outsider).json() == {"twins": []}
    for suffix in ("", "/messages", "/sea", "/speech", "/sea/rehearsals"):
        assert client.get(path + suffix, headers=owner).status_code == 200
        assert client.get(path + suffix, headers=outsider).status_code == 404
    assert client.post(path + "/tell", headers=outsider, json={"text": "Write to someone else"}).status_code == 404
    assert client.post("/v1/contexts", headers=outsider,
                       json={"twin_id": twin_id, "state_text": "Someone else's context"}).status_code == 404

    ask = client.post(path + "/tick", headers=owner, json={"language": "en"}).json()["material_ask"]
    assert ask["question"].startswith("What could you show me")
    answer_path = f"/v1/asks/{ask['ask_id']}/answer"
    assert client.post(answer_path, headers=outsider, json={"answer": "Not now"}).status_code == 404
    assert client.post(answer_path, headers=owner, json={"answer": "Not now"}).status_code == 200
    store.create_twin({"twin_id": "old-twin", "display_name": "Same name"})
    assert client.get("/v1/twins/old-twin", headers=owner).status_code == 404


def test_new_replies_keep_request_language_without_a_model(private_api):
    client, sign, _ = private_api
    headers = sign()
    twin = client.post("/v1/twins", headers=headers, json={"display_name": "Test"}).json()
    path = f"/v1/twins/{twin['twin_id']}"
    for language, text, expected in (
        ("en", "OK", "Got it."),
        ("zh", "/path/to/a/file.txt", "请选择"),
        ("en", "Look up project history", "I'll look up"),
        ("zh", "去查一下项目历史", "我去"),
    ):
        response = client.post(path + "/tell", headers=headers, json={"text": text, "language": language})
        assert response.status_code == 200
        reply = response.json()["reply"]
        if language == "zh" and text.startswith("/"):
            assert "上传" in reply
        else:
            assert expected in reply
    thread = client.get(path + "/messages", headers=headers).json()["messages"]
    assert any("couldn't find reliable sources" in msg["text"] for msg in thread)
    assert any("没找到靠谱的资料" in msg["text"] for msg in thread)
