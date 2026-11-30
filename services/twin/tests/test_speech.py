"""Speech endpoints use the selected audio engine without sending a chat turn."""

import io
import wave
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from loka_twin import speech


def _client():
    def lookup(twin_id):
        if twin_id != "fixture":
            raise HTTPException(404)

    app = FastAPI()
    app.include_router(speech.router(lookup))
    return TestClient(app)


def test_speech_is_optional_and_audio_requests_are_bounded(monkeypatch):
    monkeypatch.delenv("LOKA_TWIN_SPEECH", raising=False)
    client = _client()
    url = "/v1/twins/fixture/speech"
    assert client.get(url).json() == {"transcribe": False, "speak": False}
    assert client.post(url + "/transcribe", content=b"recording").status_code == 503
    assert client.get("/v1/twins/unknown/speech").status_code == 404

    monkeypatch.setenv("LOKA_TWIN_SPEECH", "1")
    monkeypatch.setattr(speech, "MAX_BYTES", 9)
    client = _client()
    assert client.post(url + "/transcribe", content=b"bad").status_code == 415
    audio = {"Content-Type": "audio/webm;codecs=opus"}
    assert client.post(url + "/transcribe", headers=audio, content=b"").status_code == 422
    assert client.post(url + "/transcribe", headers=audio, content=b"audio" * 2).status_code == 413
    assert client.post(url + "/transcribe?language=auto", headers=audio).status_code == 422


def test_recognition_and_playback_dispatch_separately(monkeypatch):
    monkeypatch.setenv("LOKA_TWIN_SPEECH", "1")
    monkeypatch.setenv("LOKA_TWIN_TTS", "edge-tts")
    received = []

    def decode(data, format_name):
        received.append((data, format_name))
        return b"\x01\x00" * 20

    class Asr:
        def transcribe(self, pcm, sample_rate):
            received.append((len(pcm), sample_rate))
            return SimpleNamespace(text=" a transcript ")

    def asr(language):
        received.append(language)
        return Asr()

    class Tts:
        def synthesize(self, text):
            received.append(text)
            return SimpleNamespace(pcm=b"\x01\x00" * 20, sample_rate=24_000,
                                   backend="edge-tts", meta={})

    monkeypatch.setattr(speech, "_pcm", decode)
    monkeypatch.setattr(speech, "_asr", asr)
    monkeypatch.setattr(speech, "_tts", lambda backend, language: Tts())

    client = _client()
    url = "/v1/twins/fixture/speech"
    result = client.post(url + "/transcribe?language=en", content=b"capture",
                         headers={"Content-Type": "audio/webm;codecs=opus"})
    assert result.status_code == 200
    assert result.json()["text"] == "a transcript"
    assert received == [(b"capture", "matroska"), "en", (40, 16_000)]

    result = client.post(url + "/speak", json={"text": "written reply", "language": "en"})
    assert result.status_code == 200
    assert received[-1] == "written reply"
    assert result.headers["Content-Type"] == "audio/wav"
    assert result.headers["Server-Timing"].startswith("tts;dur=")
    with wave.open(io.BytesIO(result.content), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (24_000, 1, 20)
