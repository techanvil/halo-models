import array
import io
import json
import math
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from halo_models import design, recorder as rec, voice_server as vs
from test_voice_server import serve

RATE = 16000


def wav(seconds, level=3000, quiet=1.0):
    tone = [int(level * math.sin(i / 5)) for i in range(int(seconds * RATE))]
    gap = [0] * int(quiet * RATE)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(array.array("h", gap + tone + gap).tobytes())
    return buf.getvalue()


def form(audio):
    head = b'--xyz\r\nContent-Disposition: form-data; name="model"\r\n\r\nqwen\r\n' \
           b'--xyz\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
    return "multipart/form-data; boundary=xyz", head + audio + b"\r\n--xyz--\r\n"


@pytest.fixture
def world(tmp_path, monkeypatch):
    class Asr(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(400 if b"RIFF" not in body else 200)
            self.end_headers(); self.wfile.write(b'{"text": "Hello  there"}')

        def log_message(self, *_): pass

    asr = serve(ThreadingHTTPServer(("127.0.0.1", 0), Asr))
    calls = []
    v = vs.Voices({"clone": 3}, tmp_path / "current", "x", "x", {"clone": "tts-clone"}, tmp_path / "voices",
                  lambda *a: calls.append(a), asr=asr.server_port)
    monkeypatch.setattr(v, "_loaded", lambda kind: ["tom"])
    server = serve(vs.make_server(0, v))
    server.voices, server.calls = v, calls
    yield server
    for s in (server, asr):
        s.shutdown(); s.server_close()


def post(server, path, body, kind="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}{path}", data, {"Content-Type": kind})) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def say(server, audio):
    kind, body = form(audio)
    return post(server, "/v1/audio/transcriptions", body, kind)


def test_file_comes_out_of_the_form_unchanged():
    audio = bytes(range(256)) * 3 + b"\r\n"
    assert rec.wav_in(*form(audio)) == audio
    assert rec.wav_in("application/json", b"{}") is None


def test_clone_by_talking(world):
    assert say(world, wav(5)) == (200, {"text": "Hello  there"})  # before anybody asked: not kept
    assert post(world, "/voices/clone", {})[0] == 404
    assert post(world, "/voices/listen", {"name": "Tom!"}) == (200, {"name": "tom"})
    assert post(world, "/voices/clone", {})[0] == 409
    say(world, wav(4))
    code, answer = post(world, "/voices/clone", {})
    assert code == 409 and "only 4 seconds" in answer["error"]
    say(world, wav(4))
    assert post(world, "/voices/clone", {})[1]["voice"] == "tom"
    assert world.voices.current() == "tom"
    assert world.calls == [("restart", "tts-clone")]  # also when a voice of that name was loaded
    d = world.voices.recordings
    assert (d / "tom.txt").read_text() == "Hello there. Hello there.\n"
    with wave.open(str(d / "tom.wav")) as w:
        samples = array.array("h", w.readframes(w.getnframes()))
        assert w.getframerate() == RATE and 8.3 < len(samples) / RATE < 9.2  # the silence around it is gone
    assert max(samples) == pytest.approx(0.8 * 32767, rel=0.01)
    assert world.voices.recorder.wanted() is None


def test_existing_voices_are_safe(world):
    d = world.voices.recordings
    d.mkdir()
    for n in ("tom", "captain", "mine"):
        (d / f"{n}.wav").write_text("x"); (d / f"{n}.txt").write_text("x")
    (d / "tom.json").write_text('{"description": "Tom", "recorded": true}')
    (d / "captain.json").write_text('{"description": "A captain"}')
    assert post(world, "/voices/listen", {"name": "tom"})[0] == 404
    assert post(world, "/voices/listen", {"name": "tom", "replace": True})[0] == 200
    for n in ("captain", "mine"):
        code, answer = post(world, "/voices/listen", {"name": n, "replace": True})
        assert code == 404 and "can't be replaced" in answer["error"]


def test_silence_and_errors_are_not_kept(world):
    post(world, "/voices/listen", {"name": "tom"})
    say(world, wav(0))
    assert say(world, b"nonsense")[0] == 400
    assert world.voices.recorder.seconds() == 0


def test_cleaning(world, monkeypatch, capsys):
    d, seen = world.voices.recordings, []
    world.voices.cleaner = d / "none"

    def record():
        post(world, "/voices/listen", {"name": "tom", "replace": True})
        say(world, wav(7))
        assert post(world, "/voices/clone", {})[0] == 200
        return [(d / p).read_bytes() for p in ("originals/tom.wav", "tom.wav")]

    original, used = record()  # not installed
    assert original == used and "isn't installed" in capsys.readouterr().err

    def clean(folder, recording, result):
        seen.append(recording)
        result.write_bytes(wav(3))
    monkeypatch.setattr(rec.denoise, "clean", clean)
    original2, used = record()
    assert original2 == original and len(used) < len(original) and seen == [d / "originals/tom.wav"]
    assert sorted(p.name for p in d.rglob("*.wav")) == ["tom.wav", "tom.wav"]
    design.remove(d, "tom")
    assert not [p for p in d.rglob("*") if p.is_file()]


def test_only_the_expected_program_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rec.denoise, "run", lambda *_: pytest.fail("ran it"))
    (tmp_path / "deep-filter").write_text("something else")
    with pytest.raises(rec.denoise.CannotClean, match="isn't the expected file"):
        rec.denoise.clean(tmp_path, tmp_path / "a.wav", tmp_path / "b.wav")


def test_gives_up_after_a_while():
    now = [0]
    r = rec.Recorder(lambda: now[0])
    r.listen("tom")
    r.hear(*form(wav(3)), b'{"text": "Hi"}')
    assert r.seconds() > 3
    now[0] = rec.WAIT + 1
    assert r.wanted() is None and r.seconds() == 0


def test_web_pages_cannot_start_a_recording(world):
    for path in ("/voices/listen", "/voices/clone"):
        assert post(world, path, {"name": "tom"}, "text/plain")[0] == 415
