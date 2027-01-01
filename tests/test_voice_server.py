import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from halo_models import cli, voice_server as vs

SPEECH = b"\x00\x40" * 2400  # loud, 0.1 s
SILENCE = bytes(2 * 6000)  # 0.25 s


def backend(names):
    """A speech server that starts with silence, in chunks of odd sizes. Returns (server, requests seen)."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"voices": names}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(500 if seen[-1]["input"] == "fail" else 200); self.end_headers()
            audio = SILENCE + SPEECH
            for i in range(0, len(audio), 1001):
                self.wfile.write(audio[i:i + 1001]); self.wfile.flush()

        def log_message(self, *_): pass

    return serve(ThreadingHTTPServer(("127.0.0.1", 0), H)), seen


def serve(server):
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server


@pytest.fixture
def world(tmp_path):
    kokoro, kseen = backend(["af_heart", "bm_daniel"])
    lfm3, lseen = backend(["female", "male"])
    voices = vs.Voices({"kokoro": kokoro.server_port, "lfm3": lfm3.server_port}, tmp_path / "s/voice.txt",
                       "lfm3-female", "bm_daniel")
    server = serve(vs.make_server(0, voices))
    server.voices, server.kseen, server.lseen, server.lfm3 = voices, kseen, lseen, lfm3
    yield server
    for s in (server, kokoro, lfm3):
        s.shutdown(); s.server_close()


def call(server, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def test_lists_voices_and_defaults(world):
    assert json.loads(call(world, "/voice")) == {
        "voice": "lfm3-female", "voices": ["bm_daniel", "lfm3-female", "lfm3-male"]}


def test_current_voice_follows_the_setting(world):
    speak = lambda voice: call(world, "/v1/audio/speech", {"input": "Hi.", "voice": voice, "response_format": "pcm"})
    speak("current")
    assert world.lseen[-1] == {"model": "lfm3-audio-2b", "language": "en-gb", "input": "Hi.", "voice": "female",
                               "response_format": "pcm"}
    call(world, "/voice", {"voice": "lfm3-male"})
    speak("current")
    assert world.lseen[-1]["voice"] == "male"
    assert world.voices.state.read_text() == "lfm3-male\n"
    speak("bm_daniel")  # a voice asked for by name doesn't depend on it
    assert world.kseen[-1]["voice"] == "bm_daniel"


def test_unknown_voice_is_refused_and_changes_nothing(world):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(world, "/voice", {"voice": "nope"})
    assert e.value.code == 404 and "lfm3-male" in e.value.read().decode()
    assert world.voices.current() == "lfm3-female"


@pytest.mark.parametrize("body", [{}, [], {"input": "x", "response_format": "mp3"}])
def test_bad_requests(world, body):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(world, "/v1/audio/speech", body)
    assert e.value.code == 400


def test_fallback_when_the_server_fails_or_is_gone(world):
    call(world, "/v1/audio/speech", {"input": "Hi.", "voice": "current"})
    assert not world.kseen
    world.lfm3.shutdown(); world.lfm3.server_close()
    assert len(call(world, "/v1/audio/speech", {"input": "Hi.", "voice": "current", "response_format": "pcm"}))
    assert world.kseen[-1]["voice"] == "bm_daniel"
    with pytest.raises(urllib.error.HTTPError) as e:
        call(world, "/v1/audio/speech", {"input": "fail", "voice": "current"})
    assert e.value.code == 502


def test_silence_is_cut_only_before_a_reply(world):
    speak = lambda: call(world, "/v1/audio/speech", {"input": "Hi.", "response_format": "pcm"})
    assert speak() == bytes(vs.KEEP * 2) + SPEECH
    assert speak() == SILENCE + SPEECH  # the first is still playing


@pytest.mark.parametrize("text, said", [
    ("4:26 PM", "four twenty-six PM"),
    ("It's 04:06 a.m. now", "It's four oh six AM. now"),
    ("Open 7am to 12:30pm.", "Open seven AM to twelve thirty PM."),
    ("At 4:00 PM, or 4:00.", "At four PM, or four o'clock."),
    ("16:00, 17:45 and 00:00", "sixteen hundred, seventeen forty-five and midnight"),
    ("I am 7. Lap 1:02:03, 25:10, 4:5, 3.5 and 10:30.5", "I am 7. Lap 1:02:03, 25:10, 4:5, 3.5 and 10:30.5"),
])
def test_times_are_spelled_out(text, said):
    assert vs.spell_times(text) == said


def test_voices_get_times_in_words(world):
    call(world, "/v1/audio/speech", {"input": "4:25 PM", "voice": "current"})
    assert world.lseen[-1]["input"] == "four twenty-five PM"


def test_trim_start():
    trim = lambda *chunks: b"".join(vs.trim_start(chunks))
    assert trim(SPEECH) == SPEECH
    assert trim(b"") == b""
    assert trim(bytes(100)) == bytes(100)  # nothing but silence stays as it is
    assert len(trim(bytes(vs.MAX_CUT * 2), bytes(1000))) == vs.KEEP * 2 + 1000  # stops looking


def test_halo_voice(world, monkeypatch, capsys, tmp_path):
    conf = tmp_path / "models.toml"
    conf.write_text(f'[services.voices]\ndescription="v"\ndevice="cpu"\nport={world.server_port}\n'
                    'health="/ready"\ncommand=["x"]\n')
    halo = lambda *a: cli.main(["--config", str(conf), *a])
    assert halo("voice", "lfm3-male") == 0
    assert halo("voice") == 0
    assert "* lfm3-male" in capsys.readouterr().out
    assert halo("voice", "nope") == 2
    assert "Available: bm_daniel" in capsys.readouterr().err
    assert halo("_names", "voices") == 0
    assert "lfm3-female:" in capsys.readouterr().out


# --- servers that run only when needed ---

class Halo:
    """Stands in for `halo up/down/restart`: the "running" servers are the keys of `ports`."""

    def __init__(self, voices_of):
        self.calls, self.voices_of, self.running = [], voices_of, {}

    def __call__(self, action, service, *more):
        self.calls.append((action, service, *more))
        if action in ("down", "restart"):
            del self.running[service]
        if action in ("up", "restart"):
            self.running[service] = self.voices_of[service]()


@pytest.fixture
def managed(tmp_path, monkeypatch):
    rec = tmp_path / "voices"
    rec.mkdir()
    add = lambda n: [(rec / f"{n}{x}").write_text("x") for x in (".wav", ".txt")]
    add("farmer")
    (rec / "no-transcript.wav").write_text("x")
    halo = Halo({"tts-lfm3": lambda: ["female", "male"], "tts-clone": lambda: sorted(p.stem for p in rec.glob("*.txt"))})
    names = {"lfm3": "tts-lfm3", "clone": "tts-clone"}
    v = vs.Voices({"kokoro": 1, "lfm3": 2, "clone": 3}, tmp_path / "current", "lfm3-female", "bm_daniel", names, rec, halo)
    monkeypatch.setattr(v, "_loaded", lambda kind: ["bm_daniel"] if kind == "kokoro" else halo.running.get(names[kind]))
    v.halo_calls, v.add = halo.calls, add
    return v


def test_only_the_current_voices_server_runs(managed):
    v = managed
    assert v.available() == ["bm_daniel", "lfm3-female", "lfm3-male", "farmer"]
    v.start()
    assert v.halo_calls == [("up", "tts-lfm3")]
    v.set_current("lfm3-male")  # same server
    assert len(v.halo_calls) == 1
    v.set_current("farmer")
    assert v.halo_calls[1:] == [("up", "tts-clone"), ("down", "tts-lfm3")]
    v.add("storyteller")  # recorded while the server runs
    v.set_current("storyteller")
    assert v.halo_calls[3:] == [("restart", "tts-clone")]
    v.set_current("bm_daniel")
    assert v.halo_calls[4:] == [("down", "tts-clone")]


def test_a_deleted_voice_is_gone_while_its_server_runs(managed):
    v = managed
    v.add("captain")
    v.set_current("captain")
    v.set_current("farmer")
    for f in v.recordings.glob("captain.*"):
        f.unlink()
    assert "captain" in v._loaded("clone")
    assert "captain" not in v.available()
    with pytest.raises(vs.Unavailable, match="no voice 'captain'"):
        v.set_current("captain")


def test_voice_stays_when_its_server_wont_start(managed):
    def broken(*_):
        raise vs.Unavailable("halo up tts-clone failed")
    managed.halo = broken
    with pytest.raises(vs.Unavailable):
        managed.set_current("farmer")
    assert managed.current() == "lfm3-female"


@pytest.mark.parametrize("said, voice", [
    ("farmer", "farmer"), ("the Farmer voice", "farmer"), ("Daniel", "bm_daniel"), ("LFM3 male", "lfm3-male"),
    ("the gruff one", "farmer"), ("Yorkshire", "farmer"), ("sea captain", "captain"), ("captain", "captain"),
    ("the standard voice", "lfm3-female"), ("my voice", "my-voice"),
])
def test_find_what_somebody_means(managed, said, voice):
    v = managed
    v.add("my-voice")
    for name, d in (("farmer", "A gruff Yorkshire farmer."), ("captain", "An old sea captain."),
                    ("captain-two", "Another captain.")):
        v.add(name)
        (v.recordings / f"{name}.json").write_text(json.dumps({"description": d}))
    assert v.find(said) == voice


@pytest.mark.parametrize("said, message", [
    ("pirate", "no voice 'pirate'. Available: bm_daniel: Daniel, a British man"), ("British", "several voices fit"),
    ("", "no voice"), ("the voice", "no voice")])
def test_find_explains_what_there_is(managed, said, message):
    with pytest.raises(vs.Unavailable, match=message):
        managed.find(said)


def test_make_a_voice(managed):
    v = managed
    real = v.halo
    v.halo = lambda *a: (managed.add("sea-captain"), real.calls.append(a)) if a[0] == "voice" else real(*a)
    assert v.make("Sea Captain!", "--replace an old one", "Ahoy") == "sea-captain"
    assert v.halo_calls == [("voice", "--text=Ahoy", "--", "create", "sea-captain", "--replace an old one"),
                            ("up", "tts-clone")]
    assert v.current() == "sea-captain"
    with pytest.raises(vs.Unavailable, match="already a voice 'sea-captain'"):
        v.make("sea captain", "another")
    for name, description in (("--", "x"), ("x", " ")):
        with pytest.raises(vs.Unavailable, match="needs a name"):
            v.make(name, description)


def test_halo_accepts_what_make_sends(monkeypatch):
    got = []
    monkeypatch.setattr(cli, "create_voice", lambda cfg, *a: got.append(a) or 0)
    assert cli.main(["voice", "--text=Ahoy", "--", "create", "x", "--replace me"]) == 0
    assert got == [("x", "--replace me", False, "Ahoy")]


def test_web_pages_cannot_change_the_voice(world):
    for path in ("/voice", "/voices"):
        req = urllib.request.Request(f"http://127.0.0.1:{world.server_port}{path}", b'{"voice": "bm_daniel"}',
                                     {"Content-Type": "text/plain"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 415
    assert world.voices.current() == "lfm3-female"
