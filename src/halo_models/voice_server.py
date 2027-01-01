"""One address for every voice: passes speech requests on to the server that has the voice, and remembers
which one is current, so apps can ask for the voice "current" and follow `halo voice`.

  POST /v1/audio/speech   {"input", "voice", "response_format": "wav"|"pcm"}   (pcm streams 24 kHz mono)
  GET  /voice             {"voice": the current one, "voices": those available now}
  POST /voice             {"voice": "lfm3-female"} makes it current, for good. "the storyteller" will do too
  GET  /voices            {"voice": the current one, "voices": [{"name", "about"}]}
  POST /voices            {"name", "description", "text" (optional)} makes a voice (about 10 s) and makes it current
  POST /v1/audio/transcriptions   passed on to the speech-to-text server
  POST /voices/listen     {"name", "replace" (optional)} keeps the speech transcribed from now on, to clone it
  POST /voices/clone      {} makes that a voice and makes it current; 409 if there isn't enough speech yet
  GET  /v1/audio/voices   GET /v1/models   GET /ready

Servers given with --service run only while the current voice needs them: changing the voice starts one and
stops the others. If a voice's server isn't running or fails, --fallback speaks instead. The silence before a
reply is cut, and times are spelled out.
usage: python -I -m halo_models.voice_server --port 8089 --backend kokoro=8085 --backend lfm3=8088
           --service lfm3=tts-lfm3 --voices DIR --state FILE --default VOICE --fallback VOICE
           --transcribe 8081 --cleaner DIR   (binds 127.0.0.1)
"""
import argparse, array, http.client, io, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .playback import Playback
from .recorder import ENOUGH, Recorder

RATE = 24000
CURRENT = "current"
# What each kind of server needs besides the text and voice. Voices get "<kind>-" in front if prefix is set.
# offline: the voices it has, for when it isn't running. For clone those are the recordings in --voices.
KINDS = {
    "kokoro": {"extra": {"model": "kokoro"}, "only": ("bf_", "bm_")},
    "lfm3": {"extra": {"model": "lfm3-audio-2b", "language": "en-gb"}, "prefix": True, "offline": ("female", "male")},
    "clone": {"extra": {"model": "qwen3-tts-clone"}},
}
QUIET = 200  # of 32767; anything louder counts as speech
KEEP = int(0.06 * RATE)  # samples kept before it, for soft first consonants
MAX_CUT = RATE  # give up looking after a second


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = ("twenty", "thirty", "forty", "fifty")
TIME = re.compile(r"(?<![\d:.,])(?:([01]?\d|2[0-3]):([0-5]\d)(?![\d:]|[.,]\d)|(1[0-2]|0?[1-9])(?=\s?[ap]\.?m\b))"
                  r"(?:\s?([ap])\.?m\b)?", re.I)


class Unavailable(Exception):
    pass


class TooShort(Exception):
    pass


def trim_start(chunks):
    """Drop the silence at the start of 16-bit audio that arrives in chunks of any size."""
    buf, looked, found = bytearray(), 0, False
    for chunk in chunks:
        if found:
            yield chunk
            continue
        buf += chunk
        samples = array.array("h", bytes(buf[looked * 2:len(buf) // 2 * 2]))
        first = next((i for i, s in enumerate(samples, looked) if abs(s) > QUIET), None)
        looked += len(samples)
        if first is None and looked < MAX_CUT:
            continue
        found = True
        yield bytes(buf[max(0, (looked if first is None else first) - KEEP) * 2:])
    if not found and buf:
        yield bytes(buf)


def number(n):
    """A number below 60 in words."""
    return ONES[n] if n < 20 else TENS[n // 10 - 2] + (f"-{ONES[n % 10]}" if n % 10 else "")


def spell_times(text):
    """Write times as words: LFM3 misreads more than half of those in digits ("4:26 PM" as "four six PM")."""
    def spell(m):
        hour, minute, half = int(m[1] or m[3]), int(m[2] or 0), m[4]
        if minute:
            said = f"{number(hour)} {'oh ' if minute < 10 else ''}{number(minute)}"
        elif half:
            said = number(hour)
        else:
            said = "midnight" if hour == 0 else f"{number(hour)} {'hundred' if hour > 12 else "o'clock"}"
        return said + (f" {half.upper()}M" if half else "")
    return TIME.sub(spell, text)


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower().replace("'s", "")))


FILLER = words("the a an my voice voices one please use to of with and in who like sounding person")


def plain(name):
    """A voice's name as it is stored."""
    return "-".join(re.findall(r"[a-z0-9]+", name.lower()))


def halo(*args):
    """Start or stop a server. Raises Unavailable with halo's own message."""
    r = subprocess.run([sys.executable, "-I", "-m", "halo_models.cli", *args], capture_output=True, text=True)
    print(r.stdout.strip(), file=sys.stderr, flush=True)
    if r.returncode:
        raise Unavailable(f"halo {' '.join(args)} failed: {r.stderr.strip()[-500:]}")


class Voices:
    def __init__(self, backends, state, default, fallback, services=None, recordings=None, halo=halo,
                 asr=None, cleaner=None):
        self.backends, self.state = backends, Path(state)  # {kind: port}
        self.default, self.fallback = default, fallback
        self.services, self.halo = services or {}, halo  # {kind: halo's name for it}, those started when needed
        self.recordings = Path(recordings) if recordings else None
        self.asr, self.recorder = asr, Recorder()  # asr: the speech-to-text server's port
        self.cleaner = Path(cleaner) if cleaner else None  # folder with DeepFilterNet
        self._switching = threading.Lock()
        self._known, self._lock = {}, threading.Lock()  # {voice: (kind, the server's own name for it)}

    def _loaded(self, kind):
        """The voices a server has, or None if it isn't running."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.backends[kind]}/v1/audio/voices", timeout=2) as r:
                return json.load(r)["voices"]
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            return None

    def _startable(self, kind):
        """The voices a server would have if it were started now."""
        if kind not in self.services:
            return []
        if kind == "clone" and self.recordings:
            return sorted(f.stem for f in self.recordings.glob("*.wav") if f.with_suffix(".txt").is_file())
        return list(KINDS[kind].get("offline", ()))

    def available(self):
        """Every voice that can be made current, whether or not its server is running."""
        known = {}
        for kind in self.backends:
            names = self._startable(kind)
            if not (kind == "clone" and kind in self.services and self.recordings):
                names = dict.fromkeys([*(self._loaded(kind) or []), *names])
            # else only the recordings count: a running server still has the voices deleted since it started.
            opts = KINDS[kind]
            for name in names:
                if name.startswith(opts.get("only", "")):
                    known.setdefault(f"{kind}-{name}" if opts.get("prefix") else name, (kind, name))
        with self._lock:
            self._known = known
        return list(known)

    def current(self):
        try:
            return self.state.read_text().strip() or self.default
        except OSError:
            return self.default

    def about(self, voice):
        """What the voice is like, in words."""
        kind, name = self._known.get(voice, (None, voice))
        if kind == "kokoro":
            return f"{name[3:].title()}, a British {'woman' if name[1] == 'f' else 'man'} (Kokoro)"
        if kind == "lfm3":
            who = "woman" if name == "female" else "man"
            return f"A British {who} (LFM3)" + (", the standard voice" if voice == self.default else "")
        if kind == "clone" and self.recordings:
            try:
                return json.loads((self.recordings / f"{name}.json").read_text())["description"]
            except (OSError, ValueError, KeyError):
                return "A recording of a real person"
        return ""

    def find(self, wanted):
        """The voice somebody means: its name, or words that only fit one voice's name, or else its description."""
        voices = self.available()
        if wanted in voices:
            return wanted
        for v in voices:  # "my voice" is all filler, but may be a name
            if words(v.replace("_", " ")) == words(wanted) - {"the"}:
                return v
        w = words(wanted) - FILLER
        fits = []
        if w:
            for text in (lambda v: v, lambda v: f"{v} {self.about(v)}"):
                fits = [v for v in voices if w <= words(text(v).replace("_", " "))]
                exact = [v for v in fits if w == words(v.replace("_", " ")) - FILLER]
                if len(exact or fits) == 1:
                    return (exact or fits)[0]
                if fits:
                    break
        listed = "; ".join(f"{v}: {self.about(v)}" for v in fits or voices)
        raise Unavailable(f"{'several voices fit' if fits else 'no voice'} {wanted!r}. Available: {listed or 'none'}")

    def make(self, name, description, text=None):
        """Record a voice from its description and make it current."""
        name = plain(name)
        if not name or not description.strip():
            raise Unavailable("a voice needs a name and a description")
        if name in self.available():
            raise Unavailable(f"there is already a voice {name!r} ({self.about(name)}). Change to it, or use another name")
        self.halo("voice", *([f"--text={text}"] if text else []), "--", "create", name, description)
        self.set_current(name)
        return name

    def listen(self, name, replace=False):
        """Get ready to clone whoever speaks next."""
        name = plain(name)
        if not name or name in ("create", "remove", CURRENT):
            raise Unavailable("the voice needs a name")
        if not self.recordings or not self.asr:
            raise Unavailable("this server can't record voices")
        if name in self.available():
            try:
                ours = json.loads((self.recordings / f"{name}.json").read_text()).get("recorded")
            except (OSError, ValueError, AttributeError):
                ours = False
            if not ours:
                raise Unavailable(f"there is already a voice {name!r} ({self.about(name)}), which can't be replaced. "
                                  "Use another name")
            if not replace:
                raise Unavailable(f"there is already a recording {name!r}. Use another name, or replace it")
        self.recorder.listen(name)
        return name

    def clone(self):
        """Make a voice of what was said since listen(), and make it current."""
        name, seconds = self.recorder.wanted(), self.recorder.seconds()
        if not name:
            raise Unavailable("no recording was started, or it took too long")
        if seconds < ENOUGH:
            raise TooShort(f"only {seconds:.0f} seconds of speech so far; {ENOUGH:.0f} are needed")
        self.recorder.save(self.recordings, f"The cloned voice of a real person, recorded on {time.strftime('%-d %B %Y')}",
                           self.cleaner)
        self.set_current(name, reload=True)
        return name

    def transcribe(self, content_type, body):
        """The speech-to-text server's (status, content type, answer)."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.asr}/v1/audio/transcriptions", body,
                                     {"Content-Type": content_type})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                status, kind, reply = r.status, r.headers.get("Content-Type", "application/json"), r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get("Content-Type", "application/json"), e.read()
        self.recorder.hear(content_type, body, reply)
        return status, kind, reply

    def prepare(self, voice, reload=False):
        """Have the voice's server running with the voice loaded. reload: its recording may have changed."""
        kind, name = self._known[voice]
        if kind in self.services:
            loaded = self._loaded(kind)
            if loaded is None:
                self.halo("up", self.services[kind])
            elif reload or name not in loaded:  # recorded since it started
                self.halo("restart", self.services[kind])

    def stop_others(self, voice):
        for kind, service in self.services.items():
            if kind != self._known[voice][0] and self._loaded(kind) is not None:
                self.halo("down", service)

    def start(self):
        """After a start of this server: get the current voice ready."""
        with self._switching:
            voice = self.current()
            try:
                if voice in self.available():
                    self.prepare(voice)
                    self.stop_others(voice)
            except Unavailable as e:
                print(e, file=sys.stderr, flush=True)

    def set_current(self, voice, reload=False):
        with self._switching:
            voices = self.available()
            if voice not in voices:
                raise Unavailable(f"no voice {voice!r}; available: {', '.join(voices) or 'none'}")
            self.prepare(voice, reload)
            self._save(voice)
            self.stop_others(voice)

    def _save(self, voice):
        self.state.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state.with_name(self.state.name + ".new")
        tmp.write_text(voice + "\n")
        os.replace(tmp, self.state)

    def _request(self, voice, text):
        if voice not in self._known:
            self.available()
        if voice not in self._known:
            raise Unavailable(f"voice {voice!r} is not available")
        kind, name = self._known[voice]
        body = {**KINDS[kind]["extra"], "input": spell_times(text), "voice": name, "response_format": "pcm"}
        return urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{self.backends[kind]}/v1/audio/speech", json.dumps(body).encode(),
            {"Content-Type": "application/json"}), timeout=20)

    def open(self, voice, text):
        """The server's response, from the fallback voice if the wanted one fails."""
        if voice in (None, "", CURRENT):
            voice = self.current()
        error = None
        for v in dict.fromkeys([voice, self.fallback]):
            try:
                return self._request(v, text)
            except (Unavailable, OSError, http.client.HTTPException) as e:
                error = e
                print(f"{v}: {e}", file=sys.stderr, flush=True)
        raise Unavailable(str(error))


class Handler(BaseHTTPRequestHandler):
    voices: Voices
    playback: Playback

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/ready", "/health"):
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "voices", "object": "model"}]})
        if self.path == "/v1/audio/voices":
            return self._json(200, {"voices": [CURRENT, *self.voices.available()]})
        if self.path == "/voice":
            return self._json(200, {"voice": self.voices.current(), "voices": self.voices.available()})
        if self.path == "/voices":
            names = self.voices.available()
            return self._json(200, {"voice": self.voices.current(),
                                    "voices": [{"name": v, "about": self.voices.about(v)} for v in names]})
        self._json(404, {"error": "not found"})

    def _transcribe(self):
        if not self.voices.asr:
            return self._json(404, {"error": "not found"})
        if "Content-Length" not in self.headers:
            return self._json(411, {"error": "send Content-Length"})
        try:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            status, kind, reply = self.voices.transcribe(self.headers.get("Content-Type", ""), body)
        except (OSError, ValueError, http.client.HTTPException) as e:
            return self._json(502, {"error": f"speech-to-text isn't answering: {e}"})
        self.send_response(status); self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(reply))); self.end_headers(); self.wfile.write(reply)

    def do_POST(self):
        if self.path == "/v1/audio/transcriptions":
            return self._transcribe()
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path in ("/voice", "/voices", "/voices/listen", "/voices/clone"):
                # Browsers ask first before sending this type to another site, and get no permission. So a web page
                # can't change or make voices.
                if self.headers.get_content_type() != "application/json":
                    return self._json(415, {"error": "send Content-Type: application/json"})
                if self.path == "/voices/listen":
                    return self._json(200, {"name": self.voices.listen(req["name"], req.get("replace") is True)})
                if self.path == "/voices/clone":
                    voice = self.voices.clone()
                elif self.path == "/voice":
                    voice = self.voices.find(req["voice"])
                    self.voices.set_current(voice)
                else:
                    voice = self.voices.make(req["name"], req["description"], req.get("text"))
                return self._json(200, {"voice": voice, "about": self.voices.about(voice)})
            if self.path != "/v1/audio/speech":
                return self._json(404, {"error": "not found"})
            text, voice, fmt = req["input"], req.get("voice"), req.get("response_format", "wav")
            if fmt not in ("wav", "pcm"):
                raise ValueError("response_format must be wav or pcm")
        except Unavailable as e:
            return self._json(404, {"error": str(e)})
        except TooShort as e:
            return self._json(409, {"error": str(e)})
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self._json(400, {"error": f"bad request: {e!r}"})
        try:
            upstream = self.voices.open(voice, text)
        except Unavailable as e:
            return self._json(502, {"error": str(e)})
        with upstream:  # closed early if the listener goes away, which stops the generation
            audio = iter(lambda: upstream.read1(65536), b"")
            # Between the sentences of a reply that silence is the pause, so keep it.
            if not self.playback.playing():
                audio = trim_start(audio)
            if fmt == "wav":
                return self._wav(b"".join(audio))
            self.send_response(200)
            self.send_header("Content-Type", f"audio/L16; rate={RATE}; channels=1")
            self.end_headers()
            for chunk in audio:
                self.wfile.write(chunk); self.wfile.flush()
                self.playback.add(len(chunk) / 2 / RATE)

    def _wav(self, pcm):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
        body = buf.getvalue()
        self.send_response(200); self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, fmt, *args):
        if self.command == "POST":
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))


def make_server(port, voices):
    handler = type("VoiceHandler", (Handler,), {"voices": voices, "playback": Playback()})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main():
    p = argparse.ArgumentParser(description="One address for every voice")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--backend", action="append", required=True, metavar="KIND=PORT", help=", ".join(KINDS))
    p.add_argument("--service", action="append", default=[], metavar="KIND=NAME",
                   help="halo service to run only while the current voice needs it")
    p.add_argument("--voices", help="folder of recordings for cloned voices")
    p.add_argument("--transcribe", type=int, metavar="PORT", help="speech-to-text server, for cloning by talking")
    p.add_argument("--cleaner", metavar="DIR", help="folder with DeepFilterNet, to take the noise out of recordings")
    p.add_argument("--state", required=True, help="file that remembers the current voice")
    p.add_argument("--default", required=True, help="the current voice until one is chosen")
    p.add_argument("--fallback", required=True, help="speaks when the wanted voice can't")
    a = p.parse_args()
    backends = {}
    for b in a.backend:
        kind, _, port = b.partition("=")
        if kind not in KINDS or not port.isdigit():
            p.error(f"--backend {b}: expected KIND=PORT with KIND one of {', '.join(KINDS)}")
        backends[kind] = int(port)
    services = dict(s.split("=", 1) for s in a.service)
    voices = Voices(backends, a.state, a.default, a.fallback, services, a.voices, asr=a.transcribe, cleaner=a.cleaner)
    threading.Thread(target=voices.start, daemon=True).start()
    print(f"Voices on http://127.0.0.1:{a.port}, current: {voices.current()}", flush=True)
    make_server(a.port, voices).serve_forever()


if __name__ == "__main__":
    main()
