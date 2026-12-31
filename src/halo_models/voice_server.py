"""One address for every voice: passes speech requests on to the server that has the voice, and remembers
which one is current, so apps can ask for the voice "current" and follow `halo voice`.

  POST /v1/audio/speech   {"input", "voice", "response_format": "wav"|"pcm"}   (pcm streams 24 kHz mono)
  GET  /voice             {"voice": the current one, "voices": those available now}
  POST /voice             {"voice": "lfm3-female"} makes it current, for good
  GET  /v1/audio/voices   GET /v1/models   GET /ready

If a voice's server isn't running or fails, --fallback speaks instead. The silence before a reply is cut.
usage: python -I -m halo_models.voice_server --port 8089 --backend kokoro=8085 --backend lfm3=8088
           --state FILE --default VOICE --fallback VOICE   (binds 127.0.0.1)
"""
import argparse, array, http.client, io, json, os, sys, threading, time, urllib.request, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .playback import Playback

RATE = 24000
CURRENT = "current"
# What each kind of server needs besides the text and voice. Voices get "<kind>-" in front if prefix is set.
KINDS = {
    "kokoro": {"extra": {"model": "kokoro"}, "only": ("bf_", "bm_")},
    "lfm3": {"extra": {"model": "lfm3-audio-2b", "language": "en-gb"}, "prefix": True},
    "clone": {"extra": {"model": "qwen3-tts-clone"}},
}
QUIET = 200  # of 32767; anything louder counts as speech
KEEP = int(0.06 * RATE)  # samples kept before it, for soft first consonants
MAX_CUT = RATE  # give up looking after a second


class Unavailable(Exception):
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


class Voices:
    def __init__(self, backends, state, default, fallback):
        self.backends, self.state = backends, Path(state)  # {kind: port}
        self.default, self.fallback = default, fallback
        self._known, self._lock = {}, threading.Lock()  # {voice: (kind, the server's own name for it)}

    def available(self):
        """Ask every server for its voices; the ones not running are left out."""
        known = {}
        for kind, port in self.backends.items():
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/audio/voices", timeout=2) as r:
                    names = json.load(r)["voices"]
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                continue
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

    def set_current(self, voice):
        voices = self.available()
        if voice not in voices:
            raise Unavailable(f"no voice {voice!r}; available: {', '.join(voices) or 'none'}")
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
        body = {**KINDS[kind]["extra"], "input": text, "voice": name, "response_format": "pcm"}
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
        self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path == "/voice":
                self.voices.set_current(req["voice"])
                return self._json(200, {"voice": req["voice"]})
            if self.path != "/v1/audio/speech":
                return self._json(404, {"error": "not found"})
            text, voice, fmt = req["input"], req.get("voice"), req.get("response_format", "wav")
            if fmt not in ("wav", "pcm"):
                raise ValueError("response_format must be wav or pcm")
        except Unavailable as e:
            return self._json(404, {"error": str(e)})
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
    voices = Voices(backends, a.state, a.default, a.fallback)
    print(f"Voices on http://127.0.0.1:{a.port}, current: {voices.current()}", flush=True)
    make_server(a.port, voices).serve_forever()


if __name__ == "__main__":
    main()
