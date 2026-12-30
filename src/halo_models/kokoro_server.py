"""Minimal OpenAI-style text-to-speech server for Kokoro-82M (kokoro-onnx, CPU).

  POST /v1/audio/speech   {"input", "voice", "response_format": "wav"|"pcm", "speed"}
                          pcm streams 16-bit 24 kHz mono, one sentence at a time.
  GET  /v1/audio/voices   GET /v1/models   GET /ready

British voices (bf_*, bm_*) use espeak-ng's British English (en-gb) pronunciation; the rest en-us.
usage: python -I -m halo_models.kokoro_server --port 8085 --model-dir DIR   (binds 127.0.0.1)
DIR holds kokoro-v1.0.onnx and voices-v1.0.bin (github.com/thewh1teagle/kokoro-onnx releases,
model-files-v1.0). KOKORO_THREADS sets CPU threads (default 8).
KOKORO_SPLIT_VOICES (comma-separated) lists voices that start a long first sentence with its first clause.
"""
import argparse, io, json, os, re, sys, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

# ONNX Runtime defaults to every core with spinning idle threads: ~30 cores busy while speaking.
# 8 threads without spinning is as fast (~10x real time) with ~5 cores busy. KOKORO_THREADS overrides.
MODEL = None
VOICES: list = []


def load_model(model_dir):
    global MODEL, VOICES
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("KOKORO_THREADS", "8"))
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(os.path.join(model_dir, "kokoro-v1.0.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    MODEL = Kokoro.from_session(session, os.path.join(model_dir, "voices-v1.0.bin"))
    VOICES = sorted(MODEL.get_voices())


# Split after . ! ? (optionally followed by a closing quote or bracket) when whitespace follows,
# so "4.5" and "e.g.x" stay intact.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'\u2019)\]])\s+")


def split_sentences(text):
    return [p.strip() for p in _SENTENCE_END.split(text) if p.strip()]


# Kokoro generates a whole piece of text before any of it can play, so a long first sentence means a long
# wait. Speaking its first clause separately halves that, but the join suits some voices better than others
# (docs/notes.md), so only the voices in KOKORO_SPLIT_VOICES do it.
SPLIT_VOICES = {v.strip() for v in os.environ.get("KOKORO_SPLIT_VOICES", "").split(",") if v.strip()}
SPLIT_MIN_SENTENCE = 60  # characters
SPLIT_MIN_CLAUSE = 20
SENTENCE_PAUSE = 0.25  # seconds
CLAUSE_PAUSE = 0.1  # on top of the silence Kokoro leaves around each piece
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+|(?<=\s[\u2013\u2014-])\s+")


def split_first_clause(sentence):
    """[first clause, rest], or [sentence] if it's short or has no good place to split."""
    if len(sentence) >= SPLIT_MIN_SENTENCE:
        for m in _CLAUSE_END.finditer(sentence):
            head, tail = sentence[:m.start()], sentence[m.end():]
            # The first clause has to last until the rest is ready, even with the CPU and memory busy.
            if len(head) >= max(SPLIT_MIN_CLAUSE, len(tail) / 3) and len(tail) >= SPLIT_MIN_CLAUSE:
                return [head, tail]
    return [sentence]


def pieces(text, voice, starts_reply):
    """What to generate in turn, as (seconds of pause before it, text)."""
    out = [(SENTENCE_PAUSE if i else 0, s) for i, s in enumerate(split_sentences(text))]
    if out and starts_reply and voice in SPLIT_VOICES:
        head, *rest = split_first_clause(out[0][1])
        out[:1] = [(0, head), *((CLAUSE_PAUSE, r) for r in rest)]
    return out


class Playback:
    """Estimates when the streamed audio stops playing. The speech bridge sends each sentence of a reply
    as its own request, and only the first one keeps anybody waiting."""

    def __init__(self):
        self._ends, self._lock = 0.0, threading.Lock()

    def playing(self):
        with self._lock:
            return time.monotonic() < self._ends

    def add(self, seconds):
        with self._lock:
            self._ends = max(self._ends, time.monotonic()) + seconds


PLAYBACK = Playback()


def lang_for(voice):
    return "en-gb" if voice[:2] in ("bf", "bm") else "en-us"


def pcm16(samples):
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/ready", "/health"):
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "kokoro", "object": "model"}]})
        if self.path == "/v1/audio/voices":
            return self._json(200, {"voices": VOICES})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            return self._json(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text, voice = req["input"], req.get("voice", "bm_george")
            speed, fmt = float(req.get("speed", 1.0)), req.get("response_format", "wav")
            if voice not in VOICES:
                return self._json(400, {"error": f"unknown voice {voice!r}"})
        except Exception as e:
            return self._json(400, {"error": f"bad request: {e}"})
        lang = lang_for(voice)
        if fmt == "pcm":
            self.send_response(200)
            self.send_header("Content-Type", "audio/L16; rate=24000; channels=1")
            self.end_headers()

            # One sentence at a time, so playback starts after the first sentence rather than after
            # the whole text (kokoro-onnx's own streaming only splits at ~510 phonemes).
            for pause, piece in pieces(text, voice, starts_reply=not PLAYBACK.playing()):
                samples, sr = MODEL.create(piece, voice=voice, speed=speed, lang=lang)
                samples = np.concatenate([np.zeros(int(pause * sr), dtype=np.float32), samples])
                self.wfile.write(pcm16(samples)); self.wfile.flush()
                PLAYBACK.add(len(samples) / sr)
            return
        samples, sr = MODEL.create(text, voice=voice, speed=speed, lang=lang)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm16(samples))
        body = buf.getvalue()
        self.send_response(200); self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))


def main():
    p = argparse.ArgumentParser(description="Kokoro-82M text-to-speech server")
    p.add_argument("--port", type=int, default=8085)
    p.add_argument("--model-dir", required=True)
    a = p.parse_args()
    port = a.port
    load_model(a.model_dir)
    print(f"Kokoro TTS on http://127.0.0.1:{port} ({len(VOICES)} voices)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
