import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from halo_models import kokoro_server as ks

LONG = "I couldn't find that album on Spotify, so I'm playing the band's most popular songs instead."
HEAD, TAIL = LONG.split(", ", 1)
HEAD += ","


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(ks, "SPLIT_VOICES", {"bm_daniel"})
    monkeypatch.setattr(ks, "PLAYBACK", ks.Playback())


def test_long_sentence_splits_at_a_clause():
    assert ks.split_first_clause(LONG) == [HEAD, TAIL]
    dash = "The next train to Glasgow is at nine \u2014 it leaves from platform twelve tonight."
    assert ks.split_first_clause(dash) == [dash[:38], dash[39:]]


@pytest.mark.parametrize("sentence", [
    "It's half past seven, and it's raining.",  # short
    "The nearest pharmacy that is still open this evening is on Leith Walk near the theatre.",  # no comma
    "Sure, the nearest pharmacy that is still open this evening is on Leith Walk.",  # clause too short
    "The population of the city of Edinburgh is about 514,990 according to the last census.",  # in a number
    "The nearest pharmacy still open this evening is on Leith Walk, I think.",  # too little left
    "Here is what I found today, " + "and this goes on for a very long time " * 4,  # would run dry
])
def test_other_sentences_stay_whole(sentence):
    assert ks.split_first_clause(sentence) == [sentence]


def test_only_the_first_sentence_of_a_reply_splits():
    text = f"{LONG} {LONG}"
    assert ks.pieces(text, "bm_daniel", True) == [(0, HEAD), (ks.CLAUSE_PAUSE, TAIL), (ks.SENTENCE_PAUSE, LONG)]
    assert ks.pieces(text, "bm_daniel", False) == [(0, LONG), (ks.SENTENCE_PAUSE, LONG)]
    assert ks.pieces(text, "bm_george", True) == [(0, LONG), (ks.SENTENCE_PAUSE, LONG)]
    assert ks.pieces(" ", "bm_daniel", True) == []


def test_playback_estimate(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(ks.time, "monotonic", lambda: now[0])
    p = ks.Playback()
    assert not p.playing()
    p.add(2); p.add(3)
    now[0] = 104.9
    assert p.playing()
    now[0] = 105.1
    assert not p.playing()


def test_requests(monkeypatch):
    """A second sentence sent while the first still plays stays whole, and so does a WAV request."""
    made = []

    class Model:
        def create(self, text, **_):
            made.append(text)
            return np.zeros(24000 * 5, dtype=np.float32), 24000

    monkeypatch.setattr(ks, "MODEL", Model())
    monkeypatch.setattr(ks, "VOICES", ["bm_daniel"])
    monkeypatch.setattr(ks.Handler, "log_message", lambda *_: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ks.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def speak(fmt):
        body = json.dumps({"input": LONG, "voice": "bm_daniel", "response_format": fmt}).encode()
        return urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/v1/audio/speech", body).read()

    try:
        assert speak("wav")[:4] == b"RIFF"
        assert made == [LONG]
        assert len(speak("pcm")) == int((10 + ks.CLAUSE_PAUSE) * 24000) * 2
        speak("pcm")
        assert made == [LONG, HEAD, TAIL, LONG]
    finally:
        server.shutdown()
        server.server_close()
