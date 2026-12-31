import io
import json
import wave

import pytest

from halo_models import design
from halo_models.config import ConfigError


def wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(bytes(200))
    return buf.getvalue()


@pytest.fixture
def studio(monkeypatch):
    """Fake servers. `heard` is what speech-to-text makes of each take."""
    heard, seeds = [], []
    monkeypatch.setattr(design, "record", lambda port, desc, text, seed: seeds.append(seed) or wav())
    monkeypatch.setattr(design, "transcribe", lambda port, audio: heard.pop(0))
    return heard, seeds


def test_create_writes_what_tts_clone_reads(studio, tmp_path):
    studio[0].append(design.TEXT.replace("Good evening.", "good evening"))
    path = design.create(tmp_path / "v", "farmer", "A gruff farmer", 1, 2)
    assert path == tmp_path / "v/farmer.wav" and path.read_bytes() == wav()
    assert (tmp_path / "v/farmer.txt").read_text().strip() == design.TEXT
    assert json.loads((tmp_path / "v/farmer.json").read_text()) == {"description": "A gruff farmer", "seed": studio[1][0]}


def test_create_retries_a_take_with_extra_words(studio, tmp_path):
    studio[0].extend([design.TEXT + " " + design.TEXT, design.TEXT])
    design.create(tmp_path, "farmer", "x", 1, 2)
    assert len(studio[1]) == 2


def test_create_gives_up_and_leaves_nothing(studio, tmp_path):
    studio[0].extend(["nonsense"] * design.TAKES)
    with pytest.raises(ConfigError, match="no take"):
        design.create(tmp_path, "farmer", "x", 1, 2)
    assert not list(tmp_path.iterdir())


def test_create_without_speech_to_text(studio, tmp_path):
    studio[0].append(None)
    assert design.create(tmp_path, "farmer", "x", 1, 2).exists()


DIALECT = ("Ey up, love. There's nowt wrong with a bit of mud, is there? I were up at five this morning, seeing to the "
           "sheep, and it were chucking it down. Any road, I'll put the kettle on, and we'll have us a proper brew.")


def test_text_of_your_own(studio, tmp_path):
    # What speech-to-text really made of two takes, then one that repeats a sentence.
    for heard in (DIALECT.replace("Ey up", "Hey, up").replace("nowt", "nout"),
                  DIALECT.replace("Ey up,", "I up").replace("nowt", "nought")):
        assert design.says_it(DIALECT, heard)
    assert not design.says_it(DIALECT, DIALECT + " And we'll have us a proper brew.")
    assert not design.says_it(DIALECT, DIALECT[:120])
    assert not design.says_it(DIALECT, design.TEXT)
    # Strong Glaswegian: three real takes that comparing whole words had refused.
    cabbie = ("Away ye go, will ye? I've been on this shift, nae bother, since five in the mornin', and the meter's still no "
              "calibrated. Traffic on Sauchiehall Street wis pure murder. So dinnae blame me if we're late, awright.")
    for heard in (
        "Way go we, eh? I've been on this shift, neighbor, since fiver in the mornin', and the meter's still no "
        "calibrator. Traffic on Southie Hall Street was pure murder. So den I blame me if we're late. All right.",
        "Away ye go, will ye? I've been on this shift, nay, bother, since five in the morning, and the meter's still no "
        "calibrated. Traffic on Southie Hall Street was pure murder. So dinna blame me if we're late. All right.",
        "Away ye go, will ye? I've been on this shift, nay bother, since fiver in the mornin', and the meters still no "
        "calibratit. Traffic on Southie Hall Street was pure murder. So dinner, blame me if we're late. All right."):
        assert design.says_it(cabbie, heard)
        assert not design.says_it(cabbie, heard + " So dinna blame me if we're late.")
    studio[0].append(DIALECT)
    design.create(tmp_path, "farmer", "x", 1, 2, DIALECT)
    assert (tmp_path / "farmer.txt").read_text() == DIALECT + "\n"


@pytest.mark.parametrize("text", ["", "Ey up.", "word " * 61])
def test_text_too_short_or_long(text):
    with pytest.raises(ConfigError, match="use 20 to 60"):
        design.check_text(text)


def test_names(tmp_path):
    for bad in ("create", "current", "Two Words", "../x", ""):
        with pytest.raises(ConfigError, match="lowercase"):
            design.check_name(tmp_path, bad, [], False)
    with pytest.raises(ConfigError, match="already a voice"):
        design.check_name(tmp_path, "bm_daniel".replace("_", "-"), ["bm-daniel"], True)
    (tmp_path / "mine.wav").write_text("x")
    with pytest.raises(ConfigError, match="didn't make"):  # never overwrite a real recording
        design.check_name(tmp_path, "mine", ["mine"], True)
    with pytest.raises(ConfigError, match="no voice"):
        design.remove(tmp_path, "mine")
    (tmp_path / "mine.json").write_text("{}")
    with pytest.raises(ConfigError, match="--replace"):
        design.check_name(tmp_path, "mine", ["mine"], False)
    design.check_name(tmp_path, "mine", ["mine"], True)
    design.remove(tmp_path, "mine")
    assert not list(tmp_path.iterdir())
