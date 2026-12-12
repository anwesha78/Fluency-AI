"""Rule-based disfluency removal (fluency.correct)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fluency.correct import collapse_hyphen_stutter, collapse_prolongation, correct  # noqa: E402


def W(text, p_dis=None, **p):
    words = []
    for i, t in enumerate(text.split()):
        w = {"text": t, "start": i * 0.3, "end": i * 0.3 + 0.3}
        if p_dis is not None:
            w["p_dis"], w["p"] = p_dis, p
        words.append(w)
    return words


def fix(text, **kw):
    return correct(W(text, **kw))["text"]


def test_fillers_and_repetitions():
    assert fix("Um, I I I want to, uh, go home.") == "I want to, go home."
    assert fix("I think I think we should go") == "I think we should go"
    assert fix("so so so what") == "So what"


def test_part_words_and_hyphen_stutters():
    assert fix("th- the cat") == "The cat"
    assert fix("b-b-but why") == "But why"
    assert fix("p p park") == "Park"
    assert collapse_hyphen_stutter("well-known") == "well-known"
    assert collapse_hyphen_stutter("re-read") == "re-read"
    assert collapse_hyphen_stutter("I-I-I,") == "I,"


def test_prolongation_spelling():
    assert collapse_prolongation("sssso") == "so"
    assert collapse_prolongation("tooo", vocab={"too"}) == "too"
    assert collapse_prolongation("good") == "good"


def test_legit_words_survive_without_detector_evidence():
    assert fix("he had had enough") == "He had had enough"
    assert fix("I like a and b") == "I like a and b"
    assert fix("I like it", p_dis=0.9, Interjection=0.5) == "I it"  # flagged -> removed
    assert fix("he had had enough", p_dis=0.9, WordRep=0.6) == "He had enough"


def test_meaning_words_never_inserted():
    words = W("we we went to the the store um yesterday")
    out = correct(words)
    kept = [words[i]["text"] for i in out["keep"]]
    assert kept == ["we", "went", "to", "the", "store", "yesterday"]


def test_repetition_across_ellipsis():
    assert fix("Can you...can you send me the report by tonight?") == "Can you send me the report by tonight?"
    assert fix("We should...we should go") == "We should go"
