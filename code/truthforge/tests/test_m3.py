"""Milestone 3 additions: P3 question splitting, P1 sentence trim, agreement verifier."""

from truthforge.decompose import decompose, parse_parts
from truthforge.detect.agreement import AgreementDetector, _rescale
from truthforge.detect.base import Detector
from truthforge.loop import ANSWER_PROMPTS, trim_sentences
from truthforge.types import Claim, Passage

Q = "what causes necrotizing fasciitis Also, how do the body systems work together"


def test_parse_parts_splits_and_cleans_markers():
    raw = "1. what causes necrotizing fasciitis\n- how do the body systems work together\n"
    assert parse_parts(raw, Q) == ["what causes necrotizing fasciitis",
                                   "how do the body systems work together"]


def test_parse_parts_falls_back_to_whole_question():
    assert parse_parts("", Q) == [Q]
    assert parse_parts("what causes necrotizing fasciitis", Q) == [Q]          # one part only
    assert parse_parts("Paris is the capital.\nIt is in France.", Q) == [Q]    # invented text


def test_parse_parts_drops_duplicates_and_caps_parts():
    q = "a b c and d e f and g h i and j k l"
    raw = "a b c\na b c\nd e f\ng h i\nj k l"
    assert parse_parts(raw, q) == ["a b c", "d e f", "g h i"]


def test_decompose_uses_generator_and_keeps_raw():
    parts, raw = decompose(Q, lambda p, max_new_tokens=None: "what causes necrotizing fasciitis\n"
                                                             "how do the body systems work together")
    assert len(parts) == 2 and "necrotizing" in raw


def test_trim_sentences_keeps_complete_sentences():
    assert trim_sentences("One. Two. Three. Four.", 3) == "One. Two. Three."
    assert trim_sentences("One. Two (e.g. x). Cut off mid", 3) == "One. Two (e.g. x)."
    assert trim_sentences("Only a fragment", 3) == "Only a fragment"


def test_answer_prompts_have_placeholders():
    for t in ANSWER_PROMPTS.values():
        assert "{evidence}" in t and "{question}" in t


class _Fixed(Detector):
    def __init__(self, scores, threshold):
        super().__init__(threshold)
        self.scores = scores

    def score_batch(self, claims, passages):
        return self.scores[: len(claims)]


def test_rescale_maps_threshold_to_half():
    assert abs(_rescale(0.8764, 0.8764) - 0.5) < 1e-9
    assert _rescale(0.0, 0.8) == 0.0 and abs(_rescale(1.0, 0.8) - 1.0) < 1e-9


def test_agreement_needs_both_members():
    det = AgreementDetector([_Fixed([0.9, 0.9, 0.2], 0.5), _Fixed([0.95, 0.5, 0.99], 0.8764)])
    claims = [Claim(text=t) for t in "abc"]
    s = det.score_batch(claims, [Passage(doc_id="d", text="x")])
    assert s[0] >= 0.5          # both support
    assert s[1] < 0.5           # MiniCheck below its own threshold
    assert s[2] < 0.5           # NLI below 0.5


def test_parse_parts_accepts_reworded_question_rejects_answers():
    raw = "how does the human body system interact with others?\nWhat causes necrotizing fasciitis?"
    assert len(parse_parts(raw, Q)) == 2                                   # reworded but on topic (T10)
    answers = ("The body systems work together to keep you healthy.\n"
               "Necrotizing fasciitis is caused by group A Streptococcus bacteria.")
    assert parse_parts(answers, Q) == [Q]                                  # answers, not questions
    assert parse_parts("what is the capital of france?\nWhat causes necrotizing fasciitis?", Q) == [Q]


def test_trim_sentences_numbered_list():
    out = trim_sentences("To sync: 1. Download the book. 2. Click Audiobooks. 3. Tick it. 4.", 3)
    assert out == "To sync: 1. Download the book. 2. Click Audiobooks."
    assert not out.endswith("2.")


def test_citation_prefers_overlapping_premise():
    from truthforge.detect.nli import _content_words
    assert {"gravel", "layer"} <= _content_words("Lay a 4-inch layer of compacted gravel.")
