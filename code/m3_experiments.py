"""Milestone 3 experiments: the three fixes promised at the end of Milestone 2.

    python code/m3_experiments.py

  E1  P1 answer length   P1 v2 at 64 and 160 tokens, P1 v3 at 160 tokens,
                         and v3 + the 3-sentence trim guard; 20 RAGTruth QA
                         train questions. Measures answers cut off
                         mid-sentence and answers over three sentences.
  E2  Verifier choice    every claim of the final E1 answers (v3, 160 tokens, trimmed), scored
                         against its own passages and against an unrelated
                         question's passages, by NLI, calibrated MiniCheck,
                         lexical overlap and "NLI and MiniCheck both agree".
                         A sentence should not count as supported by an
                         unrelated passage (Milestone 2 tests T1, T9).
  E3  P3 decomposer      v1 vs v2 on 20 two-part questions (two RAGTruth train
                         questions joined) and 10 one-part questions.

Every raw output goes to test-data/m3/*.json; the numbers to
test-data/m3/summary.json. Model: Qwen2.5-1.5B-Instruct, greedy decoding.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE / "code" / "truthforge"
sys.path.insert(0, str(REPO / "src"))

from truthforge.claims.splitter import RuleSplitter  # noqa: E402
from truthforge.config import Config, GeneratorConfig  # noqa: E402
from truthforge.data.ragtruth import load_ragtruth  # noqa: E402
from truthforge.decompose import parse_parts  # noqa: E402
from truthforge.detect.baselines import LexicalOverlapDetector  # noqa: E402
from truthforge.detect.minicheck import build_detector  # noqa: E402
from truthforge.loop import trim_sentences  # noqa: E402
from truthforge.models import build_generator  # noqa: E402

OUT = HERE / "test-data" / "m3"
CALIB = OUT / "calibration_minicheck.json"   # fitted on RAGTruth QA train (IMD project)
N_Q = 20
WORD = re.compile(r"[a-z0-9]+")


def prompt(path: str) -> str:
    return (HERE / "prompts" / path).read_text(encoding="utf-8").strip("\n")


def words(s: str) -> set[str]:
    return set(WORD.findall(s.lower()))


def ends_cleanly(s: str) -> bool:
    return bool(re.search(r"[.!?][\"')\]]*\s*$", s.strip()))


def n_sentences(s: str) -> int:
    return len(re.findall(r"[.!?](\s|$)", s.strip()))


def questions(n: int, offset: int = 0):
    """Distinct RAGTruth QA train questions (the dataset repeats each across models)."""
    seen, out = set(), []
    for ex in load_ragtruth(root=str(REPO / "data/raw/ragtruth"), split="train", task_types={"QA"}, limit=600):
        if ex.question.lower() in seen:
            continue
        seen.add(ex.question.lower())
        out.append(ex)
    return out[offset:offset + n]


# ----------------------------------------------------------------------------- E1
ARMS = [  # (name, prompt file, token budget, trim to 3 sentences)
    ("v2_64", "v2/P1_generator.txt", 64, False),          # Milestone 2 final
    ("v2_160", "v2/P1_generator.txt", 160, False),
    ("v3_160", "v3/P1_generator.txt", 160, False),
    ("v3_160_trim", "v3/P1_generator.txt", 160, True),     # Milestone 3 final
]


def e1_answer_length(gen, qs):
    rows, summary, cache = [], {}, {}
    for name, path, budget, trim in ARMS:
        template = prompt(path)
        t0, outs = time.time(), []
        for ex in qs:
            evidence = "\n\n".join(f"[{i + 1}] {p.text}" for i, p in enumerate(ex.passages))
            key = (path, budget, ex.example_id)
            if key not in cache:   # the trim arm reuses the same generation
                cache[key] = (gen(template.format(evidence=evidence, question=ex.question),
                                  max_new_tokens=budget) or "").strip()
            raw = cache[key]
            out = trim_sentences(raw, 3) if trim else raw
            outs.append({"arm": name, "example_id": ex.example_id, "question": ex.question, "output": out,
                         "cut_off": not ends_cleanly(out), "sentences": n_sentences(out),
                         "words": len(out.split())})
        rows += outs
        summary[name] = {
            "n": len(outs), "cut_off": sum(o["cut_off"] for o in outs),
            "over_three_sentences": sum(o["sentences"] > 3 for o in outs),
            "mean_words": round(sum(o["words"] for o in outs) / len(outs), 1),
            "seconds_per_answer": round((time.time() - t0) / len(outs), 2),
        }
        print("E1", name, summary[name])
    (OUT / "e1_answer_length.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return summary, [r for r in rows if r["arm"] == "v3_160_trim"]


# ----------------------------------------------------------------------------- E2
def e2_verifiers(answers, qs):
    cfg = Config()
    cfg.detector.device = "cuda"
    cfg.detector.name = "nli"
    nli = build_detector(cfg)
    cfg.detector.name, cfg.detector.calibration_path = "minicheck", str(CALIB)
    mc = build_detector(cfg)
    lex = LexicalOverlapDetector()
    splitter = RuleSplitter()
    by_id = {ex.example_id: ex for ex in qs}
    rows = []
    for i, a in enumerate(answers):
        ex = by_id[a["example_id"]]
        other = qs[(i + len(qs) // 2) % len(qs)]          # a different question's passages
        claims = splitter.split(a["output"])
        if not claims:
            continue
        for label, passages in (("own", ex.passages), ("unrelated", other.passages)):
            s_nli = nli.score_batch(claims, passages)
            s_mc = mc.score_batch(claims, passages)
            s_lex = lex.score_batch(claims, passages)
            for c, x, y, z in zip(claims, s_nli, s_mc, s_lex):
                rows.append({"example_id": ex.example_id, "evidence": label, "claim": c.text,
                             "nli": round(x, 3), "minicheck": round(y, 3), "lexical": round(z, 3),
                             "nli_ok": x >= nli.flag_threshold, "minicheck_ok": y >= mc.flag_threshold,
                             "lexical_ok": z >= lex.flag_threshold})
    (OUT / "e2_verifiers.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    summary = {"thresholds": {"nli": nli.flag_threshold, "minicheck": round(mc.flag_threshold, 4),
                              "lexical": lex.flag_threshold}}
    rules = {"nli": lambda r: r["nli_ok"], "minicheck": lambda r: r["minicheck_ok"],
             "lexical": lambda r: r["lexical_ok"],
             "nli_and_minicheck": lambda r: r["nli_ok"] and r["minicheck_ok"]}
    for label in ("own", "unrelated"):
        sub = [r for r in rows if r["evidence"] == label]
        summary[label] = {"n_claims": len(sub), **{k: sum(f(r) for r in sub) for k, f in rules.items()}}
    print("E2", summary)
    return summary


# ----------------------------------------------------------------------------- E3
JOINS = ["{a} Also, {b}", "{a} and {b}", "{a}? {b}?", "{a}; {b}"]


def e3_cases():
    qs = [ex.question.strip().rstrip("?") for ex in questions(50, offset=N_Q)]
    doubles = [(JOINS[i % 4].format(a=qs[2 * i], b=qs[2 * i + 1][0].lower() + qs[2 * i + 1][1:]),
                [qs[2 * i], qs[2 * i + 1]]) for i in range(20)]
    singles = [(q, [q]) for q in qs[40:50]]
    return doubles + singles


def score_parts(parts, truth):
    """Each truth part must be matched by a distinct output part (>= 60% of its words)."""
    used, hit = set(), 0
    for t in truth:
        tw = words(t)
        for j, p in enumerate(parts):
            if j not in used and tw and len(words(p) & tw) / len(tw) >= 0.6:
                used.add(j)
                hit += 1
                break
    return len(parts) == len(truth) and hit == len(truth)


def parse_parts_guard_v1(raw: str, question: str) -> list[str]:
    """The first guard (kept for comparison): a part must share >= 50% of its
    words with the question. It also rejected correct but reworded parts."""
    qw, parts = words(question), []
    for line in (raw or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)]|QUESTION:?|Q\d*[:.)])\s*", "", line, flags=re.I).strip().strip('"').strip()
        if not line or line.upper().startswith("QUESTIONS"):
            continue
        w = words(line)
        if not w or len(w & qw) / len(w) < 0.5 or any(words(x) == w for x in parts):
            continue
        parts.append(line)
    return parts[:3] if len(parts) >= 2 else [question]


def e3_decomposer(gen):
    cases = e3_cases()
    rows, summary = [], {}
    for tag, path in (("v1", "v1/P3_decomposer.txt"), ("v2", "final/P3_decomposer.txt")):
        template = prompt(path)
        res = []
        for q, truth in cases:
            raw = (gen(template.replace("{question}", q), max_new_tokens=64) or "").strip()
            lines = [ln for ln in raw.splitlines() if ln.strip()]
            parts = parse_parts(raw, q)
            res.append({"version": tag, "question": q, "truth": truth, "raw_output": raw,
                        "parts": parts, "correct": score_parts(parts, truth),
                        "correct_guard_v1": score_parts(parse_parts_guard_v1(raw, q), truth),
                        "format_violation": any(re.match(r"\s*([-*•]|\d+[.)])", ln) for ln in lines)
                        or any(not (words(ln) & words(q)) for ln in lines)})
        rows += res
        d = [r for r in res if len(r["truth"]) == 2]
        s = [r for r in res if len(r["truth"]) == 1]
        summary[tag] = {"two_part_correct": sum(r["correct"] for r in d), "n_two_part": len(d),
                        "one_part_left_whole": sum(r["correct"] for r in s), "n_one_part": len(s),
                        "format_violations": sum(r["format_violation"] for r in res), "n": len(res),
                        "two_part_correct_guard_v1": sum(r["correct_guard_v1"] for r in d),
                        "one_part_left_whole_guard_v1": sum(r["correct_guard_v1"] for r in s)}
        print("E3", tag, summary[tag])
    (OUT / "e3_decomposer.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gen = build_generator("local", GeneratorConfig(device="cuda"))
    qs = questions(N_Q)
    s1, answers = e1_answer_length(gen, qs)
    s3 = e3_decomposer(gen)
    s2 = e2_verifiers(answers, qs)
    summary = {"e1_answer_length": s1, "e2_verifiers": s2, "e3_decomposer": s3,
               "settings": {"model": "Qwen/Qwen2.5-1.5B-Instruct", "decoding": "greedy (temperature 0)",
                            "inputs": f"distinct RAGTruth QA train questions: 1-{N_Q} for E1/E2, "
                                      f"{N_Q + 1}-{N_Q + 50} for E3"},
               "seconds": round(time.time() - t0)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", OUT / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
