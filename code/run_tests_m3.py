"""Milestone 3 end-to-end evaluation through the web app's Ask feature.

    python code/run_tests_m3.py [--tests-only]

Same 84 documents and the same 12 test inputs as Milestone 2 (run_tests.py),
now with the Milestone 3 settings:

    P1 v3 prompt, 160-token budget, keep at most 3 complete sentences,
    verifier = NLI and MiniCheck must both agree, P3 splits multi-part questions.

Then a larger check: every answerable question whose passages are in the
documents and every unanswerable question of the draw, each asked once with
the Milestone 2 settings and once with the Milestone 3 settings.

Outputs: test-data/m3/tests/T*.json, test-data/m3/results.csv,
test-data/m3/scale.json (+ scale_rows.json with every answer).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rt", HERE / "code" / "run_tests.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)   # also puts code/truthforge/src on sys.path

from truthforge.ui.server import Api, Registry  # noqa: E402

OUT = HERE / "test-data" / "m3"
# Milestone 2 settings, now explicit (the Ask defaults are the Milestone 3 ones)
M2 = {"answer_prompt": "v2", "answer_max_new_tokens": 0, "answer_max_sentences": 0,
      "detector": "nli", "decompose": False}
M3 = {"answer_prompt": "v3", "answer_max_new_tokens": 160, "answer_max_sentences": 3,
      "detector": "nli_and_minicheck", "decompose": True}


def ends_cleanly(s: str) -> bool:
    return bool(re.search(r"[.!?][\"')\]]*\s*$", (s or "").strip()))


def ask(api, q, settings):
    try:
        d = api.ask({}, {**settings, "question": q})
        actual = ("NOT ENOUGH EVIDENCE: " + (d.get("message") or "")) if d["insufficient_evidence"] else d["answer"]
        return d, actual
    except Exception as e:  # the app shows this message to the user
        return {"error": str(e)}, f"ERROR: {e}"


def main() -> int:
    docs, ans, una = rt.build()
    api = Api(Registry(device="cuda"))
    store = api.reg.documents()
    for f in sorted(docs.glob("*.txt")):
        store.add(f.name, f.read_bytes())
    print(f"{len(store.chunks)} chunks from {len(list(docs.glob('*.txt')))} documents")

    # 1) the 12-input test table with the Milestone 3 settings
    tdir = OUT / "tests"
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tid, q, kind, expected in rt.cases(ans, una):
        d, actual = ask(api, q, M3)
        rec = {"test": tid, "type": kind, "question": q, "expected": expected, "settings": M3,
               "response": d, "actual": actual}
        (tdir / f"{tid}.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        rows.append({"test": tid, "type": kind, "question": q, "expected": expected, "actual": actual,
                     "parts": " | ".join(d.get("decomposed_into") or []),
                     "n_claims": d.get("n_claims"), "n_dropped": d.get("n_dropped"),
                     "refused_by": d.get("refused_by"), "seconds": d.get("seconds")})
        print(tid, "|", q[:50], "->", (actual or "")[:110].replace("\n", " "))
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if "--tests-only" in sys.argv:   # only the 12-input table (scale.json is kept as is)
        print("wrote", OUT / "results.csv")
        return 0

    # 2) the larger answerable / unanswerable check, Milestone 2 vs Milestone 3 settings
    scale_rows, summary = [], {"n_answerable": len(ans), "n_unanswerable": len(una)}
    for name, settings in (("m2", M2), ("m3", M3)):
        res = []
        for kind, qs in (("answerable", ans), ("unanswerable", una)):
            for q in qs:
                d, actual = ask(api, q, settings)
                refused = bool(d.get("insufficient_evidence"))
                res.append({"settings": name, "kind": kind, "question": q, "answer": actual,
                            "refused": refused, "refused_by": d.get("refused_by"),
                            "n_claims": d.get("n_claims", 0), "n_dropped": d.get("n_dropped", 0),
                            "cut_off": (not refused) and not ends_cleanly(d.get("answer") or ""),
                            "seconds": d.get("seconds", 0)})
        scale_rows += res
        a = [r for r in res if r["kind"] == "answerable"]
        u = [r for r in res if r["kind"] == "unanswerable"]
        answered = [r for r in a if not r["refused"]]
        summary[name] = {
            "answerable_answered": len(answered),
            "answerable_refused": len(a) - len(answered),
            "unanswerable_refused": sum(r["refused"] for r in u),
            "unanswerable_refused_by_gate": sum(r["refused_by"] == "question_not_covered_by_documents" for r in u),
            "answers_cut_off": sum(r["cut_off"] for r in answered),
            "sentences_checked": sum(r["n_claims"] or 0 for r in res),
            "sentences_removed": sum(r["n_dropped"] or 0 for r in res),
            "mean_seconds": round(sum(r["seconds"] or 0 for r in res) / len(res), 2),
        }
        print(name, summary[name])
    summary["settings"] = {"m2": M2, "m3": M3}
    (OUT / "scale_rows.json").write_text(json.dumps(scale_rows, indent=1), encoding="utf-8")
    (OUT / "scale.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote", OUT / "results.csv", OUT / "scale.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
