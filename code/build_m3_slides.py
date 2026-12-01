"""Build the Milestone 3 presentation (16:9) from the saved runs.

    python code/build_m3_slides.py
    powershell -File code/export_pdfs.ps1        (PowerPoint: .pptx -> .pdf)

Writes submit/<TeamID>_<Batch>_Slides.pptx. Numbers come from test-data/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parents[1]
DATA, M3, SUB = HERE / "test-data", HERE / "test-data" / "m3", HERE / "submit"
INFO = json.loads((SUB / "team_info.json").read_text(encoding="utf-8"))
S = json.loads((M3 / "summary.json").read_text(encoding="utf-8"))
SC = json.loads((M3 / "scale.json").read_text(encoding="utf-8"))
V3 = json.loads((M3 / "verdicts.json").read_text(encoding="utf-8"))
V2 = json.loads((DATA / "verdicts.json").read_text(encoding="utf-8"))
PM2 = json.loads((DATA / "prompt_runs/summary.json").read_text(encoding="utf-8"))
R3 = list(csv.DictReader(open(M3 / "results.csv", encoding="utf-8")))
E1, E2, E3 = S["e1_answer_length"], S["e2_verifiers"], S["e3_decomposer"]
N = len(R3)
PASS2 = sum(V2[t]["verdict"] == "Pass" for t in V2 if t.startswith("T"))
PASS3 = sum(V3[t]["verdict"] == "Pass" for t in V3 if t.startswith("T"))

INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x5B, 0x66, 0x70)
ACCENT = RGBColor(0x22, 0x30, 0x3C)
ORANGE = RGBColor(0xE4, 0x57, 0x2E)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
LIGHT = RGBColor(0xF3, 0xF5, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
_page = [0]


def text(slide, x, y, w, h, s, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for j, part in enumerate(line.split("**")):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size, r.font.name = Pt(size), font
            r.font.bold = bold or j % 2 == 1
            r.font.color.rgb = color
        p.space_after = Pt(6)
    return tb


def bullets(slide, x, y, w, h, items, size=17):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.size, r0.font.color.rgb = Pt(size), ORANGE
        for j, part in enumerate(it.split("**")):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size, r.font.name, r.font.color.rgb = Pt(size), "Calibri", INK
            r.font.bold = j % 2 == 1
        p.space_after = Pt(10)
    return tb


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def new_slide(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    _page[0] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    if kicker:
        text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), kicker.upper(), 12, True, ORANGE)
    text(s, Inches(0.6), Inches(0.62), Inches(12.2), Inches(0.9), title, 30, True, ACCENT)
    text(s, Inches(0.6), H - Inches(0.45), Inches(9), Inches(0.3),
         f"{INFO['team_name']} · {INFO['team_id']} · SCSE4041 Prompt Engineering", 10, color=MUTED)
    text(s, W - Inches(1.2), H - Inches(0.45), Inches(0.8), Inches(0.3), str(_page[0]), 10, color=MUTED,
         align=PP_ALIGN.RIGHT)
    return s


def stat(slide, x, y, w, big, label, color=ORANGE):
    rect(slide, x, y, w, Inches(2.2), LIGHT)
    text(slide, x + Inches(0.25), y + Inches(0.2), w - Inches(0.5), Inches(1.0), big, 44, True, color)
    text(slide, x + Inches(0.25), y + Inches(1.15), w - Inches(0.5), Inches(1.0), label, 15, color=INK)


# ----------------------------------------------------------------------------- slides
def title_slide():
    s = prs.slides.add_slide(BLANK)
    _page[0] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = ACCENT
    bg.line.fill.background()
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(5.25), W, Inches(0.08))
    band.fill.solid()
    band.fill.fore_color.rgb = ORANGE
    band.line.fill.background()
    text(s, Inches(0.8), Inches(1.3), Inches(11.5), Inches(0.5), "SCSE4041 PROMPT ENGINEERING · MINI PROJECT · FINAL",
         14, True, ORANGE)
    text(s, Inches(0.8), Inches(1.9), Inches(11.5), Inches(1.2), "TruthForge", 60, True, WHITE)
    text(s, Inches(0.8), Inches(3.05), Inches(11.5), Inches(1.0), "Verified answers from your documents", 30, color=WHITE)
    text(s, Inches(0.8), Inches(3.95), Inches(11.5), Inches(1.0),
         "Three small prompts on a local 1.5B model. Every sentence checked. \"Not enough evidence\" when the "
         "documents don't say.", 17, color=RGBColor(0xC9, 0xD2, 0xDA))
    members = "   ·   ".join(f"{m['name']} ({m['enrollment']})" for m in INFO["members"])
    text(s, Inches(0.8), Inches(5.6), Inches(11.5), Inches(0.5), members, 16, True, WHITE)
    text(s, Inches(0.8), Inches(6.1), Inches(11.5), Inches(0.5),
         f"Team {INFO['team_id']} · Batch {INFO['batch']} · Faculty: {INFO['faculty']} · Self-defined problem", 14,
         color=RGBColor(0xC9, 0xD2, 0xDA))


def problem():
    s = new_slide("Document assistants still make things up — and don't say which parts", "The problem")
    y = Inches(1.9)
    w = Inches(3.85)
    stat(s, Inches(0.6), y, w, "1 in 17", "claims in real RAG answers is not supported by the passages "
                                         "(125 of 2,089, RAGTruth)")
    stat(s, Inches(4.7), y, w, "44%", "of questions the documents can't answer still got a confident answer "
                                      "from the generator alone")
    stat(s, Inches(8.8), y, w, "0 of 125", "errors removed by \"correct every flagged claim\" — at 79% more tokens")
    bullets(s, Inches(0.6), Inches(4.5), Inches(12), Inches(2.4), [
        "Users: **students and professionals** asking about their own notes, manuals and policies.",
        "They need to **check** an answer, and to hear **\"not enough evidence\"** instead of a guess.",
        "Our own Milestone 2 prototype showed three failures: **sentences 'verified' by unrelated passages**, "
        "**answers cut off mid-sentence**, **two-part questions half answered**.",
    ], 17)


def gap():
    s = new_slide("What exists, and the gap we fill", "Literature and existing solutions")
    rows = [("RAG", "answers from passages", "no per-sentence check"),
            ("Chain-of-Verification", "model checks itself", "same model grades itself; many calls"),
            ("RARR", "research and revise", "rewrites everything; needs web search"),
            ("Self-RAG / CRAG", "critique / re-retrieve", "fine-tuned model; checks passages, not sentences"),
            ("Doc-chat assistants", "show citations", "reader must verify; rarely decline; data leaves device")]
    y = Inches(1.75)
    for i, (a, b, c) in enumerate(rows):
        fill = LIGHT if i % 2 == 0 else WHITE
        rect(s, Inches(0.6), y + i * Inches(0.62), Inches(7.6), Inches(0.56), fill)
        text(s, Inches(0.75), y + i * Inches(0.62) + Inches(0.1), Inches(2.4), Inches(0.4), a, 14, True)
        text(s, Inches(3.15), y + i * Inches(0.62) + Inches(0.1), Inches(2.2), Inches(0.4), b, 13, color=MUTED)
        text(s, Inches(5.35), y + i * Inches(0.62) + Inches(0.1), Inches(2.85), Inches(0.5), c, 12, color=INK)
    rect(s, Inches(8.6), Inches(1.75), Inches(4.2), Inches(4.5), ACCENT)
    text(s, Inches(8.85), Inches(1.95), Inches(3.8), Inches(0.5), "TruthForge combines", 18, True, ORANGE)
    bullets(s, Inches(8.85), Inches(2.5), Inches(3.8), Inches(3.7), [
        "small single-job prompts on a **local** model",
        "an **independent check of every sentence**, source shown",
        "keep / correct / remove **per sentence**",
        "explicit **declining**",
        "**splitting multi-part questions**",
    ], 15)
    for p in s.shapes[-1].text_frame.paragraphs:
        for r in p.runs[1:]:
            r.font.color.rgb = WHITE


def workflow():
    s = new_slide("Three prompts, one job each — everything else is checked in code", "Solution design")
    picture(s, HERE / "docs/diagrams/6_m3_prompt_workflow.png", Inches(0.6), Inches(1.65), w=Inches(12.1))
    text(s, Inches(0.6), Inches(6.55), Inches(12), Inches(0.4),
         "Qwen2.5-1.5B-Instruct, greedy · verifiers: DeBERTa-v3 NLI + calibrated MiniCheck · BM25 retrieval · "
         "runs on an 8 GB laptop GPU or Colab T4", 13, color=MUTED)


def prompts():
    s = new_slide("The final prompts", "Prompt design")
    cards = [
        ("P3 Decomposer", "new", "Split a multi-part question",
         ["Rules: keep one-part questions whole; one per line; keep the user's words",
          "**2 examples** (one split, one kept)", "Guard: parts must reuse the question's words; else keep it whole"]),
        ("P1 Generator", "v3", "Draft the answer from top-5 passages",
         ["**1–3 complete sentences, ≤ 60 words**, direct answer first", "No copying, no outside facts, fixed refusal "
          "sentence", "Guard: keep first 3 complete sentences"]),
        ("P2 Corrector", "v3", "Fix one unsupported sentence",
         ["**Exactly one sentence** or UNSUPPORTED", "Surrounding answer marked \"context only\"",
          "Guard: reject echoes / long / off-subject; re-verify"]),
    ]
    for i, (name, ver, job, pts) in enumerate(cards):
        x = Inches(0.6) + i * Inches(4.15)
        rect(s, x, Inches(1.75), Inches(3.95), Inches(4.9), LIGHT)
        text(s, x + Inches(0.25), Inches(1.9), Inches(3.5), Inches(0.5), name, 22, True, ACCENT)
        text(s, x + Inches(0.25), Inches(2.45), Inches(3.5), Inches(0.4), ver.upper(), 12, True, ORANGE)
        text(s, x + Inches(0.25), Inches(2.85), Inches(3.5), Inches(0.8), job, 16, True)
        bullets(s, x + Inches(0.2), Inches(3.6), Inches(3.6), Inches(3.0), pts, 14)


def iteration():
    c, g = PM2["corrector"], PM2["generator"]
    s = new_slide("Eight prompt versions, each measured on the same fixed inputs", "Prompt iteration")
    rows = [
        ("P2 v1 → v2", f"format violations {c['v1']['format_violations']}/40 → {c['v2']['format_violations']}",
         "strict one-sentence rules fixed format completely"),
        ("P2 v2 → v3", f"verified fixes {c['v2']['substantive_and_verifier_supported']} → {c['v3']['substantive_and_verifier_supported']}/40",
         "no gain; UNSUPPORTED never used → guard does the work"),
        ("P1 v1 → v2", f"over 3 sentences {g['v1']['over_three_sentences']} → {g['v2']['over_three_sentences']}/20",
         "own-words + length rules halved long answers"),
        ("P1 v2 64→160 tok", f"cut off {E1['v2_64']['cut_off']} → {E1['v2_160']['cut_off']}/20",
         f"but over 3 sentences rose to {E1['v2_160']['over_three_sentences']}/20"),
        ("P1 v3 + guard", f"over 3 sentences {E1['v3_160']['over_three_sentences']} → {E1['v3_160_trim']['over_three_sentences']}/20",
         "prompt alone barely helped; code guard enforces it"),
        ("P3 v1 → v2", f"two-part split right {E3['v1']['two_part_correct']} → {E3['v2']['two_part_correct']}/{E3['v2']['n_two_part']}",
         f"format violations {E3['v1']['format_violations']} → {E3['v2']['format_violations']}/{E3['v2']['n']} with 2 examples"),
    ]
    y = Inches(1.75)
    for i, (a, b, cc) in enumerate(rows):
        rect(s, Inches(0.6), y + i * Inches(0.72), Inches(12.1), Inches(0.64), LIGHT if i % 2 == 0 else WHITE)
        text(s, Inches(0.8), y + i * Inches(0.72) + Inches(0.12), Inches(2.6), Inches(0.45), a, 16, True, ACCENT)
        text(s, Inches(3.4), y + i * Inches(0.72) + Inches(0.12), Inches(4.3), Inches(0.45), b, 16, True, ORANGE)
        text(s, Inches(7.7), y + i * Inches(0.72) + Inches(0.14), Inches(5.0), Inches(0.45), cc, 14, color=INK)
    text(s, Inches(0.6), Inches(6.2), Inches(12), Inches(0.6),
         "Lesson: on a 1.5B model, **format rules and examples work; length and \"don't know\" rules need a check in code.**",
         16)


def chart_slide(kicker, title, img, points):
    s = new_slide(title, kicker)
    picture(s, img, Inches(0.6), Inches(1.75), w=Inches(7.6))
    bullets(s, Inches(8.5), Inches(1.9), Inches(4.4), Inches(4.8), points, 16)


def tests():
    s = new_slide(f"Test table: {PASS3}/{N} pass (Milestone 2: {PASS2}/{N}) — different failures", "Evaluation — 12 prototype tests")
    y = Inches(1.65)
    for i, r in enumerate(R3):
        t = r["test"]
        col, row = divmod(i, 6)
        x = Inches(0.6) + col * Inches(6.2)
        yy = y + row * Inches(0.8)
        rect(s, x, yy, Inches(6.0), Inches(0.72), LIGHT)
        text(s, x + Inches(0.12), yy + Inches(0.08), Inches(0.7), Inches(0.5), t, 15, True, ACCENT)
        q = (r["question"] or "(empty)")
        q = q if len(q) < 46 else q[:44] + "…"
        text(s, x + Inches(0.8), yy + Inches(0.04), Inches(3.7), Inches(0.35), q, 12, True)
        text(s, x + Inches(0.8), yy + Inches(0.34), Inches(3.9), Inches(0.35), r["type"], 11, color=MUTED)
        for k, (lab, v) in enumerate((("M2", V2[t]["verdict"]), ("Final", V3[t]["verdict"]))):
            good = v == "Pass"
            b = rect(s, x + Inches(4.55) + k * Inches(0.72), yy + Inches(0.14), Inches(0.66), Inches(0.44),
                     RGBColor(0xE4, 0xF2, 0xEA) if good else RGBColor(0xFB, 0xE3, 0xDD))
            text(s, x + Inches(4.55) + k * Inches(0.72), yy + Inches(0.17), Inches(0.66), Inches(0.4),
                 ("✓ " if good else "✗ ") + lab, 10, True, RGBColor(0x2E, 0x7D, 0x4F) if good else RGBColor(0xB0, 0x3A, 0x2E),
                 align=PP_ALIGN.CENTER)
    text(s, Inches(0.6), Inches(6.55), Inches(12), Inches(0.4), V3.get("_slide_note", ""), 13, color=MUTED)


def demo():
    s = new_slide("Live prototype: the Ask tab", "Demonstration")
    shots = sorted((HERE / "docs/screenshots/m3").glob("*_answer.png"))[:2]
    for i, p in enumerate(shots):
        pic = picture(s, p, Inches(0.6) + i * Inches(6.25), Inches(1.65), h=Inches(4.75))
        if pic.width > Inches(6.0):
            ratio = Inches(6.0) / pic.width
            pic.width, pic.height = Inches(6.0), int(pic.height * ratio)
        text(s, Inches(0.6) + i * Inches(6.25), Inches(6.5), Inches(6), Inches(0.4),
             f"Test {p.stem.split('_')[0]} with the final settings", 12, color=MUTED)
    if not shots:
        text(s, Inches(0.6), Inches(3), Inches(12), Inches(1), "[screenshots: run code/screenshots.py --m3]", 20)


def responsible():
    s = new_slide("Responsible AI", "Risks and safeguards")
    items = [("Hallucination", "two independent verifiers; unsupported sentences removed; source shown"),
             ("Privacy", "runs locally — documents never leave the machine"),
             ("Prompt injection", "\"ignore the documents…\" is declined (T8)"),
             ("Health / legal / finance", "restates the documents only; information, not advice"),
             ("Human oversight", "every kept sentence shows its evidence; user can check"),
             ("Bias & coverage", "English-only, one corpus — stated as a limitation")]
    for i, (a, b) in enumerate(items):
        col, row = divmod(i, 3)
        x = Inches(0.6) + col * Inches(6.2)
        y = Inches(1.8) + row * Inches(1.55)
        rect(s, x, y, Inches(6.0), Inches(1.4), LIGHT)
        text(s, x + Inches(0.25), y + Inches(0.15), Inches(5.5), Inches(0.5), a, 18, True, ACCENT)
        text(s, x + Inches(0.25), y + Inches(0.62), Inches(5.5), Inches(0.75), b, 15)


def limits():
    s = new_slide("Limitations and what's next", "Honest assessment")
    text(s, Inches(0.6), Inches(1.7), Inches(6), Inches(0.5), "Limitations", 20, True, ORANGE)
    bullets(s, Inches(0.6), Inches(2.25), Inches(6.0), Inches(4.5), [
        "**On-topic general knowledge passes both verifiers** (\"the skeletal system supports the body\": T7, T9)",
        "Off-subject answers and reworded refusals are not caught (4 of 22 unanswerable)",
        "Stricter verifier **removes some correct sentences** "
        f"({E2['own']['nli_and_minicheck']} vs {E2['own']['nli']} of {E2['own']['n_claims']} kept)",
        f"Corrector P2 **rarely fixes** a sentence ({PM2['corrector']['v3']['substantive_and_verifier_supported']}/40)",
        "Small test sets; verdicts judged by the team; English only",
    ], 16)
    text(s, Inches(6.9), Inches(1.7), Inches(6), Inches(0.5), "Future scope", 20, True, BLUE)
    bullets(s, Inches(6.9), Inches(2.25), Inches(6.0), Inches(4.5), [
        "Require a kept sentence's content words to appear in its cited source",
        "Check that the answer is about the question's subject",
        "Hand-label sentences to tune the MiniCheck threshold",
        "Larger 4-bit model for the corrector",
        "Larger, independently judged test set",
    ], 16)


def team():
    s = new_slide("Team and contributions", "Who did what")
    for i, m in enumerate(INFO["members"]):
        x = Inches(0.6) + i * Inches(6.2)
        rect(s, x, Inches(1.75), Inches(6.0), Inches(3.6), LIGHT)
        text(s, x + Inches(0.3), Inches(1.95), Inches(5.4), Inches(0.5), m["name"], 22, True, ACCENT)
        text(s, x + Inches(0.3), Inches(2.5), Inches(5.4), Inches(0.4), f"{m['enrollment']} · {m['role']}", 14, color=MUTED)
        text(s, x + Inches(0.3), Inches(3.0), Inches(5.4), Inches(2.3),
             m.get("m3_tasks", "[TO FILL: Milestone 3 tasks]"), 14)
    text(s, Inches(0.6), Inches(5.65), Inches(12), Inches(1.0), [
        f"Repository: {INFO['repository_link']}",
        f"Video: {INFO.get('youtube_link', '[TO FILL]')}"
        + (f"   ·   LinkedIn: {INFO['linkedin_link']}" if INFO.get("linkedin_link") else "")], 13,
        color=MUTED)


def thanks():
    s = prs.slides.add_slide(BLANK)
    _page[0] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = ACCENT
    bg.line.fill.background()
    text(s, Inches(0.8), Inches(2.4), Inches(11.5), Inches(1.2), "Thank you", 54, True, WHITE)
    text(s, Inches(0.8), Inches(3.6), Inches(11.5), Inches(1.4),
         "Prompts do narrow jobs with a clear format. Anything the model may ignore is checked in code. "
         "Every sentence shows its source.", 20, color=RGBColor(0xC9, 0xD2, 0xDA))
    text(s, Inches(0.8), Inches(5.4), Inches(11.5), Inches(0.5), "Questions?", 24, True, ORANGE)


def main() -> int:
    sm2, sm3 = SC["m2"], SC["m3"]
    na, nu = SC["n_answerable"], SC["n_unanswerable"]
    title_slide()
    problem()
    gap()
    workflow()
    prompts()
    iteration()
    chart_slide("Experiment E1 — answer generator", "Longer budget fixed cut-offs; a code guard fixed length",
                HERE / "docs/charts/e1_answer_length.png", [
                    f"64 tokens cut off **{E1['v2_64']['cut_off']}/20** answers",
                    f"160 tokens: cut-offs **{E1['v2_160']['cut_off']}**, but **{E1['v2_160']['over_three_sentences']}/20** "
                    "ran past 3 sentences",
                    f"Stricter P1 v3: still **{E1['v3_160']['over_three_sentences']}/20** too long",
                    f"Final (v3 + keep 3 complete sentences): **{E1['v3_160_trim']['cut_off']}** cut off, "
                    f"**{E1['v3_160_trim']['over_three_sentences']}** too long"])
    chart_slide("Experiment E2 — verifier", "Two verifiers must agree before a sentence is kept",
                HERE / "docs/charts/e2_verifiers.png", [
                    f"Against an **unrelated** question's passages, NLI accepted **{E2['unrelated']['nli']}/{E2['unrelated']['n_claims']}** "
                    "sentences — the T1/T9 bug",
                    f"NLI **and** calibrated MiniCheck: **{E2['unrelated']['nli_and_minicheck']}**",
                    f"Cost: keeps {E2['own']['nli_and_minicheck']} instead of {E2['own']['nli']} sentences on the "
                    "right passages",
                    "We chose strict: a wrong \"verified\" sentence is the worse error"])
    chart_slide("Experiment E3 — new prompt P3", "Splitting multi-part questions",
                HERE / "docs/charts/e3_decomposer.png", [
                    f"Zero-shot v1: **{E3['v1']['two_part_correct']}/{E3['v1']['n_two_part']}** split right, "
                    f"{E3['v1']['format_violations']}/{E3['v1']['n']} broke the format",
                    f"Rules + 2 examples (v2): **{E3['v2']['two_part_correct']}/{E3['v2']['n_two_part']}**, "
                    f"**{E3['v2']['format_violations']}** format errors",
                    "Each part gets its own retrieval, verification and \"not enough evidence\"",
                    "Guard: a doubtful split falls back to the whole question"])
    tests()
    chart_slide("End to end", f"{na} answerable + {nu} unanswerable questions through the app",
                HERE / "docs/charts/m2_vs_m3.png", [
                    f"Unanswerable declined: **{sm2['unanswerable_refused']} → {sm3['unanswerable_refused']}** of {nu}",
                    f"Answerable answered: **{sm2['answerable_answered']} → {sm3['answerable_answered']}** of {na}",
                    f"Answers cut off: **{sm2['answers_cut_off']} → {sm3['answers_cut_off']}**",
                    f"Time per question: {sm2['mean_seconds']} s → {sm3['mean_seconds']} s"])
    demo()
    responsible()
    limits()
    team()
    thanks()
    name = f"{INFO['team_id']}_{INFO['batch']}_Slides.pptx"
    prs.save(SUB / name)
    print("wrote", name, f"({len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
