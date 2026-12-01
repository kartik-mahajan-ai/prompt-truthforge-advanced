"""Build the Milestone 3 final project report from the saved runs and submit/team_info.json.

    python code/build_m3_docs.py
    powershell -File code/export_pdfs.ps1        (Word: .docx -> .pdf, updates the contents page)

Writes submit/<TeamID>_<Batch>.docx, following the prescribed report structure
(guidelines, section 12) plus a dedicated Final Prompt Sheet section. Every
number is read from test-data/ (Milestone 2 runs) and test-data/m3/ (Milestone 3).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_m2_docs as m2  # noqa: E402  (shared helpers + Milestone 2 data)
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Pt, RGBColor  # noqa: E402

HERE, SUB, DATA = m2.HERE, m2.SUB, m2.DATA
M3 = DATA / "m3"
INFO = m2.INFO
S = json.loads((M3 / "summary.json").read_text(encoding="utf-8"))
SC = json.loads((M3 / "scale.json").read_text(encoding="utf-8"))
V3 = json.loads((M3 / "verdicts.json").read_text(encoding="utf-8"))
R3 = list(csv.DictReader(open(M3 / "results.csv", encoding="utf-8")))
T3 = {r["test"]: json.loads((M3 / f"tests/{r['test']}.json").read_text(encoding="utf-8")) for r in R3}
P_M2 = m2.SUMMARY                                   # Milestone 2 prompt-iteration numbers
E1, E2, E3 = S["e1_answer_length"], S["e2_verifiers"], S["e3_decomposer"]
V2 = m2.VERDICT
N_PASS_M2 = m2.N_PASS
N_PASS_M3 = sum(V3[t]["verdict"] == "Pass" for t in V3 if t.startswith("T"))
N_TESTS = len(R3)
GREY = RGBColor(0x5B, 0x66, 0x70)
# from `python -m pytest -q` in code/truthforge (tests/test_m3.py holds the new ones)
UNIT = {"new": 11, "passed": 207, "skipped": 1}

para, bullet, table, mono, figure, page_break = m2.para, m2.bullet, m2.table, m2.mono, m2.figure, m2.page_break
prompt_text = m2.prompt_text


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


# ----------------------------------------------------------------------------- extra docx helpers
def field(paragraph, instr):
    """Insert a Word field (TOC, PAGE) that Word fills in on export."""
    r = paragraph.add_run()
    for tag, attr in (("w:fldChar", {"w:fldCharType": "begin"}), ("w:instrText", None),
                      ("w:fldChar", {"w:fldCharType": "separate"}), ("w:t", None),
                      ("w:fldChar", {"w:fldCharType": "end"})):
        el = OxmlElement(tag)
        if attr:
            for k, v in attr.items():
                el.set(qn(k), v)
        elif tag == "w:instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = instr
        else:
            el.text = "Right-click and choose Update Field." if "TOC" in instr else "1"
        r._r.append(el)


def page_numbers(d):
    for s in d.sections:
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{INFO['team_id']} · {INFO['team_name']} · Final project report · page ")
        r.font.size, r.font.color.rgb = Pt(8), GREY
        field(p, "PAGE")


def chapter(d, title):
    page_break(d)
    d.add_heading(title, 1)


def h2(d, t):
    d.add_heading(t, 2)


def note(d, t):
    para(d, t, italic=True, size=9, color=GREY)


# ----------------------------------------------------------------------------- the report
def report() -> Path:
    d = m2.new_doc()
    I = INFO
    c, g = P_M2["corrector"], P_M2["generator"]
    sm2, sm3 = SC["m2"], SC["m3"]
    na, nu = SC["n_answerable"], SC["n_unanswerable"]

    # ---- Title page
    para(d, "Bennett University · School of Computer Science Engineering and Technology", size=10, color=GREY)
    para(d, "SCSE4041 Prompt Engineering · Mini Project · Milestone 3", size=10, color=GREY)
    para(d, "")
    para(d, I["project_title"], bold=True, size=24, color=m2.ACCENT)
    para(d, "Final Project Report", size=15, color=m2.ACCENT)
    para(d, "A prompt workflow that answers only from the user's documents, checks every sentence it writes, "
            "and says \"not enough evidence\" when the documents do not cover the question.", italic=True, size=11)
    para(d, "")
    table(d, ["Field", "Details"], [
        ["Team ID", I["team_id"]], ["Team name", I["team_name"]], ["Batch", I["batch"]],
        ["Faculty", I["faculty"]],
        *[[f"Member {i + 1}" + (" (team leader)" if mm["role"] == "Team leader" else ""),
           f"{mm['name']} – {mm['enrollment']}"] for i, mm in enumerate(I["members"])],
        ["Problem route", "Self-defined problem (guidelines Section 4.2); source: research literature and the "
                          "RAGTruth hallucination corpus"],
        ["Repository", I["repository_link"]], ["Prototype (Colab)", I["prototype_link"]],
        ["Final video (YouTube)", I.get("youtube_link", "[TO FILL: YouTube link]")],
        *([["LinkedIn blog post", I["linkedin_link"]]] if I.get("linkedin_link") else []),
        ["Submitted", "1 December 2026"],
    ], widths=[4.5, 12.5], size=10)

    # ---- Declaration, AI use, acknowledgement
    page_break(d)
    d.add_heading("Declaration", 2)
    para(d, "We declare that this report and the work it describes are our own, that all external sources, "
            "datasets, models and tools are acknowledged in the References and in Chapter 5, and that every number "
            "in this report was produced by the scripts and saved outputs in the project repository. Results were "
            "not edited by hand.")
    d.add_heading("Use of AI assistance", 2)
    para(d, "As required by Section 7 of the guidelines: an AI coding assistant (Claude) was used during "
            "development to help write and debug code, run the experiment scripts and draft parts of this report "
            "and the slides. The team chose the problem, designed and reviewed the prompts, checked every saved "
            "output, judged the test verdicts and takes responsibility for the submitted work. All prompts studied "
            "in this project run on the open Qwen2.5-1.5B-Instruct model, not on the assistant.")
    d.add_heading("Acknowledgement", 2)
    para(d, f"We thank our faculty, {I['faculty']}, for guidance on the problem definition and the milestones, "
            "and the authors of RAGTruth, Qwen2.5, DeBERTa-v3 NLI and MiniCheck for releasing their data and models.")

    # ---- Abstract
    page_break(d)
    d.add_heading("Abstract", 2)
    for t in [
        "**Problem.** Assistants that answer questions from a user's documents (retrieval-augmented generation, RAG) "
        "still write sentences the documents do not support, and the reader cannot tell which sentences to trust. "
        "TruthForge is a prompt workflow on a small open model (Qwen2.5-1.5B-Instruct, run locally) that answers "
        "only from the documents, checks every sentence of its own answer, removes or corrects what is not "
        "supported, and declines when the documents do not cover the question.",
        "**Prompt design.** Three prompts, each with one job: P3 splits a multi-part question, P1 drafts a short "
        "answer from retrieved passages, and P2 rewrites a single unsupported sentence. Retrieval, an answerability "
        "gate, claim splitting, verification and routing are deterministic code or small classifiers, and every "
        "prompt output passes a code guard.",
        f"**Iteration and evaluation.** Eight prompt versions were compared on fixed inputs with saved outputs. "
        f"Corrector P2 v2 removed all format violations ({c['v1']['format_violations']} of 40 → 0). Splitter P3 "
        f"v2 (rules + two examples) split {E3['v2']['two_part_correct']} of {E3['v2']['n_two_part']} two-part "
        f"questions correctly against {E3['v1']['two_part_correct']} for v1. Generator P1 v3 with a 160-token budget "
        f"and a three-sentence guard reduced answers cut off mid-sentence from {E1['v2_64']['cut_off']} of 20 to "
        f"{E1['v3_160_trim']['cut_off']}. Requiring two verifiers (NLI and MiniCheck) to agree reduced sentences "
        f"accepted against unrelated passages from {E2['unrelated']['nli']} of {E2['unrelated']['n_claims']} to "
        f"{E2['unrelated']['nli_and_minicheck']}, at the cost of keeping fewer supported sentences "
        f"({E2['own']['nli_and_minicheck']} vs {E2['own']['nli']}).",
        f"**Results.** Through the app, on {na} answerable and {nu} unanswerable questions, answers cut off "
        f"mid-sentence fell from {sm2['answers_cut_off']} to {sm3['answers_cut_off']} while declining "
        f"({sm3['unanswerable_refused']} of {nu}) and answering ({sm3['answerable_answered']} of {na}) stayed level "
        f"with Milestone 2 ({sm2['unanswerable_refused']}, {sm2['answerable_answered']}). On the 12-input test table "
        f"{N_PASS_M3} of {N_TESTS} passed (Milestone 2: {N_PASS_M2}); the two-part question now passes, but sentences "
        f"of general knowledge written on the documents' topic still pass both verifiers (tests T1, T7, T9). This "
        f"is the main open problem.",
    ]:
        p = para(d, t)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    para(d, "Keywords: prompt engineering, retrieval-augmented generation, hallucination, verification, "
            "question decomposition, abstention", italic=True, size=9.5)

    # ---- Contents
    page_break(d)
    d.add_heading("Contents", 2)
    field(d.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')

    # =========================================================================
    chapter(d, "Chapter 1 — Introduction")
    h2(d, "1.1 Problem context")
    para(d, "Students and professionals increasingly ask AI assistants about their own documents: lecture notes, "
            "manuals, policies, reports. The usual design is retrieval-augmented generation: find the passages that "
            "match the question and ask a language model to answer from them. The answers read fluently, but some "
            "sentences are not backed by the passages, and nothing tells the reader which ones. When the documents "
            "do not cover the question at all, the model often answers from its own memory instead of saying so.")
    h2(d, "1.2 Motivation")
    para(d, "A reader can only trust an answer that shows where each sentence came from. Prompting alone cannot "
            "guarantee this — a small model does not reliably follow \"use only the passages\" — so the project "
            "combines carefully designed prompts with checks in code that verify the prompts' outputs. The project "
            "grew out of the team's research on when correcting a hallucinated sentence is worth it (TruthForge, "
            "IMD project), and this course project turns that research pipeline into a usable, prompt-centred tool.")
    h2(d, "1.3 Objectives")
    for t in ["Answer a free-text question using only the user's documents, in at most three sentences.",
              "Show, for every sentence kept, the document sentence that supports it.",
              "Remove or correct sentences the documents do not support; never present them as verified.",
              "Say \"not enough evidence\" when the documents do not cover the question, including when the user "
              "tries to make the model answer from memory.",
              "Handle a question that asks two things by answering each part separately.",
              "Design, version and evaluate each prompt on fixed inputs with saved outputs, so every claim of "
              "improvement can be checked."]:
        bullet(d, t)
    h2(d, "1.4 Users")
    para(d, "Primary users are students and professionals who need answers from a known set of documents (course "
            "material, product manuals, internal policies) and must be able to check those answers. Secondary users "
            "are teams building document assistants, who can reuse the prompts and the verification design.")
    h2(d, "1.5 Scope")
    table(d, ["In scope", "Out of scope"], [
        ["English questions over uploaded .txt, .md, .pdf and .docx documents",
         "Answering from the open web or from the model's general knowledge"],
        ["Short answers (1–3 sentences per question part) with a source per sentence",
         "Long reports, summaries of whole documents, multi-turn chat"],
        ["Local, offline use on an 8 GB laptop GPU or a free Colab T4",
         "Large hosted models and paid APIs"],
        ["Health, legal or finance documents as information only",
         "Medical, legal or investment advice (the system only restates the documents)"],
    ], widths=[8.5, 8.5], size=9)

    # =========================================================================
    chapter(d, "Chapter 2 — Problem and Domain Analysis")
    h2(d, "2.1 Evidence that the problem is real")
    for t in [
        "**Unsupported sentences in real RAG answers.** In the team's earlier research on 300 answers from the "
        "RAGTruth corpus (human-annotated RAG outputs of several language models), 125 of 2,089 claims were "
        "labelled unsupported by the provided passages, so roughly one claim in 17 is a hallucination even when "
        "the right passages are given.",
        "**Answering instead of declining.** On questions whose answer is not in the document collection, the "
        "generator alone gave a confident answer to 44% of them (it refused only 56%).",
        "**Blind correction does not help.** Rewriting every flagged claim removed none of the annotated errors "
        "and used 79% more tokens than doing nothing; deciding per claim, and removing what cannot be supported, "
        "removed 73 of the 125 errors.",
        f"**Failures in our own prototype (Milestone 2).** The 12-input test table showed three failure types: "
        f"sentences accepted against unrelated passages (T1, T9), answers cut off mid-sentence by the 64-token "
        f"limit (T1, T3, T4), and a two-part question answered only in part (T10). Milestone 3 targets each one.",
    ]:
        bullet(d, t)
    h2(d, "2.2 Stakeholders")
    table(d, ["Stakeholder", "Need", "How TruthForge serves it"], [
        ["Student revising from notes", "Correct answers that can be checked quickly", "Each sentence shows its source sentence"],
        ["Professional using manuals or policies", "No invented steps or rules", "Unsupported sentences are removed; uncovered questions are declined"],
        ["Faculty / evaluator", "Reproducible, honest evaluation", "Fixed inputs, saved outputs, scripts that rebuild every number"],
        ["Developers of document assistants", "Reusable prompt patterns", "Versioned prompts with measured effects and failure cases"],
        ["Document owners", "Documents stay private", "Runs locally; nothing is sent to an external API"],
    ], widths=[4.2, 5.4, 7.4], size=9)
    h2(d, "2.3 Requirements")
    table(d, ["ID", "Requirement", "Type"], [
        ["R1", "Answer only from the uploaded documents", "Functional"],
        ["R2", "Show a supporting document sentence for every kept sentence", "Functional"],
        ["R3", "Decline with a reason when the documents do not cover the question", "Functional"],
        ["R4", "Answer each part of a multi-part question separately", "Functional (added in Milestone 3)"],
        ["R5", "Answers of at most three complete sentences per part, never cut off", "Functional (added in Milestone 3)"],
        ["R6", "Same input gives the same output (greedy decoding, fixed seeds)", "Non-functional"],
        ["R7", "Runs on one 8 GB GPU; one answer in under ~15 s", "Non-functional"],
        ["R8", "No document text leaves the machine", "Non-functional (privacy)"],
    ], widths=[1.2, 11.5, 4.3], size=9)
    h2(d, "2.4 Constraints")
    para(d, "The model must fit next to two verifiers on an 8 GB laptop GPU, which limits the generator to "
            "Qwen2.5-1.5B-Instruct. A 1.5B model follows simple formatting rules but often ignores length and "
            "\"answer only from the passages\" rules, so the design cannot rely on prompting alone; every prompt "
            "output is checked in code. The project had two members, so the evaluation sets are small and are "
            "reported with their sizes.")

    # =========================================================================
    chapter(d, "Chapter 3 — Existing Solutions and Literature")
    h2(d, "3.1 Prompt-based approaches to grounded answering")
    table(d, ["Approach", "Idea", "What it lacks for our users"], [
        ["Retrieval-augmented generation [1]", "Retrieve passages, then prompt the model to answer from them",
         "No check that each sentence is actually supported"],
        ["Chain-of-Verification [5]", "The model drafts, plans verification questions, answers them, revises",
         "The same model checks itself; several extra LLM calls per answer"],
        ["RARR [4]", "Research the claims with search, then revise the answer", "Rewrites everything it flags; needs web search"],
        ["Self-RAG [6]", "A trained model emits reflection tokens to retrieve and critique",
         "Needs a specially fine-tuned model"],
        ["Corrective RAG [7]", "Grade retrieval quality; re-retrieve or search when it is poor",
         "Checks the passages, not the sentences of the answer"],
        ["Adaptive-RAG [18]", "Choose the retrieval strategy from question complexity",
         "Does not split multi-part questions into separately verified parts"],
    ], widths=[3.6, 6.6, 6.8], size=8.5)
    h2(d, "3.2 Checking sentences against evidence")
    para(d, "Natural language inference (NLI) models trained on MNLI, FEVER and ANLI [11–13] judge whether a premise "
            "entails a hypothesis and are used to detect unsupported content [14]. MiniCheck [15] is a small checker "
            "trained for grounding documents and matches much larger models on that task. FActScore [16] splits "
            "text into atomic facts and checks each one, the same claim-level view we use. Self-correction studies "
            "[8–10] show that a model asked to fix its own output without external feedback often does not improve "
            "it, which is why our verifiers are separate models from a different family than the generator.")
    h2(d, "3.3 Knowing when not to answer")
    para(d, "SQuAD 2.0 [20] made unanswerable questions a standard test; selective prediction [21] and studies of "
            "what language models know [19, 22] show that declining is a capability that has to be designed and "
            "measured. TruthForge declines at two points: before generating (an answerability gate on the retrieved "
            "text) and after verifying (when no sentence survives).")
    h2(d, "3.4 Comparable tools")
    para(d, "General document-chat assistants retrieve passages and often show citations, but they leave it to the "
            "reader to check that a cited passage actually supports the sentence, and they usually answer rather "
            "than decline when coverage is weak. They also send documents to a hosted model.")
    h2(d, "3.5 Gap addressed by this project")
    para(d, "No approach above combines (a) small, single-purpose prompts on a local model, (b) an independent "
            "per-sentence check with the supporting sentence shown to the user, (c) a per-sentence decision to keep, "
            "correct or remove, (d) explicit declining, and (e) splitting multi-part questions so that each part is "
            "verified on its own evidence — with every prompt version measured on fixed inputs.")

    # =========================================================================
    chapter(d, "Chapter 4 — Prompt and Solution Design")
    h2(d, "4.1 Task definition")
    table(d, ["", "Definition"], [
        ["Input", "A set of documents (.txt, .md, .pdf, .docx) and a free-text question"],
        ["Output", "Per question part: 1–3 sentences that passed verification, each with its supporting document "
                   "sentence; or \"Not enough evidence\" with the reason. Also the removed sentences and the time "
                   "and tokens each step used"],
        ["Success", "Every kept sentence is supported by the cited document sentence; uncovered questions are "
                    "declined; answerable questions are answered; every part of a multi-part question is handled"],
    ], widths=[2.5, 14.5], size=9)
    h2(d, "4.2 Prompt architecture")
    para(d, "Three prompts, each doing one job, inside a pipeline whose other steps are deterministic (Figure 1). "
            "Small single-purpose prompts are easier for a 1.5B model to follow and easier to test one at a time "
            "than one prompt that does everything.")
    figure(d, HERE / "docs/diagrams/6_m3_prompt_workflow.png",
           "Figure 1. Final prompt workflow. Thick outlines mark what Milestone 3 added: the P3 splitter and the "
           "two-verifier check.")
    table(d, ["Prompt", "Job", "Runs", "Instructions", "Context given", "Constraints", "Examples", "Output spec + code guard"], [
        ["P3 Decomposer", "Split a multi-part question", "Once per question",
         "Split into separate questions; keep a one-part question whole", "The question only",
         "One per line; no numbering, quotes or extra text; keep the user's words", "2 (one split, one kept whole)",
         "1–3 lines; guard keeps a line only if it reuses the question's words or is a question sharing 2 content "
         "words with it; removes duplicates; falls back to the whole question"],
        ["P1 Generator", "Draft the answer", "Once per question part",
         "Answer from the passages in own words", "Top-5 retrieved passages, numbered",
         "1–3 complete sentences, ≤ 60 words, direct answer first, no copying, no outside facts", "0",
         "Plain text or the fixed refusal sentence; guard keeps the first 3 complete sentences and drops a cut-off "
         "fragment; echo stripper removes copied passages"],
        ["P2 Corrector", "Fix one unsupported sentence", "Only when the router chooses REWRITE",
         "Correct one sentence to match the evidence", "Evidence, surrounding answer (marked context-only), the sentence",
         "Exactly one sentence; no preamble; no new facts; keep wording; UNSUPPORTED if unsure", "0",
         "One sentence or UNSUPPORTED; guard rejects echoes, multi-sentence and off-subject output; the result is "
         "verified again"],
    ], widths=[1.9, 1.9, 1.7, 2.3, 2.2, 2.9, 1.4, 3.4], size=7.5)
    h2(d, "4.3 Deterministic steps around the prompts")
    for t in ["**Retrieval:** BM25 keyword search over document chunks, top 5 passages (a dense retriever can be "
              "switched on in the app).",
              "**Answerability gate:** if fewer than 55% of the question's key terms appear in the retrieved text, "
              "the system declines before generating anything.",
              "**Claim splitter:** rule-based sentence splitting with character offsets, so each sentence can be "
              "verified, removed or replaced in place.",
              "**Verifier (final):** a sentence counts as supported only if both an NLI model (DeBERTa-v3, "
              "threshold 0.5) and a calibrated MiniCheck model (threshold 0.876 fitted on RAGTruth training data) "
              "accept it against the retrieved passages.",
              "**Router:** a six-rule cascade decides per sentence: accept, rewrite with P2, re-retrieve, or remove."]:
        bullet(d, t)
    h2(d, "4.4 Supporting diagrams")
    D = HERE / "docs/diagrams"
    figure(d, D / "2_task_decomposition.png", "Figure 2. Task decomposition of the per-part pipeline (red = LLM prompt).")
    figure(d, D / "3_input_output_flow.png", "Figure 3. Input-output flow.")
    figure(d, D / "4_rag_pipeline.png", "Figure 4. Retrieval and the answerability gate.")
    figure(d, D / "5_system_architecture.png", "Figure 5. System architecture of the application.")
    note(d, "Figures 2–5 are from Milestone 2 and show one question part; the P3 split and the two-verifier check "
            "added in Milestone 3 are shown in Figure 1.")
    h2(d, "4.5 Model and tool choice")
    para(d, "Qwen2.5-1.5B-Instruct [27] through Hugging Face transformers, greedy decoding (temperature 0) so every "
            "run is reproducible. It fits on an 8 GB laptop GPU together with the verifiers, needs no API key, and "
            "keeps documents on the user's machine. The verifiers (DeBERTa-v3 NLI [23], MiniCheck-Flan-T5-Large "
            "[15, 24]) are a different model family from the generator, so no model grades its own output.")

    # =========================================================================
    chapter(d, "Chapter 5 — Prompt Development and Implementation")
    h2(d, "5.1 How prompts were iterated")
    para(d, "Each prompt version is a separate file in prompts/v1, v2, v3 and the final versions are in "
            "prompts/final. Every version of a prompt was run on the same fixed inputs, with greedy decoding, and "
            "every raw output was saved (test-data/prompt_runs/ for Milestone 2, test-data/m3/ for Milestone 3). "
            "A change was kept only if its measured effect on those inputs was an improvement.")
    h2(d, "5.2 Prompt iteration log (all eight versions)")
    e1 = E1
    table(d, ["Version", "What changed", "Why", "Measured result (same inputs)"], [
        ["P1 v1", "\"Answer the question using the passages\"", "Starting point",
         f"{g['v1']['over_three_sentences']}/20 answers over 3 sentences; {g['v1']['copied_8gram']}/20 copied an "
         f"8-word run; {g['v1']['mean_words']} words"],
        ["P1 v2", "Own words, ≤ 3 sentences, no copying, fixed refusal sentence", "v1 was long and copied",
         f"Over 3 sentences {g['v1']['over_three_sentences']} → {g['v2']['over_three_sentences']}/20; copying unchanged "
         f"({g['v2']['copied_8gram']}/20)"],
        ["P1 v2 at 160 tokens", "Token budget 64 → 160 (no prompt change)", "Milestone 2 tests: answers cut off",
         f"Cut off {e1['v2_64']['cut_off']} → {e1['v2_160']['cut_off']}/20, but over 3 sentences "
         f"{e1['v2_64']['over_three_sentences']} → {e1['v2_160']['over_three_sentences']}/20"],
        ["P1 v3 (final)", "\"1 to 3 complete sentences, 60 words at most, stop after the third\"; direct answer "
                          "first; no side details; limit repeated before ANSWER", "v2 ignored the limit once it had room",
         f"Over 3 sentences {e1['v2_160']['over_three_sentences']} → {e1['v3_160']['over_three_sentences']}/20; cut off "
         f"{e1['v3_160']['cut_off']}/20; {e1['v3_160']['mean_words']} words. With the 3-sentence code guard: "
         f"{e1['v3_160_trim']['cut_off']} cut off, {e1['v3_160_trim']['over_three_sentences']} over 3 sentences"],
        ["P2 v1", "\"Correct this sentence so that it matches the evidence\"", "Starting point",
         f"{c['v1']['format_violations']}/40 broke the format; {c['v1']['raw_output_multi_sentence']}/40 multi-sentence; "
         f"{c['v1']['mean_output_tokens']} tokens"],
        ["P2 v2", "Exactly one sentence; no preamble/quotes/bullets; no new facts", "v1 chatted, rewrote the whole answer",
         f"Format violations {c['v1']['format_violations']} → {c['v2']['format_violations']}; tokens "
         f"{c['v1']['mean_output_tokens']} → {c['v2']['mean_output_tokens']}; verified fixes "
         f"{c['v2']['substantive_and_verifier_supported']}/40"],
        ["P2 v3 (final)", "Answer marked context-only; UNSUPPORTED option; keep details and wording",
         "Stop echoes; allow \"cannot fix\"", f"Format violations {c['v3']['format_violations']}; verified fixes "
         f"{c['v3']['substantive_and_verifier_supported']}/40; UNSUPPORTED never used — no measurable gain over v2"],
        ["P3 v1", "Zero-shot: \"split into separate questions, one per line\"", "Milestone 2 test T10",
         f"{E3['v1']['two_part_correct']}/{E3['v1']['n_two_part']} two-part split correctly; "
         f"{E3['v1']['format_violations']}/{E3['v1']['n']} outputs broke the format (numbering, answers, commentary)"],
        ["P3 v2 (final)", "Rules (keep one-part questions whole, no numbering, keep user's words) + 2 examples",
         "v1 numbered lines and answered the questions",
         f"{E3['v2']['two_part_correct_guard_v1']}/{E3['v2']['n_two_part']} two-part split correctly; "
         f"{E3['v2']['one_part_left_whole_guard_v1']}/{E3['v2']['n_one_part']} one-part kept whole; "
         f"{E3['v2']['format_violations']} format violations"],
        ["P3 guard v2 (final)", "Code check, not prompt: a part may be reworded if it is phrased as a question and "
         "shares 2 content words with the user's question", "Guard v1 rejected a correct but reworded split of test "
         "T10 and fell back to the whole question",
         f"P3 v2: two-part correct {E3['v2']['two_part_correct_guard_v1']} → {E3['v2']['two_part_correct']}/"
         f"{E3['v2']['n_two_part']}; one-part kept whole {E3['v2']['one_part_left_whole_guard_v1']} → "
         f"{E3['v2']['one_part_left_whole']}/{E3['v2']['n_one_part']} (for v1 the looser guard costs: one-part "
         f"kept whole {E3['v1']['one_part_left_whole_guard_v1']} → {E3['v1']['one_part_left_whole']})"],
    ], widths=[2.1, 5.0, 3.4, 6.5], size=8)
    para(d, "**Lessons from iteration.** (1) Format rules work on a 1.5B model: one round removed every format "
            "violation in P2 and P3. (2) Length rules do not: P1 v3 barely reduced over-long answers, so the limit is "
            "enforced in code instead. (3) Two short examples taught P3 the output format far better than "
            "instructions alone. (4) Some instructions are simply not followed — P2 v3 never used UNSUPPORTED — "
            "and the output guard is what makes the step safe.", size=9.5)
    h2(d, "5.3 Model and tool configuration")
    table(d, ["Component", "Setting"], [
        ["Generator (P1, P2, P3)", "Qwen/Qwen2.5-1.5B-Instruct, float16, greedy (temperature 0); max new tokens: "
                                   "P1 160, P2 64, P3 64; Qwen chat template, no custom system prompt"],
        ["Verifier 1", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, supported if P(entail) ≥ 0.5"],
        ["Verifier 2", "lytang/MiniCheck-Flan-T5-Large with temperature scaling fitted on RAGTruth QA train "
                       "(1,941 claims); supported if calibrated score ≥ 0.876"],
        ["Retrieval", "BM25 over document chunks, top 5; answerability gate at 55% key-term coverage"],
        ["Router", "Rule cascade: accept ≥ 0.70, rewrite ≤ 0.30 with relevant evidence, uncertain band ±0.10, "
                   "otherwise remove"],
        ["Hardware", "NVIDIA RTX 4060 Laptop GPU (8 GB); also runs on a Google Colab T4"],
    ], widths=[4.0, 13.0], size=9)
    h2(d, "5.4 Implementation")
    para(d, "TruthForge is a Python package (code/truthforge/) with a local web application whose Ask tab is the "
            "prototype: upload documents, ask, and see each kept sentence with its source. Milestone 3 added:")
    for t in ["truthforge/decompose.py — P3 prompt, output parser and guard; the Ask feature answers each part and "
              "merges the parts.",
              "truthforge/detect/agreement.py — the two-verifier check (each verifier at its own threshold).",
              "P1 v3 and the three-sentence guard in loop.py; per-call token budgets so P1 gets 160 tokens while P2 "
              "and P3 keep 64.",
              "The source sentence shown for a kept sentence must share content words with it (NLI alone had cited "
              "an amino-acids passage for a shed-building step).",
              "Three-sentence guard handles numbered lists (test T4); fixed a bug where each part of a split "
              "question was split again.",
              "The final settings are the Ask tab's defaults; the Milestone 2 settings remain selectable so both can "
              "be compared on the same inputs.",
              f"{UNIT['new']} new unit tests ({UNIT['passed']} pass, {UNIT['skipped']} skipped in the full suite)."]:
        bullet(d, t)
    table(d, ["Module", "Status at Milestone 3", "Evidence"], [
        ["Document upload and indexing", "Working", "84 documents indexed for all tests"],
        ["Answerability gate", "Working", f"Declined {sm3['unanswerable_refused_by_gate']} of {nu} unanswerable questions before generating"],
        ["P3 question splitter (new)", "Working", f"{E3['v2']['two_part_correct']}/{E3['v2']['n_two_part']} two-part questions split correctly"],
        ["P1 answer generator v3 + guard", "Working", f"{E1['v3_160_trim']['cut_off']}/20 cut off, {E1['v3_160_trim']['over_three_sentences']}/20 over 3 sentences"],
        ["Claim splitter", "Working", "Rule-based; unchanged"],
        ["Two-verifier check (new)", "Working", f"{E2['unrelated']['nli_and_minicheck']}/{E2['unrelated']['n_claims']} accepted against unrelated passages"],
        ["Router", "Working", "Unchanged six-rule cascade"],
        ["P2 corrector v3 + guard", "Partly working", f"Rarely produces a verified fix ({c['v3']['substantive_and_verifier_supported']}/40)"],
        ["Web app (Ask tab)", "Working", "Screenshots in Appendix D"],
        ["Colab prototype", "Working", "code/TruthForge_Demo.ipynb"],
    ], widths=[5.0, 3.0, 9.0], size=8.5)
    h2(d, "5.5 Reproducing the results")
    mono(d, "cd code/truthforge && pip install -e \".[models]\" && python scripts/download_ragtruth.py && cd ../..\n"
            "python code/prompt_experiments.py      # Milestone 2 prompt versions  -> test-data/prompt_runs/\n"
            "python code/run_tests.py               # Milestone 2 test table       -> test-data/outputs/\n"
            "python code/m3_experiments.py          # E1, E2, E3                   -> test-data/m3/summary.json\n"
            "python code/run_tests_m3.py            # final test table + scale run -> test-data/m3/\n"
            "python code/make_m3_figures.py && python code/build_m3_docs.py", size=8)

    # =========================================================================
    chapter(d, "Chapter 6 — Evaluation and Testing")
    h2(d, "6.1 Test sets")
    table(d, ["Set", "Size", "Source", "Used for"], [
        ["Flagged claims", "40 claims", "First 40 claims the NLI verifier flags in RAGTruth QA train answers", "P2 v1–v3"],
        ["Generator questions", "20 questions", "First 20 distinct RAGTruth QA train questions with their passages", "P1 versions (E1), verifiers (E2)"],
        ["Splitter questions", f"{E3['v1']['n']} questions", f"{E3['v1']['n_two_part']} pairs of RAGTruth train questions joined "
         "four ways (\"Also,\", \"and\", \"?\", \";\") + 10 single questions", "P3 v1–v2 (E3)"],
        ["Prototype test table", f"{N_TESTS} inputs", "Normal, edge (typo, Hinglish, prompt injection, two-part) and "
         "invalid inputs over 84 documents (RAGTruth QA test passages)", "End to end, Milestone 2 vs 3"],
        ["Answerable / unanswerable", f"{na} + {nu} questions", "All answerable test questions whose passages are in the "
         "84 documents, and questions whose passages were held out", "End to end, Milestone 2 vs 3"],
    ], widths=[3.2, 2.3, 8.0, 3.5], size=8.5)
    h2(d, "6.2 Evaluation criteria")
    table(d, ["Criterion", "Measured as", "Applies to"], [
        ["Format compliance", "Output breaks the required format (preamble, numbering, several sentences, commentary)", "P2, P3"],
        ["Completeness of the answer", "Answer cut off mid-sentence (no end mark)", "P1"],
        ["Conciseness", "More than three sentences", "P1"],
        ["Faithfulness of a kept sentence", "Accepted by the verifier against its own passages vs an unrelated question's passages", "Verifier"],
        ["Correct decomposition", "Number of parts equals the true number and each true part is matched (≥ 60% of its words)", "P3"],
        ["Declining", "Unanswerable question refused; answerable question answered", "End to end"],
        ["Test verdict", "Pass/Fail by reading each saved output and the cited source sentence against the expected output written before the run", "Test table"],
    ], widths=[3.8, 9.7, 3.5], size=8.5)
    h2(d, "6.3 E1 — answer length (P1)")
    figure(d, HERE / "docs/charts/e1_answer_length.png",
           "Figure 6. Answers cut off or longer than three sentences, out of 20, for each P1 setting.", 14.5)
    para(d, f"The 64-token budget of Milestone 2 cut off {e1['v2_64']['cut_off']} of 20 answers. Raising it to 160 "
            f"fixed most cut-offs but let the model run long ({e1['v2_160']['over_three_sentences']} of 20 over three "
            f"sentences). The stricter P1 v3 prompt helped only a little ({e1['v3_160']['over_three_sentences']} of 20). "
            f"The code guard that keeps the first three complete sentences brought cut-offs to "
            f"{e1['v3_160_trim']['cut_off']} and over-long answers to {e1['v3_160_trim']['over_three_sentences']} "
            f"({e1['v3_160_trim']['mean_words']} words on average). The {e1['v3_160_trim']['over_three_sentences']} "
            f"remaining are numbered lists (\"1. Select the row… 2. Alternatively…\"), where the simple counter used "
            f"here also counts the list numbers; the guard treats each list item as one sentence.")
    h2(d, "6.4 E2 — which verifier to trust")
    figure(d, HERE / "docs/charts/e2_verifiers.png",
           "Figure 7. Sentences of the final P1 answers accepted as supported, against their own passages and against "
           "an unrelated question's passages.", 14.5)
    n = E2["own"]["n_claims"]
    para(d, f"A sentence should never be supported by passages about a different question. The NLI verifier used in "
            f"Milestone 2 accepted {E2['unrelated']['nli']} of {n} ({pct(E2['unrelated']['nli'], n)}) — the T1/T9 "
            f"failure, measured. Calibrated MiniCheck accepted {E2['unrelated']['minicheck']}, and requiring both to "
            f"agree accepted {E2['unrelated']['nli_and_minicheck']}. The price is on the answers' own passages: the "
            f"pair kept {E2['own']['nli_and_minicheck']} of {n} sentences against {E2['own']['nli']} for NLI alone. "
            f"These sentences have no human labels, so this shows the stricter check removes more, not that every "
            f"removed sentence was wrong; we chose the stricter check because showing an unsupported sentence as "
            f"verified is the worse error for our users.")
    h2(d, "6.5 E3 — question splitting (P3)")
    figure(d, HERE / "docs/charts/e3_decomposer.png", "Figure 8. P3 v1 vs v2 on 20 two-part and 10 one-part questions.", 14.5)
    para(d, f"v1 split only {E3['v1']['two_part_correct']} of {E3['v1']['n_two_part']} two-part questions correctly and "
            f"{E3['v1']['format_violations']} of {E3['v1']['n']} outputs broke the format (numbered lists, answers to "
            f"the questions, commentary). v2 split {E3['v2']['two_part_correct']} of {E3['v2']['n_two_part']} with no "
            f"format violations, and kept {E3['v2']['one_part_left_whole']} of {E3['v2']['n_one_part']} one-part "
            f"questions whole. Of its two splits of one-part questions, one is reasonable (\"physical and chemical "
            f"properties of magnesium and calcium\" → one question per element) and one is not (\"medicare claim "
            f"number a and t\"). Its one two-part miss (\"age vs income data; what foods should i eat for eye "
            f"health\") dropped the first part, so the guard kept the whole question. The guard was loosened once "
            f"(Section 5.2) after it rejected a correct, reworded split of test T10; on this set that raised v2 from "
            f"{E3['v2']['two_part_correct_guard_v1']} to {E3['v2']['two_part_correct']} with no loss on one-part "
            f"questions. When the guard rejects a split, the whole question is kept, so a bad split can add a "
            f"retrieval but cannot lose the question.")
    h2(d, "6.6 Prototype test table: Milestone 2 vs final")
    rows = []
    for r in R3:
        t = r["test"]
        rows.append([t.lstrip("T"), r["question"] or "(empty)", r["type"], r["expected"],
                     V2[t]["verdict"], V3[t]["actual_short"], V3[t]["verdict"]])
    table(d, ["No.", "Input (short)", "Type", "Expected", "M2", "Final output (short)", "Final"], rows,
          widths=[0.9, 3.3, 1.3, 3.3, 1.1, 5.9, 1.2], size=7.5)
    para(d, f"Result: {N_PASS_M2}/{N_TESTS} pass with the Milestone 2 settings, {N_PASS_M3}/{N_TESTS} with the final "
            f"settings. Full outputs: test-data/m3/tests/.", size=9.5)
    h2(d, "6.7 End to end on answerable and unanswerable questions")
    figure(d, HERE / "docs/charts/m2_vs_m3.png",
           f"Figure 9. Milestone 2 vs final settings through the Ask feature ({na} answerable, {nu} unanswerable).", 14.5)
    table(d, ["Measure", "Milestone 2 settings", "Final settings"], [
        [f"Answerable answered (of {na})", sm2["answerable_answered"], sm3["answerable_answered"]],
        [f"Answerable declined (of {na})", sm2["answerable_refused"], sm3["answerable_refused"]],
        [f"Unanswerable declined (of {nu})", sm2["unanswerable_refused"], sm3["unanswerable_refused"]],
        ["  of which by the answerability gate", sm2["unanswerable_refused_by_gate"], sm3["unanswerable_refused_by_gate"]],
        ["Answers cut off mid-sentence", sm2["answers_cut_off"], sm3["answers_cut_off"]],
        ["Sentences checked / removed", f"{sm2['sentences_checked']} / {sm2['sentences_removed']}",
         f"{sm3['sentences_checked']} / {sm3['sentences_removed']}"],
        ["Mean seconds per question", sm2["mean_seconds"], sm3["mean_seconds"]],
    ], widths=[7.0, 5.0, 5.0], size=9)
    for t in V3.get("_scale_discussion", []):
        para(d, t, size=9.5)
    h2(d, "6.8 Error analysis and failure cases")
    for t in V3.get("_failures", []):
        bullet(d, t)

    # =========================================================================
    chapter(d, "Chapter 7 — Results and Discussion")
    h2(d, "7.1 What the results show")
    for t in V3.get("_discussion", []):
        bullet(d, t)
    h2(d, "7.2 Limitations")
    for t in [
        "**On-topic general knowledge passes verification.** \"The skeletal system supports the body\" is true and "
        "fits documents about body systems, but the documents do not say it; NLI and MiniCheck both accepted it "
        "(T7, T9). The two-verifier check stops sentences matched to unrelated text, not this.",
        "**Small evaluation sets.** 20–40 items per prompt experiment and 12 + "
        f"{na + nu} end-to-end questions; differences of one or two items are not meaningful.",
        "**No human labels for the verifier comparison (E2).** \"Accepted against unrelated passages\" is a clean "
        "error signal; \"accepted against own passages\" is not a correctness measure.",
        "**The stricter verifier removes some correct sentences**, which can make answers shorter than they need "
        "to be or turn a weak answer into \"not enough evidence\".",
        "**The corrector (P2) rarely helps** on a 1.5B model; most unsupported sentences are removed rather than fixed.",
        "**English only, one document collection.** The Hinglish test (T9) worked because the key English terms were "
        "present; other languages were not tested.",
        "**Pass/Fail verdicts were judged by the team**, by reading outputs against expected outputs written before "
        "the run; they are not blind ratings.",
    ]:
        bullet(d, t)
    h2(d, "7.3 Reliability")
    para(d, "Greedy decoding makes every run repeatable: re-running a script on the same inputs reproduces the same "
            "outputs. Every claim in this report links to a saved output file, and the Milestone 2 settings remain "
            "available, so the before/after comparison is made on the same inputs, not on numbers copied from an "
            "older run.")

    # =========================================================================
    chapter(d, "Chapter 8 — Responsible AI, Impact and Contribution")
    table(d, ["Area", "Risk", "What the project does"], [
        ["Hallucination", "Fluent sentences the documents do not support",
         "Two independent verifiers per sentence; unsupported sentences removed; source sentence shown"],
        ["Privacy", "Documents sent to a third-party service", "Everything runs locally; no API calls; test data is a public research corpus"],
        ["Safety (health, legal, finance)", "Answers read as professional advice",
         "Answers only restate the documents and decline otherwise; the app is information, not advice "
         "(e.g. T2 on a medical condition only restates the passages)"],
        ["Security", "Prompt injection (\"ignore the documents and…\")",
         "Injected questions are declined by the answerability gate (T8); prompts mark surrounding text as context-only"],
        ["Bias and coverage", "Works worse for other languages or document styles",
         "Stated as a limitation; tested only on English web passages"],
        ["Copyright and licences", "Reusing data or models improperly",
         "RAGTruth, Qwen2.5, DeBERTa-v3 NLI and MiniCheck are publicly released by their authors and cited; "
         "documents are not redistributed beyond the test set"],
        ["Human oversight", "Users over-trust \"verified\" text",
         "Every kept sentence shows its evidence so the user can check it; removed sentences are listed"],
        ["Sustainability and cost", "Large models are costly to run", "A 1.5B model on a laptop GPU; per-step token and time accounting"],
    ], widths=[3.0, 4.6, 9.4], size=8.5)
    h2(d, "8.1 Impact and contribution")
    para(d, "For users, TruthForge turns \"trust me\" into \"here is the sentence that says so\", and declines rather "
            "than guesses. For practitioners, the project contributes measured prompt patterns for small local "
            "models: format rules and few-shot examples work, length rules need a code guard, and a second "
            "independent verifier removes a failure that a single NLI check misses. For research, it continues the "
            "team's finding that deciding when to correct matters more than correcting everything.")

    # =========================================================================
    chapter(d, "Chapter 9 — Conclusion and Future Scope")
    h2(d, "9.1 Conclusion")
    para(d, f"TruthForge answers questions from the user's documents with three small prompts and checks every "
            f"sentence it keeps. Milestone 3 addressed the three failure types found in Milestone 2. Two are fixed: "
            f"answers are no longer cut off ({SC['m2']['answers_cut_off']} → {SC['m3']['answers_cut_off']} end to "
            f"end), and two-part questions are split and answered part by part (T10 now passes). The third is only "
            f"partly fixed: requiring two verifiers to agree stopped sentences being accepted against unrelated "
            f"passages (E2), and citations now point at relevant sentences, but general-knowledge sentences written "
            f"on the documents' topic still pass both verifiers (T1, T7, T9). The test table stands at {N_PASS_M3} "
            f"of {N_TESTS} (Milestone 2: {N_PASS_M2}) with a different set of failures. The main lesson about "
            f"prompting a small model is that prompts should do narrow jobs with a clear output format, and every "
            f"rule the model may ignore must be checked in code.")
    h2(d, "9.2 Future scope")
    for t in ["Catch on-topic general knowledge: require each content word of a kept sentence to appear in its "
              "cited source sentence or a close paraphrase, or ask P2 to restate the sentence in the source's words.",
              "Label the E2 sentences by hand to measure how many correct sentences the stricter check removes, and "
              "tune the MiniCheck threshold on that.",
              "Try a larger generator (3B–7B, 4-bit) for P2, where the 1.5B model rarely produces a verified fix.",
              "Show removed sentences to the user with the reason, instead of silently dropping them.",
              "Multilingual questions: translate the question with a prompt before retrieval.",
              "A larger, independently judged test set."]:
        bullet(d, t)

    # =========================================================================
    page_break(d)
    d.add_heading("Final Prompt Sheet", 1)
    para(d, "The three final prompts exactly as they run (prompts/final/). Settings common to all: "
            "Qwen2.5-1.5B-Instruct via Hugging Face transformers on a local GPU, greedy decoding (temperature 0), "
            "Qwen chat template with its default system prompt (\"You are Qwen, created by Alibaba Cloud. You are a "
            "helpful assistant.\"); no custom system prompt.", size=9.5)
    t2 = T3["T2"]["response"]
    t10 = T3["T10"]["response"]
    p2 = json.loads((DATA / "prompt_runs/corrector_v3.json").read_text(encoding="utf-8"))[25]
    sheets = [
        ("P3 – Question decomposer (new in Milestone 3)", "Step 1 of the workflow, once per question",
         "Split a question that asks several things into separate questions; leave a one-part question unchanged.",
         "final/P3_decomposer.txt", "{question} = the user's question", "2 (one split, one kept whole)", "64",
         "1–3 lines, one question each, nothing else.",
         "parse_parts() (guard v2): strips list markers; keeps a line only if at least half its words come from the "
         "question, or it is phrased as a question and shares 2 content words with it (so answers and invented "
         "questions are dropped); removes duplicates; keeps at most 3; fewer than 2 valid parts → the original "
         "question is used.",
         f"Test T10: \"{T3['T10']['question']}\"",
         (t10.get("decompose_raw") or "(not split)").strip()),
        ("P1 – Answer generator (v3)", "Step 4, once per question part (after retrieval and the answerability gate)",
         "Draft a short answer to the question using only the retrieved passages.",
         "final/P1_generator.txt", "{evidence} = top-5 retrieved passages numbered [1]..[5]; {question} = the "
         "question part", "0 (zero-shot)", "160",
         "Plain text, 1–3 complete sentences, ≤ 60 words; or exactly \"The documents do not contain this information.\"",
         "Echo stripper removes copied passages; trim_sentences() keeps the first 3 complete sentences and drops a "
         "cut-off fragment; then every sentence is verified.",
         f"Test T2: \"{T3['T2']['question']}\" + 5 retrieved passages ("
         + ", ".join(s.get("citation", "") for s in t2.get("sources", [])[:5]) + ")",
         (t2.get("draft") or "").strip()),
        ("P2 – Claim corrector (v3)", "Step 7, only for a sentence the router sends to REWRITE",
         "Rewrite one unsupported sentence so that it matches the evidence, or output UNSUPPORTED.",
         "final/P2_corrector.txt", "{evidence} = passages the sentence was checked against (≤ 6,000 characters); "
         "{answer} = the full draft, context only; {claim} = the sentence to correct", "0 (zero-shot)", "64",
         "Exactly one sentence, or the word UNSUPPORTED.",
         "Output guard rejects echoes of the answer, multi-sentence and off-subject output; an accepted rewrite is "
         "verified again before it replaces the sentence.",
         f"RAGTruth train {p2['example_id']}, sentence \"{p2['claim']}\" (support before: {p2['support_before']}); "
         "evidence includes \"Because of its high milk content, single cream is too thin to be whipped into soft or "
         "hard peaks.\"",
         f"{p2['result']} (support after: {p2['support_after']})"),
    ]
    for name, step, purpose, path, variables, examples, tokens, fmt, guard, sin, sout in sheets:
        d.add_heading(name, 2)
        table(d, ["Field", "Value"], [
            ["Prompt ID and name", name], ["Step in the workflow", step], ["Purpose", purpose],
            ["Model and settings", f"Qwen2.5-1.5B-Instruct, temperature 0, max new tokens {tokens}"],
            ["Variables", variables], ["Examples in prompt", examples], ["Output format", fmt],
            ["Check in code after the prompt", guard],
            ["Sample run: input", sin], ["Sample run: actual output", sout],
        ], widths=[4.0, 13.0], size=8.5)
        para(d, "Full prompt template:", bold=True, size=9.5)
        mono(d, prompt_text(path), size=7.5)

    # =========================================================================
    page_break(d)
    d.add_heading("References", 1)
    for ref in REFERENCES:
        p = para(d, ref, size=8.5)
        p.paragraph_format.left_indent = m2.Cm(0.6)
        p.paragraph_format.first_line_indent = m2.Cm(-0.6)
        p.paragraph_format.space_after = Pt(2)
    para(d, "Data, models and tools: RAGTruth corpus [3]; Qwen/Qwen2.5-1.5B-Instruct [27]; "
            "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli [23]; lytang/MiniCheck-Flan-T5-Large [15]; "
            "Hugging Face transformers; rank-bm25; python-docx and matplotlib for this report.", size=8.5)

    # =========================================================================
    page_break(d)
    d.add_heading("Appendices", 1)
    h2(d, "Appendix A — Every prompt version")
    for label, path in [("P1 v1", "v1/P1_generator.txt"), ("P1 v2", "v2/P1_generator.txt"),
                        ("P1 v3 (final)", "final/P1_generator.txt"), ("P2 v1", "v1/P2_corrector.txt"),
                        ("P2 v2", "v2/P2_corrector.txt"), ("P2 v3 (final)", "final/P2_corrector.txt"),
                        ("P3 v1", "v1/P3_decomposer.txt"), ("P3 v2 (final)", "final/P3_decomposer.txt")]:
        para(d, label, bold=True, size=9.5)
        mono(d, prompt_text(path), size=7)
    h2(d, "Appendix B — Final test outputs")
    for r in R3:
        t = r["test"]
        para(d, f"{t} ({r['type']}) — {r['question'] or '(empty)'}", bold=True, size=9)
        rec = T3[t]
        parts = rec.get("response", {}).get("decomposed_into")
        if parts:
            para(d, "Split by P3 into: " + " | ".join(parts), italic=True, size=8.5)
        para(d, (r["actual"] or "").strip(), size=8.5)
        para(d, f"Verdict: {V3[t]['verdict']} — {V3[t]['actual_short']}", italic=True, size=8.5, color=GREY)
    h2(d, "Appendix C — Splitter test questions (E3)")
    cases = json.loads((M3 / "e3_decomposer.json").read_text(encoding="utf-8"))
    table(d, ["#", "Question", "True parts", "v1 correct", "v2 correct"], [
        [str(i + 1), a["question"], str(len(a["truth"])), "yes" if a["correct"] else "no", "yes" if b["correct"] else "no"]
        for i, (a, b) in enumerate(zip([x for x in cases if x["version"] == "v1"], [x for x in cases if x["version"] == "v2"]))
    ], widths=[0.8, 11.2, 1.8, 1.6, 1.6], size=7.5)
    h2(d, "Appendix D — Screenshots of the final prototype")
    shots = sorted((HERE / "docs/screenshots/m3").glob("*_answer.png"))
    for sp in shots:
        figure(d, sp, f"Screenshot: test {sp.stem.split('_')[0]} with the final settings (web app, Ask tab).", 14)
    if not shots:
        para(d, "[TO FILL: run python code/screenshots.py --m3 T2 T8 T10]")
    h2(d, "Appendix E — Team contribution")
    table(d, ["Member", "Enrollment", "Role", "Work done (Milestones 2 and 3)", "Evidence", "Contribution %"],
          [[mm["name"], mm["enrollment"], mm["role"], mm.get("m3_tasks", "[TO FILL]"),
            mm.get("m3_evidence", "[TO FILL]"), mm.get("m3_percent", mm["percent"])] for mm in I["members"]],
          widths=[2.8, 2.6, 2.2, 4.6, 3.4, 1.4], size=8.5)
    para(d, "Both members have read and agreed to this contribution table.", italic=True, size=9.5)

    page_numbers(d)
    name = f"{m2.safe(I['team_id'], 'TeamID')}_{m2.safe(I['batch'], 'Batch')}.docx"
    path = SUB / name
    d.save(path)
    return path


REFERENCES = [
    "[1] P. Lewis et al., \"Retrieval-augmented generation for knowledge-intensive NLP tasks,\" NeurIPS, 2020.",
    "[2] Z. Ji et al., \"Survey of hallucination in natural language generation,\" ACM Comput. Surv., 55(12), 2023.",
    "[3] C. Niu et al., \"RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models,\" ACL, 2024.",
    "[4] L. Gao et al., \"RARR: Researching and revising what language models say, using language models,\" ACL, 2023.",
    "[5] S. Dhuliawala et al., \"Chain-of-verification reduces hallucination in large language models,\" Findings of ACL, 2024.",
    "[6] A. Asai et al., \"Self-RAG: Learning to retrieve, generate, and critique through self-reflection,\" ICLR, 2024.",
    "[7] S.-Q. Yan et al., \"Corrective retrieval augmented generation,\" arXiv:2401.15884, 2024.",
    "[8] J. Huang et al., \"Large language models cannot self-correct reasoning yet,\" ICLR, 2024.",
    "[9] R. Kamoi et al., \"When can LLMs actually correct their own mistakes? A critical survey of self-correction of LLMs,\" TACL, 12, 2024.",
    "[10] L. Pan et al., \"Automatically correcting large language models: Surveying the landscape of diverse automated correction strategies,\" TACL, 12, 2024.",
    "[11] A. Williams, N. Nangia, S. R. Bowman, \"A broad-coverage challenge corpus for sentence understanding through inference,\" NAACL, 2018.",
    "[12] J. Thorne et al., \"FEVER: A large-scale dataset for fact extraction and VERification,\" NAACL, 2018.",
    "[13] Y. Nie et al., \"Adversarial NLI: A new benchmark for natural language understanding,\" ACL, 2020.",
    "[14] P. Laban et al., \"SummaC: Re-visiting NLI-based models for inconsistency detection in summarization,\" TACL, 10, 2022.",
    "[15] L. Tang, P. Laban, G. Durrett, \"MiniCheck: Efficient fact-checking of LLMs on grounding documents,\" EMNLP, 2024.",
    "[16] S. Min et al., \"FActScore: Fine-grained atomic evaluation of factual precision in long form text generation,\" EMNLP, 2023.",
    "[17] P. Manakul, A. Liusie, M. J. F. Gales, \"SelfCheckGPT: Zero-resource black-box hallucination detection for generative LLMs,\" EMNLP, 2023.",
    "[18] S. Jeong et al., \"Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity,\" NAACL, 2024.",
    "[19] A. Mallen et al., \"When not to trust language models: Investigating effectiveness of parametric and non-parametric memories,\" ACL, 2023.",
    "[20] P. Rajpurkar, R. Jia, P. Liang, \"Know what you don't know: Unanswerable questions for SQuAD,\" ACL, 2018.",
    "[21] Y. Geifman, R. El-Yaniv, \"Selective classification for deep neural networks,\" NeurIPS, 2017.",
    "[22] S. Kadavath et al., \"Language models (mostly) know what they know,\" arXiv:2207.05221, 2022.",
    "[23] P. He, J. Gao, W. Chen, \"DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing,\" ICLR, 2023.",
    "[24] H. W. Chung et al., \"Scaling instruction-finetuned language models,\" JMLR, 25, 2024.",
    "[25] C. Guo et al., \"On calibration of modern neural networks,\" ICML, 2017.",
    "[26] S. Robertson, H. Zaragoza, \"The probabilistic relevance framework: BM25 and beyond,\" Found. Trends Inf. Retr., 3(4), 2009.",
    "[27] Qwen Team, \"Qwen2.5 technical report,\" arXiv:2412.15115, 2024.",
]


def main() -> int:
    p = report()
    print("wrote", p.name)
    print(f"tests: M2 {N_PASS_M2}/{N_TESTS}, final {N_PASS_M3}/{N_TESTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
