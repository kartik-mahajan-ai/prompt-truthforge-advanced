# TruthForge: Verified Answers from Your Documents

SCSE4041 Mini Project · Milestone 3 (final) · Team TruthForge (PE-B01-34)

TruthForge answers a question **only from the documents you give it**, checks every sentence of its own
answer against those documents, removes or corrects sentences that are not supported, and says
**"Not enough evidence"** when the documents do not cover the question.

**Prototype (Colab):** https://colab.research.google.com/github/kartik-mahajan-ai/prompt-truthforge-advanced/blob/main/code/TruthForge_Demo.ipynb  
**Final video:** https://youtu.be/c-Qg6TPPQ58  
**Final report and slides:** `submit/PE-B01-34_B01-12.pdf`, `submit/PE-B01-34_B01-12_Slides.pdf`

## Team
- Kartik Mahajan (S24CSEU0640) – team leader
- Aaditya Goel (S24CSEU0614)

## How to open and run it
- **Colab (easiest):** open `code/TruthForge_Demo.ipynb` in Google Colab, choose Runtime → Change runtime type → T4 GPU,
  then Runtime → Run all. The last cell opens a form where you can type your own question.
- **Locally (Windows/Linux, NVIDIA GPU):** the TruthForge code is in `code/truthforge/`.
  ```bash
  cd code/truthforge
  pip install -e ".[models]"
  python scripts/download_ragtruth.py      # RAGTruth data (35 MB) into code/truthforge/data/raw/
  python -m truthforge.ui --open           # web app; use the Ask tab
  ```
- **Re-running the experiments** (from the top of this folder, after the steps above):
  - Milestone 2: `python code/prompt_experiments.py`, `python code/run_tests.py`
  - Milestone 3: `python code/m3_experiments.py` (E1–E3), `python code/run_tests_m3.py` (final test table +
    Milestone 2 vs 3 end to end), `python code/screenshots.py --m3 T2 T8 T10`
- **Rebuilding the final report and slides:** fill `submit/team_info.json`, then
  `python code/make_m3_figures.py && python code/build_m3_docs.py && python code/build_m3_slides.py` and
  `powershell -File code/export_pdfs.ps1 -Only "PE-B01-34_B01-12*"` (needs Microsoft Word and PowerPoint).

## Prompts
Three final prompts on Qwen2.5-1.5B-Instruct (greedy): `prompts/final/P3_decomposer.txt` (splits a multi-part
question; 64 tokens), `prompts/final/P1_generator.txt` (drafts the answer; 160 tokens, then at most 3 complete
sentences are kept) and `prompts/final/P2_corrector.txt` (rewrites one unsupported sentence; 64 tokens). Older
versions are in `prompts/v1`, `v2`, `v3`. A sentence is kept only if NLI and calibrated MiniCheck both accept it.

## Folder contents
| Folder | Contents |
|---|---|
| `prompts/` | v1, v2, v3 and final prompt versions, one `.txt` per prompt |
| `code/` | Colab notebook (prototype), `run_tests.py`, `prompt_experiments.py`, `screenshots.py`, diagram and report builders |
| `code/truthforge/` | the TruthForge system itself (Python package, scripts, unit tests) |
| `test-data/` | the 84 test documents; Milestone 2 runs (`results.csv`, `verdicts.json`, `outputs/`, `prompt_runs/`); Milestone 3 runs in `m3/` |
| `docs/` | diagrams, charts, screenshots (`screenshots/m3/` for the final app) |
| `submit/` | Milestone 2 PDFs; final report `PE-B01-34_B01-12.pdf` and slides `PE-B01-34_B01-12_Slides.pdf` |

## Results
- Milestone 2: 12 tests (6 edge, 2 invalid): 9 pass, 3 fail (`test-data/verdicts.json`).
- Milestone 3 (final settings): 9 pass, 3 fail (`test-data/m3/verdicts.json`); the two-part question (T10) now
  passes; T1, T7, T9 keep on-topic general-knowledge sentences that both verifiers accept.
- End to end on 13 answerable + 22 unanswerable questions: answers cut off 9 → 0; answered 12/13 and declined
  18/22 in both settings (`test-data/m3/scale.json`).
- Prompt iteration: P2 v1 → v2 format violations 5 → 0 of 40; P3 v1 → v2 two-part questions split correctly
  7 → 18 of 20 (19 with guard v2); P1 v3 + trim guard: 0 of 20 cut off (64-token v2: 19).
