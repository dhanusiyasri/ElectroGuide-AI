# ElectroGuide AI

ElectroGuide AI is an evidence-grounded electronics learning assistant. It answers questions from two local Fiore textbooks, shows supporting excerpts and original PDF pages, and provides a separate, unit-aware calculator for common ideal-circuit equations.

![ElectroGuide AI architecture](docs/architecture.svg)

## What it does

- Searches **1,576** processed chunks from **859** textbook PDF pages.
- Uses dense BGE embeddings with FAISS, BM25 lexical retrieval, weighted reciprocal-rank fusion, and BGE cross-encoder reranking.
- Grounds Gemini-generated explanations in retrieved text. Each accepted claim must include an exact quote verified against its source chunk.
- Returns a safe insufficient-evidence response when evidence is weak or a model response fails citation validation.
- Calculates 19 supported ideal-circuit formulae locally with SymPy and Pint.
- Provides a Streamlit interface with a book assistant, circuit laboratory, textbook-page viewer, and read-only research dashboard.

## Architecture

The system deliberately keeps retrieval, generation, and numerical computation separate:

1. A question is routed either to the local numerical assistant or to the textbook RAG pipeline.
2. The RAG pipeline retrieves candidates using dense and lexical search, fuses their ranks (80% semantic, 20% lexical), preserves strong semantic candidates, reranks up to 15 candidates with a cross-encoder and rank fusion, and selects the best five passages with page-aware diversity.
3. Gemini receives only selected evidence. Its JSON response is accepted only if every cited quotation is present in the corresponding source chunk.
4. The UI presents validated answers, quotes, textbook references, and optional original-page previews.

See [the full architecture diagram](docs/architecture.svg).

## Requirements

- Python 3.11 (tested with 3.11.8 on Windows; other versions are not validated)
- The two source PDFs placed in `data/textbooks/` (not included in this repository)
- Local model directories at `models/bge-small-en-v1.5/` and `models/bge-reranker-base/` (not included)
- A Gemini API key for generated textbook explanations. Retrieval and calculator evaluation do not call Gemini.

## Setup

```powershell
git clone https://github.com/dhanusiyasri/ElectroGuide-AI.git EDIO_Project
cd EDIO_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Configure Gemini

Edit `.env` locally and set `GEMINI_API_KEY` to your own key from [Google AI Studio](https://aistudio.google.com/apikey). The tested configuration uses `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite` and `RERANK_MIN_SCORE=0.1`. Check model availability for your account. Never commit `.env` or a real API key.

### Prepare the source textbooks

Create the input directory:

```powershell
New-Item -ItemType Directory -Force data/textbooks
```

Obtain the two original challenge PDFs supplied by EDIO and place them here with the exact filenames:

```text
data/textbooks/
  Fiore_DC_Electrical_Circuit_Analysis.pdf
  Fiore_Semiconductor_Devices.pdf
```

| Textbook | Version | PDF pages | Chunks |
| --- | --- | ---: | ---: |
| DC Electrical Circuit Analysis: A Practical Approach | 1.0.14 | 374 | 723 |
| Semiconductor Devices: Theory and Application, 2E | 2.0.10 | 485 | 853 |

Use the same editions for evaluation; different PDF editions may shift page numbers. The optional Electronics Reference Pack is not used in the evaluated corpus.

### Download and verify the local models

```powershell
python src/download_models.py
```

This prepares `models/bge-small-en-v1.5/` (384-dimensional embeddings) and `models/bge-reranker-base/` (cross-encoder). Initial downloads require internet access. The project was tested using an RTX 4050 Laptop GPU with CUDA; retrieval also has a CPU device path.

**Setup verification note:** A subsequent model setup run saved both models and passed the embedding check, but its reranker relevance assertion failed. Do not ignore this failure or assume the saved model is valid. Check the installed model and the test's query/passage pairing before proceeding; verify the saved model with the smoke test below. The reported benchmark results precede this model setup rerun and have not yet been revalidated against the newly saved model.

### Process textbooks and build the FAISS index

After model setup is verified, run from the repository root:

```powershell
python src/process_books.py
python src/retrieval.py --build
```

Expected output for the original PDFs: 859 total pages, 831 indexed pages, 1,576 chunks and a FAISS index with 1,576 vectors of dimension 384. The latest rebuild produced these counts successfully. Generated files include `data/processed/chunks.jsonl`, `data/processed/pages.jsonl`, `data/processed/processing_report.json`, `indexes/textbooks.faiss` and `indexes/manifest.json`.

Verify the saved reranker through the actual application retrieval path:

```powershell
python src/retrieval.py --query "Explain Ohm's law" --mode advanced
```

Inspect the returned passages and scores for relevance. Re-run the retrieval benchmarks after any model replacement; do not overwrite archived results. The textbooks, model weights, processed corpus and indexes are intentionally excluded from Git.

## Run the application

```powershell
python -m streamlit run app.py
```

Open the local address printed by Streamlit. The application has four views:

- **Book assistant** — grounded textbook Q&A and citation previews.
- **Circuit laboratory** — local, unit-aware ideal-circuit calculations and RC plots.
- **Textbook library** — original PDF-page viewer.
- **Research evaluation** — saved retrieval experiment metrics and failure analysis.

## Validation

```powershell
python -m pytest tests -v
python -m compileall -q src tests evaluation app.py
python -m pip check
```

Reported local audit: **21/21 calculator tests passed**, syntax compilation passed, and `pip check` reported no broken requirements.

## Retrieval experiments

Evaluation uses a labelled supporting-PDF-page retrieval measure. It does not measure overall chatbot answer correctness, and generation latency is excluded from the timing metrics.

### Baseline vs improved retrieval (Hit Rate@5)

| Experiment | Vector-only | Hybrid | Advanced |
| --- | ---: | ---: | ---: |
| Initial development | 93.33% (14/15) | 60.00% (9/15) | 86.67% (13/15) |
| Optimized development | 93.33% (14/15) | 86.67% (13/15) | 93.33% (14/15) |
| Independent holdout | 100% (15/15) | 100% (15/15) | 100% (15/15) |

### Holdout ranking and latency

| Metric | Vector-only | Hybrid | Advanced |
| --- | ---: | ---: | ---: |
| Hit Rate@5 | 100% | 100% | 100% |
| Hit Rate@1 | 80.00% | 93.33% | 86.67% |
| MRR@5 | 0.8889 | 0.9556 | 0.9111 |
| Mean retrieval latency | 44.7 ms | 58.9 ms | 280.9 ms |
| Median retrieval latency | 44.5 ms | 61.7 ms | 274.6 ms |
| P95 retrieval latency | 63.8 ms | 70.1 ms | 332.6 ms |

The optimized hybrid method improved development Hit Rate@5 by 26.67 percentage points; advanced retrieval improved by 6.67 percentage points and matched the vector baseline. On the holdout, hybrid achieved the best first-result accuracy and MRR, while vector-only was fastest. Reranking did not improve every metric. These are measured retrieval results, not chatbot accuracy.

The study contains 30 unique questions and 135 query-mode evaluations across three runs (15 questions × 3 modes × 3 runs). Hit Rate@5 counts a question as a hit if an expected textbook and PDF page occurs in its first five retrieved passages. MRR@5 averages the reciprocal rank of the first matching page, assigning zero to misses.

The development questions informed the retrieval changes. The independent holdout contains 15 separately saved questions and is the appropriate result for describing final measured holdout performance. Results and per-question details are in [`evaluation/`](evaluation/).

Preserved results are in `evaluation/initial_experiment/`, `evaluation/optimized_experiment/` and `evaluation/holdout_experiment/`. The initial and optimized directories also preserve the retrieval implementation used for those experiments. The active scripts below evaluate the current retrieval implementation; they do not automatically restore the original one. Back up existing output files before running, because the scripts overwrite their respective result files.

```powershell
python evaluation/evaluate.py
python evaluation/evaluate_holdout.py
```

## Safety and limitations

- Generated explanations require a working Gemini API key and network connection.
- The assistant answers only from the supplied textbook evidence; a valid citation is not a guarantee of complete semantic coverage.
- The calculator supports only its allowlisted ideal-circuit formulas. It is not a general circuit simulator.
- The benchmark is small and textbook-derived; it should not be treated as a claim of general retrieval superiority.
- Some corpus section metadata is known to be imperfect; citations identify the textbook title and original PDF page.

## Repository hygiene

`.env`, virtual environments, source PDFs, generated chunks, FAISS indexes, and downloaded model weights are excluded through `.gitignore`. `.env.example` contains configuration keys but no secret values.

## Project structure

```text
app.py                         Streamlit application
src/retrieval.py               Dense, BM25, fused, and reranked retrieval
src/rag_pipeline.py            Evidence-gated Gemini generation
src/calculator.py              Local SymPy + Pint circuit calculator
src/numerical_assistant.py     Question routing for calculation and RAG
src/research_dashboard.py      Experiment-results dashboard
evaluation/                    Scripts, saved metrics, and per-question results
tests/                         Calculator test suite
docs/architecture.svg          System architecture diagram
```

## Future work

Circuit image understanding, multilingual support, a component database, quizzes and broader numerical problem coverage are future enhancements, not current features.

## License and textbook notice

This repository does not redistribute the Fiore textbooks, pretrained model weights, generated corpus, or indexes. Obtain and use those resources only under their applicable licences and terms.

