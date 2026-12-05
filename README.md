# Construction Site Safety — OSHA Accident Narrative Extraction

Structured extraction and evaluation pipeline for OSHA construction-accident narratives (2015–2017). Raw incident text is mapped into four safety fields (`primary_cause`, `work_activity`, `equipment_involved`, and `missing_control`) using a lightweight local CPU pipeline (`pandas` + `scikit-learn`) and an optional Google Colab LLM extractor.

## Extracted Schema

| Field | Description | Values / Format |
|---|---|---|
| `primary_cause` | Initiating injury event | `Fall from height`, `Struck-by object/equipment`, `Caught-in/between`, `Electrocution`, `Trench/collapse`, `Overexertion/Heat`, `Other` |
| `work_activity` | Task underway during incident | Concise lowercase verb–noun phrase (e.g., `roofing`, `trench excavation`) |
| `equipment_involved` | Equipment directly involved | Item name (e.g., `ladder`, `scaffold`, `crane`), `none`, or `not stated` |
| `missing_control` | Absent/failed safety control | Supported control (e.g., `fall arrest harness/guardrail`, `trench shoring`, `lockout/tagout`) or `not stated` |

See [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md) for full annotation rules.

## Project Layout

```text
data/raw/                                 Source Kaggle OSHA CSV (ignored by git)
data/processed/                           Generated test_150.csv, test_150_hidden_codes.csv, predictions & reports
data/annotations/labelling_guide.md       Annotation rubric and class definitions
notebooks/01_colab_llm_extraction.ipynb   Colab GPU/API extractor (takes test_150.csv only)
src/prepare_dataset.py                    Construction filtering, deterministic sampling, and coded-field stripping
src/annotator_agreement.py                Normalized percent agreement and Cohen's kappa on 50-record overlap
src/baseline_model.py                     CPU TF-IDF + LogisticRegression and rule-based baseline
src/evaluate.py                           Accuracy, Macro/Weighted F1, Token F1, McNemar & code alignment
tests/test_dataset_and_agreement.py       Tests for dataset splitting, code stripping, and agreement
tests/test_baseline_and_evaluation.py     Tests for baseline modeling, evaluation metrics, and Colab notebook
requirements.txt                          Local CPU dependencies (pandas, scikit-learn, pytest)
pytest.ini                                Pytest configuration
```

## Quickstart (4 Commands)

Requires Python 3.9+. Place the Kaggle OSHA CSV at `data/raw/osha.csv`, then run:

```bash
# 1. Install local CPU dependencies
pip install -r requirements.txt

# 2. Filter construction records (NAICS 23*), sample 150 test rows (seed=42), and strip coded OSHA fields
python src/prepare_dataset.py data/raw/osha.csv

# 3. Run the CPU baseline model on stripped test_150.csv
python src/baseline_model.py data/processed/test_150.csv --raw-csv data/raw/osha.csv

# 4. Evaluate predictions against human annotations and hidden OSHA codes
python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
```

> **Note:** Before running Step 4, annotate `data/annotations/annotator_1_150.csv` (150 rows) and `data/annotations/annotator_2_50.csv` (50-row overlap) using [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md) without inspecting `data/processed/test_150_hidden_codes.csv`.

## Generated Artifacts

- `data/processed/test_150.csv` — `Record_ID` and `narrative` only (all OSHA coded columns removed).
- `data/processed/test_150_hidden_codes.csv` — `Record_ID` plus stripped OSHA columns (`Primary NAICS`, `Event Title`, `Part of Body Title`, `Hospitalized`, `Amputation`, etc.) reserved for post-hoc evaluation.
- `data/annotations/annotator_1_150.csv` & `data/annotations/annotator_2_50.csv` — Blank annotation templates for primary and peer labelling.
- `data/processed/baseline_predictions.csv` — Baseline predictions across all 4 fields.
- `data/processed/evaluation_report.csv` & `data/processed/evaluation_report_per_class.csv` — Summary and per-class evaluation metrics.

## Additional Commands

- **Inter-annotator agreement (50-record overlap):**
  ```bash
  python src/annotator_agreement.py data/annotations/annotator_1_150.csv data/annotations/annotator_2_50.csv
  ```
- **Evaluate Colab LLM predictions alongside Baseline:**
  Upload `data/processed/test_150.csv` to [`notebooks/01_colab_llm_extraction.ipynb`](notebooks/01_colab_llm_extraction.ipynb), save the exported file to `data/processed/llm_predictions.csv`, and run:
  ```bash
  python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --llm data/processed/llm_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
  ```
- **Run unit tests:**
  ```bash
  pytest -v
  ```
