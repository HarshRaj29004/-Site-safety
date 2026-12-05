# Construction Site Safety — OSHA Accident Narrative Extraction

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/Baseline-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HarshRaj29004/Site_safety/blob/main/notebooks/01_colab_llm_extraction.ipynb)

End-to-end NLP information extraction and evaluation pipeline for **OSHA Construction Accident & Injury Narratives (2015–2017)**. Free-text incident descriptions are structured into four safety attributes (`primary_cause`, `work_activity`, `equipment_involved`, and `missing_control`) under strict separation of coded OSHA fields, combining a lightweight CPU baseline with an optional Google Colab LLM extractor.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Raw OSHA CSV<br/>(data/raw/osha.csv)"] --> B["prepare_dataset.py<br/>NAICS 23* filter & seed=42"]
    B --> C["test_150.csv<br/>(Record_ID, narrative)"]
    B --> D["test_150_hidden_codes.csv<br/>(Post-hoc eval only)"]
    B --> E["annotator_1_150.csv &<br/>annotator_2_50.csv"]
    E --> F["annotator_agreement.py<br/>Percent Agreement & Cohen's κ"]
    C --> G["baseline_model.py<br/>CPU TF-IDF + Rules"]
    C --> H["01_colab_llm_extraction.ipynb<br/>Colab GPU / API"]
    G --> I["evaluate.py<br/>Accuracy, F1, McNemar & Code Check"]
    H --> I
    E --> I
    D --> I
```

---

## Target Extraction Schema

All annotations and model outputs follow [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md) and are grounded strictly in the incident narrative text:

| Field | Role | Allowed Values / Format | Examples |
|---|---|---|---|
| `primary_cause` | Initiating injury event | 7 canonical classes | `Fall from height`, `Struck-by object/equipment`, `Caught-in/between`, `Electrocution`, `Trench/collapse`, `Overexertion/Heat`, `Other` |
| `work_activity` | Task underway | Lowercase verb–noun phrase | `roofing`, `trench excavation`, `steel erection`, `scaffolding assembly` |
| `equipment_involved` | Equipment directly involved | Concise item, `none`, or `not stated` | `ladder`, `scaffold`, `crane`, `forklift`, `power saw` |
| `missing_control` | Absent or failed safety control | Supported control or `not stated` | `fall arrest harness/guardrail`, `trench shoring`, `lockout/tagout`, `spotter/exclusion zone` |

---

## Quickstart

Requires **Python 3.9+**. Place the Kaggle OSHA CSV at `data/raw/osha.csv`, then run the full local pipeline in **4 commands**:

```bash
# 1. Install lightweight CPU dependencies (pandas, scikit-learn, pytest)
pip install -r requirements.txt

# 2. Filter construction records (NAICS 23*), sample 150 test rows (seed=42), and strip coded fields
python src/prepare_dataset.py data/raw/osha.csv

# 3. Run the CPU baseline model on stripped test_150.csv
python src/baseline_model.py data/processed/test_150.csv --raw-csv data/raw/osha.csv

# 4. Evaluate predictions against human annotations and hidden OSHA event codes
python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
```

> [!NOTE]
> Complete manual annotation of `data/annotations/annotator_1_150.csv` (150 rows) and `data/annotations/annotator_2_50.csv` (50-row overlap) using [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md) before running Step 4. Do **not** inspect `data/processed/test_150_hidden_codes.csv` during annotation or modeling.

---

## Repository Structure

| Path | Purpose |
|---|---|
| [`app/server.py`](app/server.py) | Local web studio (`http://127.0.0.1:8000`) for live incident extraction, evidence highlighting, and evaluation browsing |
| [`src/prepare_dataset.py`](src/prepare_dataset.py) | Memory-safe `pandas` reader (`usecols`, string dtypes, chunked extraction), NAICS `23*` / SIC `15–17` filtering, deterministic `test_150.csv` sampling, and coded-column stripping |
| [`src/annotator_agreement.py`](src/annotator_agreement.py) | Text normalization, canonical label mapping, Percent Agreement, and Cohen's Kappa ($\kappa$) over the 50-record overlap |
| [`src/baseline_model.py`](src/baseline_model.py) | CPU `TfidfVectorizer` + `LogisticRegression` classifier (trained strictly on non-test rows) with rule-based extractors for all 4 fields |
| [`src/evaluate.py`](src/evaluate.py) | Exact Match (%), Macro/Weighted F1, per-class metrics, bag-of-tokens F1, paired McNemar $\chi^2$, and post-hoc OSHA event alignment |
| [`notebooks/01_colab_llm_extraction.ipynb`](notebooks/01_colab_llm_extraction.ipynb) | Google Colab notebook (`Qwen/Qwen2.5-3B-Instruct` 4-bit or OpenAI-compatible API) with Pydantic schema validation and checkpointing |
| [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md) | Annotation guidelines and canonical class definitions |
| [`tests/`](tests/) | Offline unit test suite ([`test_dataset_and_agreement.py`](tests/test_dataset_and_agreement.py), [`test_baseline_and_evaluation.py`](tests/test_baseline_and_evaluation.py), [`test_web_app.py`](tests/test_web_app.py)) |

---

## Web Interface (Site Safety Studio)

Launch the interactive browser UI locally (lightweight CPU, zero extra dependencies):

```bash
python app/server.py
# Or enable TF-IDF + LogisticRegression probabilities using non-test OSHA rows:
python app/server.py --raw-csv data/raw/osha.csv
```

Then open **`http://127.0.0.1:8000`** to analyze incident narratives with highlighted evidence spans, inspect evaluation & agreement tables, and browse `test_150.csv` predictions side by side.

---

## Generated Artifacts

| File | Description |
|---|---|
| `data/processed/test_150.csv` | Public test narratives (`Record_ID`, `narrative` only) |
| `data/processed/test_150_hidden_codes.csv` | Stripped OSHA coded columns (`Primary NAICS`, `Event Title`, `Part of Body Title`, `Hospitalized`, `Amputation`, etc.) for post-hoc evaluation |
| `data/annotations/annotator_1_150.csv` | 150-record annotation sheet for Annotator 1 |
| `data/annotations/annotator_2_50.csv` | 50-record overlap annotation sheet for Annotator 2 |
| `data/annotations/agreement_report.csv` | Per-field Percent Agreement and Cohen's $\kappa$ |
| `data/processed/baseline_predictions.csv` | Baseline predictions across all 4 fields |
| `data/processed/evaluation_report.csv` | Summary evaluation metrics (`exact_match_pct`, `macro_f1_or_token_f1`, `weighted_f1`) |
| `data/processed/evaluation_report_per_class.csv` | Per-class Precision, Recall, F1, and support for `primary_cause` |

---

## Additional Workflows

<details>
<summary><strong>1. Inter-Annotator Agreement (50-Record Overlap)</strong></summary>

```bash
python src/annotator_agreement.py data/annotations/annotator_1_150.csv data/annotations/annotator_2_50.csv
```

Applies lowercase normalization, whitespace/separator cleanup, and canonical synonym mapping before computing per-field Percent Agreement and Cohen's $\kappa$.

</details>

<details>
<summary><strong>2. Google Colab LLM Extraction &amp; Side-by-Side Evaluation</strong></summary>

1. Open [`notebooks/01_colab_llm_extraction.ipynb`](notebooks/01_colab_llm_extraction.ipynb) in Google Colab and upload **only** `data/processed/test_150.csv`.
2. Export `llm_predictions.csv` to `data/processed/llm_predictions.csv`.
3. Compare Baseline and LLM predictions together:

```bash
python src/evaluate.py data/annotations/annotator_1_150.csv \
  --baseline data/processed/baseline_predictions.csv \
  --llm data/processed/llm_predictions.csv \
  --hidden-codes data/processed/test_150_hidden_codes.csv
```

</details>

<details>
<summary><strong>3. Run Offline Unit Tests</strong></summary>

```bash
pytest -v
```

Uses synthetic OSHA records and runs without needing the Kaggle CSV present.

</details>
