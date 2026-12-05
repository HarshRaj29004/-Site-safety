# Construction Site Safety Case Study (Case 5)

Explainable workflow for structuring OSHA construction-accident narratives (2015–2017) under a strict **4 GB RAM Windows laptop** constraint (all local scripts stay under **400 MB RAM** on CPU with no `torch`, `transformers`, or `sentence-transformers` dependencies).

The current repository implements **Module 1: leakage-free data preparation and human-annotation setup**.

## Project layout

```text
app/                               Demo application (future module)
data/raw/                          Place the source Kaggle OSHA CSV here (not committed)
data/processed/                    Generated test_150.csv & test_150_hidden_codes.csv (not committed)
data/annotations/                  labelling_guide.md + generated annotator CSVs
notebooks/                         Colab GPU/LLM notebooks (future module)
src/                               Memory-safe data preparation and agreement scripts
tests/                             Offline unit tests using synthetic mock OSHA data
requirements.txt                   Lightweight CPU-only dependencies (< 400 MB RAM)
```

## Quickstart (4 commands)

Requires Python 3.9+. Place the Kaggle OSHA Accident & Injury CSV at `data/raw/osha.csv`, then run:

```bash
# 1. Install lightweight CPU dependencies
pip install -r requirements.txt

# 2. Build the leakage-free 150-record test set and annotation splits (seed=42)
python src/prepare_dataset.py data/raw/osha.csv

# (Manual step: Annotate data/annotations/annotator_1_150.csv and data/annotations/annotator_2_50.csv
#  independently using data/annotations/labelling_guide.md without opening test_150_hidden_codes.csv)

# 3. Compute normalized percent agreement and Cohen's kappa on the 50-record overlap
python src/annotator_agreement.py data/annotations/annotator_1_150.csv data/annotations/annotator_2_50.csv

# 4. Run the offline verification suite
pytest
```

## Zero Data Leakage & Low-Memory Design

`src/prepare_dataset.py` reads the source CSV with memory-safe `pandas` options (`usecols`, `dtype=str`, `low_memory=False`, and chunked row extraction) and auto-detects standard Kaggle OSHA columns (`ID` / `UPA`, `Final Narrative` / `Event Description`, and `Primary NAICS` starting with `23`, SIC `15–17`, or construction industry text).

With `random_state=42`, it writes:

- `data/processed/test_150.csv`: `Record_ID` and `narrative` only.
- `data/processed/test_150_hidden_codes.csv`: `Record_ID` plus all stripped OSHA coded fields (`Primary NAICS`, `Hospitalized`, `Amputation`, `Part of Body Title`, `Event Title`, `Degree of Injury`, `Body Part`, `construction_end_use`, `Event`, `Nature`, etc.) reserved strictly for post-hoc evaluation.
- `data/annotations/annotator_1_150.csv`: all 150 stripped test narratives with 4 blank annotation fields (`primary_cause`, `work_activity`, `equipment_involved`, `missing_control`).
- `data/annotations/annotator_2_50.csv`: deterministic 50-record overlap subset for peer labelling.

## Inter-Annotator Agreement

Annotate according to [`data/annotations/labelling_guide.md`](data/annotations/labelling_guide.md). `src/annotator_agreement.py` applies text normalization (lowercasing, whitespace collapsing, punctuation stripping, and canonical category mapping) before reporting **Percent Agreement** and **Cohen's Kappa ($\kappa$)** across all 4 fields into `data/annotations/agreement_report.csv`.
