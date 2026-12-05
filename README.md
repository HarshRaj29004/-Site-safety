# Construction Site Safety — OSHA Accident Narrative Extraction

Workflow for structuring OSHA construction-accident narratives (2015–2017) into `primary_cause`, `work_activity`, `equipment_involved`, and `missing_control`. Local scripts run on CPU with lightweight `pandas` and `scikit-learn` dependencies, while quantized LLM extraction runs separately on Google Colab.

## Project layout

```text
app/                                    Demo application
data/raw/                               Source Kaggle OSHA CSV (not committed)
data/processed/                         test_150.csv, test_150_hidden_codes.csv, predictions & reports
data/annotations/                       labelling_guide.md, annotator_1_150.csv, annotator_2_50.csv
notebooks/01_colab_llm_extraction.ipynb Colab GPU/API structured extraction (test_150.csv only)
src/prepare_dataset.py                  Construction filtering, deterministic sampling, and code stripping
src/annotator_agreement.py              Normalized percent agreement and Cohen's kappa (50-record overlap)
src/baseline_model.py                   CPU TF-IDF + LogisticRegression and rule-based baseline
src/evaluate.py                         Exact match, Macro/Weighted F1, Token F1, McNemar & code alignment
tests/                                  Unit tests using synthetic OSHA records
```

## Quickstart

Requires Python 3.9+. Place the Kaggle OSHA CSV at `data/raw/osha.csv`, then run:

```bash
# 1. Install local CPU dependencies
pip install -r requirements.txt

# 2. Create test_150.csv, test_150_hidden_codes.csv, and annotator splits (seed=42)
python src/prepare_dataset.py data/raw/osha.csv

# (Annotate data/annotations/annotator_1_150.csv & annotator_2_50.csv per data/annotations/labelling_guide.md;
#  optionally run notebooks/01_colab_llm_extraction.ipynb on Colab with test_150.csv -> data/processed/llm_predictions.csv)

# 3. Run baseline model on stripped test_150.csv
python src/baseline_model.py data/processed/test_150.csv --raw-csv data/raw/osha.csv

# 4. Evaluate predictions against human labels and hidden OSHA codes
python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
```

## Additional Commands

- **Inter-annotator agreement (50-record overlap):**
  ```bash
  python src/annotator_agreement.py data/annotations/annotator_1_150.csv data/annotations/annotator_2_50.csv
  ```
- **Compare Baseline and Colab LLM predictions:**
  ```bash
  python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --llm data/processed/llm_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
  ```
- **Run unit tests:**
  ```bash
  pytest -v
  ```
