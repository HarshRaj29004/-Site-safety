# Construction Site Safety Case Study (Case 5)

Explainable workflow for structuring OSHA construction-accident narratives (2015–2017) under a strict **4 GB RAM Windows laptop** constraint (every local script stays under **400 MB RAM** on CPU; no `torch`, `transformers`, or `sentence-transformers` in local [`requirements.txt`](requirements.txt)).

Implements **Module 1** (leakage-free data preparation & inter-annotator agreement) and **Module 2** (CPU TF-IDF/rule baseline, Google Colab LLM extraction notebook, and unified evaluator).

## Project layout

```text
app/                                    Demo application (future module)
data/raw/                               Place the source Kaggle OSHA CSV here (not committed)
data/processed/                         test_150.csv, test_150_hidden_codes.csv, predictions & reports
data/annotations/                       labelling_guide.md + annotator_1_150.csv & annotator_2_50.csv
notebooks/01_colab_llm_extraction.ipynb Colab GPU/API structured LLM extractor (test_150.csv only)
src/prepare_dataset.py                  Leakage-free sampling & coded-field stripping
src/annotator_agreement.py              Normalized percent agreement & Cohen's kappa (50-record overlap)
src/baseline_model.py                   CPU TF-IDF + LogisticRegression & lexicon baseline (<400 MB RAM)
src/evaluate.py                         Accuracy, Macro/Weighted F1, Token F1, McNemar & post-hoc checks
tests/                                  Offline unit tests using synthetic mock OSHA data
```

## Quickstart: Run the Entire Local Pipeline (4 commands)

Requires Python 3.9+. Place the Kaggle OSHA CSV at `data/raw/osha.csv`, then run:

```bash
# 1. Install lightweight CPU dependencies
pip install -r requirements.txt

# 2. Build leakage-free test_150.csv, test_150_hidden_codes.csv, and annotator splits (seed=42)
python src/prepare_dataset.py data/raw/osha.csv

# (Annotate data/annotations/annotator_1_150.csv & annotator_2_50.csv per data/annotations/labelling_guide.md;
#  optionally run notebooks/01_colab_llm_extraction.ipynb on Colab with test_150.csv -> data/processed/llm_predictions.csv)

# 3. Run the CPU baseline model strictly on stripped test_150.csv
python src/baseline_model.py data/processed/test_150.csv --raw-csv data/raw/osha.csv

# 4. Evaluate baseline (and optional --llm) against human gold labels + post-hoc hidden codes
python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
```

## Optional Verification & Agreement Commands

- **Inter-annotator agreement (50-record overlap):**
  ```bash
  python src/annotator_agreement.py data/annotations/annotator_1_150.csv data/annotations/annotator_2_50.csv
  ```
- **Evaluate both Baseline and Colab LLM outputs side by side:**
  ```bash
  python src/evaluate.py data/annotations/annotator_1_150.csv --baseline data/processed/baseline_predictions.csv --llm data/processed/llm_predictions.csv --hidden-codes data/processed/test_150_hidden_codes.csv
  ```
- **Offline test suite (mock OSHA data, no Kaggle CSV needed):**
  ```bash
  pytest -v
  ```
