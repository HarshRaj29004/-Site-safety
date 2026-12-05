# Construction Site Safety Case Study

This repository starts an explainable workflow for structuring construction-accident narratives. The current implementation covers **Module 1: data preparation and human-annotation setup**; later modeling, statistical analysis, and warning-demo modules are not included yet.

## Project layout

```text
app/                 Demo application (future module)
data/raw/            Place the source OSHA CSV here (not committed)
data/processed/      Generated test and annotation CSVs (not committed)
notebooks/           Analysis notebooks (future modules)
src/                 Reproducible data and annotation utilities
tests/               Focused standard-library tests
requirements.txt     No third-party dependencies for Module 1
```

## Prepare the 150-record test set

Requires Python 3.9 or later; Module 1 uses only the standard library.

1. Download the OSHA dataset from Kaggle and place its CSV in `data/raw/`.
2. Run:

   ```bash
   python src/prepare_dataset.py data/raw/osha.csv
   ```

The script auto-detects common ID, narrative, and NAICS/industry column names. If names differ, specify them, for example:

```bash
python src/prepare_dataset.py data/raw/osha.csv \
  --id-column "ID" --narrative-column "Final Narrative" \
  --construction-column "Primary NAICS"
```

NAICS codes beginning with `23` and SIC codes in the construction range are recognized. Text industry columns are matched for “construction”. When no industry column is available, all records are retained and a warning is printed. For a dataset-specific rule, supply `--construction-pattern` as a case-insensitive regular expression along with `--construction-column`.

The default random seed is `42`. The command creates:

- `data/processed/test_150.csv`: only `Record_ID` and the narrative; all other source fields are excluded to prevent label leakage.
- `data/processed/test_150_hidden_labels.csv`: the selected records' remaining source fields, kept separate for post-hoc validation.
- `data/processed/annotation_template_150.csv`: the test narratives with four blank annotation columns.

Use `--test-size` and `--random-state` to change the sample size or seed. Do not distribute or train on the hidden-label file before the test evaluation.

## Annotation and agreement

Annotate the template fields according to [`labelling_guide.md`](labelling_guide.md). Make a copy for each annotator, ensuring both annotators label the same 50 `Record_ID`s. Then run:

```bash
python src/annotator_agreement.py annotator_a.csv annotator_b.csv
```

The utility reports per-field percent agreement and Cohen's kappa, using records where both annotators supplied a label for that field. It requires exactly 50 shared IDs by default; change this with `--expected-overlap`. A `agreement_report.csv` file is written in the current directory by default.

Run the focused checks with:

```bash
python -m unittest discover -s tests
```
