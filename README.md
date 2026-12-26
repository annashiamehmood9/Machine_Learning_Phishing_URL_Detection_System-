# Phishing URL Detection – Unit 25 Machine Learning

This folder contains the Python source code, saved model, experiment outputs, figures, diagrams and verification evidence for the phishing URL detection project.

## 1. Requirements

- Python 3.14.0 is the recorded verified laptop environment.
- Install the exact recorded dependencies from this folder:

```bash
python -m pip install -r requirements_verified.txt
```

The older general instructions in `README.txt` mention Python 3.12+ and a shorter package list. For reproducing the supplementary verification, use `requirements_verified.txt` and the recorded Python 3.14.0 environment.

## 2. Dataset

The original dataset is **not included** in this ZIP.

Download `PhiUSIIL_Phishing_URL_Dataset.csv` from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

Place it at:

```text
../data/PhiUSIIL.csv
```

That means the `data` folder should be beside the `project` folder, not inside it. The validation and training scripts that require the dataset will not run until it is placed there.

## 3. Main project scripts

| File | Purpose |
|---|---|
| `activity1_algorithms.py` | Activity 1 algorithm experiments |
| `activity2_phishing.py` | Phishing URL model training |
| `predict_url.py` | Predict whether a supplied URL is phishing or legitimate |
| `url_features.py` | URL feature extraction |
| `improvement_ngrams.py` | N-gram improvement experiment |
| `check_collection_bias.py` | Collection-bias checks |
| `safe_predict.py` | Safer prediction interface and self-test |
| `explain_prediction.py` | Prediction explanations and self-test |
| `validate_ml.py` | Machine-learning validation |
| `validate_ngrams.py` | N-gram validation |
| `validate_grouped.py` | Grouped validation |
| `validate_subgroups.py` | Subgroup validation |
| `make_screens.py` | Rebuilds report log figures from saved output logs |
| `replot_theme.py` | Figure/theme support |

Additional supporting files are in `feedback/`, `figures/` and `diagrams/`.

## 4. Run the project

Run commands from inside the `project` folder.

### Activity 1

```bash
python activity1_algorithms.py
```

### Train the final model

```bash
python activity2_phishing.py
```

The final saved model is included at:

```text
outputs/phish_rf.joblib
```

### Make a prediction

```bash
python predict_url.py
python predict_url.py "https://example.com"
```

The prediction script uses the included final model. A prediction is an advisory screening result, not a guarantee that a website is safe.

### Optional first iteration

```bash
ITER=1 python activity2_phishing.py
ITER=1 python predict_url.py
```

On Windows Command Prompt, set the environment variable first:

```bat
set ITER=1
python activity2_phishing.py
```

The iteration 1 model is **not included** in this ZIP. Train it before running the iteration 1 prediction.

### Supplementary verification

```bash
python safe_predict.py --self-test
python safe_predict.py "https://example.com"
python explain_prediction.py --self-test
python explain_prediction.py "https://example.com"
python validate_ml.py
python validate_ngrams.py
python validate_grouped.py
python validate_subgroups.py
```

The validation scripts require the dataset at `../data/PhiUSIIL.csv`. The documented tests do not visit websites.

### Other experiments and utilities

```bash
python improvement_ngrams.py
python check_collection_bias.py
python make_screens.py
```

Some scripts require the dataset. Check each script's output and prerequisites before running.

## 5. Included outputs and evidence

- `outputs/` contains saved CSV results, JSON summaries, console logs and the final model.
- `figures/` contains charts and report screenshots.
- `diagrams/` contains Graphviz `.dot` source files.
- `evidence/` contains supplementary validation, benchmark and prediction screenshots.
- The project root contains supplementary validation result text files.

The benchmark described in the existing project notes used 100 synthetic URLs. The grouped experiment uses disjoint registered domains within historical data, not an independent external dataset. The saved model is an advisory screening aid; the alternatives were not deployed and no additional peer review or external test was conducted.

## 6. Feedback form

The Google Apps Script source is:

```text
feedback/create_feedback_form.gs
```

It can be pasted into Google Apps Script and run using the `createFeedbackForm` function. The feedback summary screenshots are stored in `figures/`.

## 7. Important file availability notes

The following items are not present in this ZIP:

1. `README.md` was missing in the original archive; this file has now been added.
2. The original dataset `PhiUSIIL.csv` is excluded and must be downloaded separately.
3. The iteration 1 model `outputs/iter1_phish_rf.joblib` is not included; generate it by running the iteration 1 training command.
4. The supplementary report and presentation mentioned in the old `README.txt` are not included in this project-code ZIP. Keep the report and presentation as separate assignment submission files if they are required.

## 8. Reproducibility and limitations

Use the recorded dependency versions in `requirements_verified.txt` for the verified environment. Results can differ if Python or package versions, data preprocessing, random seeds or dataset versions differ. Preserve the supplied output logs and evidence when submitting, and do not describe the model as a safety guarantee.
