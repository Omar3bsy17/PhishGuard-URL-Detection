# PhishGuard — URL-Based Phishing Detection

PhishGuard is an academic machine-learning application that analyzes a URL's **text and derived features** to estimate whether it is associated with phishing. It provides a local Streamlit interface, three decision policies, and a results page for inspecting held-out evaluation data.

**The submitted application uses a 200-tree Random Forest.** It does not open the submitted website, fetch its page content, or verify that a destination is safe.

> **Important:** PhishGuard is a research demonstration, not a browser security product or a substitute for security review. A low score does not prove that a URL is safe. Do not use it as the sole basis for allowing or blocking access.

## Contents

- [Features](#features)
- [Model and prediction flow](#model-and-prediction-flow)
- [Requirements](#requirements)
- [Installation and launch](#installation-and-launch)
- [Using the application](#using-the-application)
- [Decision thresholds](#decision-thresholds)
- [Data and evaluation](#data-and-evaluation)
- [Project structure](#project-structure)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Security and data-handling notes](#security-and-data-handling-notes)
- [Data acknowledgements](#data-acknowledgements)

## Features

- URL-only analysis: the submitted address is processed as text; the application does not visit it.
- 148 engineered features, grouped into structural, lexical/statistical, and context/frequency features.
- A saved Random Forest model with 200 decision trees.
- Three decision policies: prioritize detection, minimize validation cost, and send uncertain scores for review.
- Human-readable explanations based on features used along the forest's tree paths.
- Held-out result summaries for several datasets.
- A checksum check to detect accidental or unexpected changes to the packaged model file.

## Model and prediction flow

At a high level, the application follows this pipeline:

1. The user enters an HTTP or HTTPS URL.
2. PhishGuard validates the URL syntax and normalizes the hostname for feature processing.
3. The feature extractor calculates 148 values from the URL text and the package's frozen frequency-reference data.
4. The saved Random Forest calculates class probabilities.
5. The phishing score is compared with the threshold for the selected decision policy.
6. The application displays the result, score, threshold, and a feature-based explanation.

The positive security event is **phishing**, stored internally as class label `0`. Legitimate URLs use label `1`. Therefore, the phishing score is the model's probability estimate for class `0`.

The 148 features consist of:
- 43 original URL and structural features.
- 60 additional URL lexical/statistical features.
- 45 context and fragment-frequency features.

The model is the selected configuration `RF-26-2-16`: 200 trees, maximum depth 26, minimum leaf size 2, and 16 candidate features considered at each split. The model and its frozen reference data are packaged under `models/`.

## Requirements

- Windows, macOS, or Linux.
- 64-bit Python **3.12**.
- Internet access during the first dependency installation.
- Enough disk space for the virtual environment and the included prepared datasets.

Exact Python package versions are pinned in [`requirements.txt`](requirements.txt).

## Installation and launch

### Windows (PowerShell / VS Code)

1. Extract the project ZIP.
2. Open the folder containing `app.py` in VS Code.
3. Open **Terminal → New Terminal** and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If `py -3.12` is unavailable but Python 3.12 is installed and available as `python`, use:

```powershell
python -m venv .venv
```

Then run the remaining commands using `.\.venv\Scripts\python.exe`.

Streamlit prints a local address in the terminal (usually `http://localhost:8501`). Open that address in your browser. To stop the application, press **Ctrl+C** in the terminal.

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Using the application

The interface has three sections:

### 1. Check a URL

- Enter a complete `http://` or `https://` URL.
- If the scheme is omitted, the interface prepends `https://`.
- Select one of the three decision policies.
- Click **Analyze URL**.
- Review the result, score, threshold, and the expandable explanation.

The URL validator rejects malformed addresses, whitespace/control characters, backslashes, and URLs longer than 2,048 characters.

The interface also has a short built-in list of exact official HTTPS hostnames. A matching hostname may receive a **Known official site** message. This is a separate user-interface override: it is not a prediction from the Random Forest and has not been evaluated as part of the classifier metrics. Do not interpret this list as a general allowlist.

### 2. Test results

Choose one of the packaged held-out datasets to inspect the submission model's reported metrics and compare the available model versions on aligned URLs. The page reports counts and metrics such as phishing recall, false-alarm rate, missed phishing URLs, and F1.

### 3. How it works

Use this section to review the model design, feature groups, decision policies, and evaluation context presented by the application.

## Decision thresholds

The selected thresholds are stored in [`results/selection.json`](results/selection.json) and are applied to the Random Forest phishing score (0–1 internally; shown as 0–100 in the interface).

| Application policy | Threshold | Intended behavior |
|---|---:|---|
| Prioritize detection | 4.8 / 100 | Alert at a low score to prioritize catching phishing; this can produce more false alarms. |
| Minimize cost | 10.8 / 100 | Uses the validation cost rule, where a missed phishing URL was assigned ten times the cost of a false alarm. |
| Review uncertain links | 4.8–60.7 / 100 | Scores from 4.8 up to but not including 60.7 are marked for human review; scores at or above 60.7 trigger an alert. |

These thresholds were selected using validation data. They are not guarantees of a particular recall or false-alarm rate on future traffic.

## Data and evaluation

The prepared dataset contains URL strings, binary labels, and source identifiers. One observation represents one URL. The project combines training data from:

- PhiUSIIL
- DeepURLBench
- PhreshPhish
- ISCX-URL2016

Validation and test partitions include separate samples from PhiUSIIL and DeepURLBench, as well as EdgePhish-5G and a separate Yadav et al. dataset sample. See [`docs/SOURCES.md`](docs/SOURCES.md) for the source-by-source row counts, preparation notes, and attribution.

To reduce leakage, URLs are grouped using registrable parent domains and identical original 43-feature profiles, including transitive connections. Grouped sampling keeps connected rows together. The project also audits overlap between partitions. A separate set of 188,204 training URLs supplies frozen frequency-reference tables; the remaining 454,468 training URLs fit the classifier.

The evaluation includes multiple sources with different class distributions and collection characteristics. Results vary by source. In particular, the fresh external sample contains legitimate homepage URLs and produces a high false-alarm rate. The model should therefore be treated as an academic screening aid requiring human oversight.

For detailed methodology, comparison results, and limitations, see [`docs/METHOD.md`](docs/METHOD.md). Feature definitions are listed in [`docs/FEATURES.csv`](docs/FEATURES.csv), and saved result tables and plots are under `results/`.

## Project structure

```text
PhishGuard/
├── app.py                  # Streamlit user interface
├── requirements.txt        # Pinned Python dependencies
├── models/
│   ├── forest.joblib       # Packaged Random Forest and reference data
│   └── forest.sha256       # Expected SHA-256 checksum
├── src/
│   ├── predict.py          # URL validation, feature assembly and scoring
│   ├── feature_extraction.py
│   ├── url_signals.py
│   ├── context_signals.py
│   ├── domains.py          # Host normalization and domain grouping
│   ├── explainability.py   # Human-readable tree-path explanations
│   ├── known_hosts.py      # Small exact-host UI override
│   ├── data.py             # Dataset loading/preparation
│   ├── train.py            # Model training
│   ├── compare.py          # Model comparison
│   ├── selection.py        # Validation threshold selection
│   ├── evaluate.py         # Evaluation metrics
│   ├── figures.py          # Evaluation figures
│   └── monitor.py          # Labeled batch monitoring
├── data/                   # Prepared Parquet data and baseline scores
├── results/                # Metrics, thresholds, audits and figures
├── runs/                   # Saved experiment outputs
└── docs/
    ├── METHOD.md           # Detailed methodology and results
    ├── SOURCES.md          # Dataset sources and attribution
    └── FEATURES.csv        # Feature names and descriptions
```

## Reproducing the experiments

The packaged application can be launched without retraining. Training and evaluation commands are for reproducing the research workflow and may require substantial time and memory.

From the project root, after installing the requirements:

```powershell
# Run the training module's refit-only workflow
.\.venv\Scripts\python.exe -m src.train --refit-only --jobs 4

# Run the training workflow with the supplementary confirmation CV
.\.venv\Scripts\python.exe -m src.train --jobs 4 --confirm-cv
```

Reduce `--jobs` if memory is limited. Each training run writes to its own folder under `runs/`. The included methodology document explains the data partitions, grouping strategy, validation procedure, thresholds, and interpretation of the saved results.

These commands retrain models; they are not required to run the Streamlit application. Do not overwrite or replace the packaged model unless you intend to create and validate a new release.

## Security and data-handling notes

- **Do not visit URLs from the datasets.** They may be malicious. Treat them only as strings during research.
- Do not submit private URLs, password-reset links, authentication tokens, or other sensitive addresses to the demo.
- The application does not browse to a URL, but a URL can still contain sensitive information in its query string or path.
- A model score is not a security guarantee. A phishing URL may receive a low score, and a legitimate URL may trigger an alert.
- The checksum helps detect accidental model-file changes. It does not prove the provenance or safety of a model obtained from an untrusted source.
- Dataset licenses and terms differ. Check [`docs/SOURCES.md`](docs/SOURCES.md) before redistributing the data or using the project outside noncommercial academic work.

## Data acknowledgements

This project uses adapted and filtered portions of third-party datasets. Dataset authors retain their respective rights and terms; inclusion does not imply endorsement. Consult [`docs/SOURCES.md`](docs/SOURCES.md) for full attribution, versions, and license notes.
