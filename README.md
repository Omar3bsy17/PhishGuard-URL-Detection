# PhishGuard with XGBoost

**Minimize cost** is the default. This separate edition runs locally with a trained model, the prepared datasets, a Streamlit app and the scripts to reproduce the study. Keep your Random Forest submission as the original comparison.

Original PhishGuard project by Omar Abdelsalam, Saif Alaa and Seifeldin Shady.

[Read the two-page results and setup guide](docs/PhishGuard_XGBoost_Guide.pdf).

## Run in VS Code on Windows

Extract the ZIP first. In VS Code, open the **PhishGuard_XGBoost** folder containing `app.py`. In **Terminal → New Terminal**, run these PowerShell commands with 64-bit Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

After the first installation, only the last command is needed. Use the local address printed by Streamlit if the browser stays closed. Stop the app with Ctrl+C. If you have Python 3.12 without the Windows launcher, use `python -m venv .venv` for the first line.

On macOS or Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m streamlit run app.py`. The Linux x86-64 environment uses the CPU-only XGBoost package. The Windows environment uses the standard XGBoost package in CPU mode. The verification run used Linux and Python 3.12.

## Try the app

Enter `https://docs.github.com/en/get-started` as text and click **Analyze URL**. This build scores it at approximately 0.42/100. Open **What influenced this score?** to see the strongest contributions. The app reads the address without opening the website. Use only non-sensitive examples.

| Decision rule | How it works |
|---|---|
| **Minimize cost** (default) | Alert at 6.2/100 or above. One miss counts as ten false alarms during threshold selection. |
| Prioritize detection | Alert at 2.0/100 or above. This option catches more phishing and flags more legitimate links. |
| Review uncertain links | Review scores from 2.0 up to, but excluding, 63.9. Alert at 63.9 or above. Lower scores stay below the cutoff. |

In **Test results** the headline numbers always show the default policy. The comparison table shows both binary policies. The review option reports unresolved referrals separately. **How it works** shows the validation cost graph and five-fold comparison.

## What changed

- The app now uses 350 sequential boosted trees with maximum depth 10. The earlier forest averaged 200 trees. The new model adds corrections to a starting value and converts the result to a phishing score.
- The model learns from the exact prepared files and 148 features supplied with the Random Forest submission. The stored data use 0 for phishing. Training maps this to 1 inside XGBoost, so the app uses the positive class score.
- A five-fold search tested four maximum depths. The best mean phishing F1 determined the depth. Three validation sets determined the alert cutoff. The test scores were calculated after the cutoff was locked.
- The web app, command line and batch monitor now default to the same decision rule. The web app shows signed feature contributions. They explain a prediction without establishing why a website is malicious.
- This is a new fit. The previous XGBoost trial's trained model and exact settings were unavailable. The numbers in this project belong to this saved model. The Random Forest comparison scores are from the uploaded submission.

## Results in Minimize cost mode

| Test | Model | Accuracy | Phishing recall | False alarm rate | False alarms | Misses | Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Internal, 34,852 | Random Forest | 97.32% | 99.41% | 4.19% | 849 | 86 | 1,709 |
| Internal, 34,852 | XGBoost | 98.41% | 99.34% | 2.25% | 456 | 97 | 1,426 |
| Main external, 185,180 | Random Forest | 62.30% | 98.00% | 48.67% | 68,941 | 872 | 77,661 |
| Main external, 185,180 | XGBoost | 65.61% | 97.93% | 44.32% | 62,789 | 902 | 71,809 |
| Six batches, 493,425 | Random Forest | 75.15% | 98.92% | 42.13% | 120,372 | 2,247 | 142,842 |
| Six batches, 493,425 | XGBoost | 77.29% | 98.89% | 38.41% | 109,727 | 2,307 | 132,797 |

The combined total includes the internal and main external batches. Count each URL once. The model raised **10,645 fewer false alarms** but missed **60 more phishing URLs** than the forest in the same mode. The assigned cost fell by 7.03%. Both models still make frequent mistakes on ordinary links. This is a research demonstration. A score below the threshold does not verify a destination. Do not use this demonstration for automatic blocking or approval.

## Verify or retrain

To use the commands below in PowerShell, set `$py = ".\.venv\Scripts\python.exe"` first. On macOS or Linux substitute `.venv/bin/python` for `& $py`.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.predict "https://example.org/page"
& $py -m pytest -q
& $py verify_results.py
& $py verify_results.py --audit --rescore
& $py -m src.train --refit-only --jobs 6
& $py -m src.train --confirm-cv --jobs 6
```

- The first three commands run a prediction, software tests and an audit of the saved results. The fourth also recomputes all 45 partition checks and every validation and test score.
- The fifth command rebuilds the chosen model using only training data for learning, then compares the trees and feature tables to the bundled copy. CPU, OS and package changes may affect exact reproduction.
- The last command runs the entire XGBoost study and the additional five-fold diagnostic. It can take a while. For a faster study, omit `--confirm-cv`. Add `--rerun-baselines` to refit the four other classifier families on the small comparison folds. By default the program verifies the fold assignments and reuses the uploaded baseline fold scores.
- Each retraining command writes a separate timestamped directory in `runs/`. It leaves the packaged app untouched. Use `--run` with the path of a completed full run in `src.predict` or `verify_results.py` to test that run.

## Project map

| Location | Purpose |
|---|---|
| `app.py` | Local URL form, results and method |
| `src/boost.py`, `src/compare.py` | XGBoost parameters, label mapping and grouped comparison |
| `src/data.py`, `src/domains.py` | Read data, group related examples, check overlap |
| `src/feature_extraction.py`, `src/url_signals.py`, `src/context_signals.py` | Same 148 inputs as the uploaded project |
| `src/train.py`, `src/selection.py` | Refit, tune decision rules and save the locked configuration |
| `src/predict.py`, `src/explainability.py` | Offline prediction and TreeSHAP explanations |
| `src/evaluate.py`, `src/figures.py`, `src/monitor.py` | Evaluation, plots and labeled batch monitoring |
| `models/` | Native XGBoost model and frozen frequency tables |
| `data/`, `results/` | Prepared datasets, comparison records, generated scores, checks and figures |

See [the study method](docs/METHOD.md), [source credits](docs/SOURCES.md), [feature list](docs/FEATURES.csv) and [complete test metrics](results/metrics.csv). The [XGBoost guide](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) explains additive learning and the [scikit-learn threshold guide](https://scikit-learn.org/stable/modules/classification_threshold.html) explains separate threshold selection.

**Coursework note.** XGBoost extends the four lecture examples. The project retains their comparison. Confirm that the course allows the extension before substituting it for the Random Forest submission. Keep the datasets for noncommercial academic use and treat URL strings as potentially harmful data. Never visit dataset entries.
