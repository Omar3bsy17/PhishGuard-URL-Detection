# PhishGuard
### Detecting phishing from URL text with a Random Forest

Omar Abdelsalam · Saif Alaa · Seifeldin Shady

Run the included model immediately after installing the dependencies. The app scores the text locally and never opens a submitted page. This coursework project measures a real trade-off. Its default rule catches most phishing in the evaluation, but it raises too many false alarms for automatic blocking.

## Start on Windows in VS Code

1. Extract the ZIP. Open the **PhishGuard_Submission** folder that contains `app.py` in VS Code.
2. Open **Terminal → New Terminal**. Use PowerShell and 64-bit Python 3.12. Run the following commands from that folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If your Python 3.12 installation has no Windows launcher, replace `py -3.12` with `python`. The commands call the virtual environment directly, so PowerShell activation is optional. The first installation needs access to the Python package index. The model and prepared data are included. On later runs, use just the final command. If the browser stays closed, open the local address printed by Streamlit. Stop with Ctrl+C.

On macOS or Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m streamlit run app.py`.

## Demonstration

- In **Check a URL**, try `https://www.bbc.co.uk/news` as a text example, then the made-up `http://paypal.com.secure-login.verify-account.xyz/signin`. Select **Analyze URL** and expand the explanation. HTTP and HTTPS addresses up to 2,048 characters are accepted; the app adds `https://` if the scheme is missing. A short list of official sites is labeled separately from the model score. Do not enter credentials, private links or tokens.
- **Prioritize detection** flags a score of 4.8 out of 100 or more. **Minimize cost** raises the threshold to 10.8. **Review uncertain links** sends scores from 4.8 to below 60.7 for human review and alerts from 60.7.
- In **Test results**, change the dataset and compare the three versions on the same URLs. In **How it works**, see the classifier comparison and how the trees produce the score.

A score represents the mean of the trees’ phishing estimates. It is uncalibrated. A low score cannot verify that a site is safe. A high score can also be wrong.

## Results at a glance

A false alarm means the model flags a legitimate URL. A miss means it lets a phishing URL through. Smaller counts are better when comparing identical test sets.

| Test | Rows | Experimental false alarms | Submission false alarms | Experimental misses | Submission misses |
|---|---:|---:|---:|---:|---:|
| Internal PhiUSIIL | 34,852 | 2,378 | 1,989 | 37 | 45 |
| Main DeepURLBench comparison | 185,180 | 87,439 | 88,863 | 357 | 361 |
| Additional DeepURLBench sample | 28,991 | 12,494 | 12,636 | 37 | 35 |
| EdgePhish-5G | 231,331 | 42,389 | 43,640 | 380 | 322 |
| Fresh Yadav et al. test | 13,071 | 7,838 | 7,844 | 34 | 30 |

The submission improved internal F1 from 92.34% to 93.47%. On the main comparison its F1 fell from 49.58% to 49.17%. The experimental model made fewer errors of both types there. The new model reduced misses on three other samples. Validation results determined the default before scoring the tests.

## Check or reproduce the work

After setup, use the following commands from the same PowerShell terminal. They are optional for the demo.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_results.py
.\.venv\Scripts\python.exe verify_results.py --audit
.\.venv\Scripts\python.exe -m src.train --refit-only --jobs 4
.\.venv\Scripts\python.exe -m src.train --jobs 4 --confirm-cv
```

1. Run the automated tests including the Streamlit forms and comparison of individual tree outputs.
2. Check file hashes and reproduce the reported metrics, paired comparisons and threshold choice from the saved records.
3. Also recalculate all 45 checks between the 10 data partitions from URL text.
4. Refit the selected forest and compare the learned frequency tables, tree structure, splits and leaf values with the supplied model.
5. Repeat the full study, including the optional supplementary five-fold check. This is compute-intensive. Reduce `--jobs` if memory is limited. Each training run writes to a separate folder under `runs/` and leaves the supplied model in place.

## Project guide

| Location | What to find |
|---|---|
| `app.py` and `.streamlit/` | Local interface and settings |
| `models/` | Fitted forest, frozen frequency tables and integrity checksum |
| `src/predict.py`, `src/explainability.py` | Input checks, scoring, threshold rules and feature use along the tree paths |
| `src/feature_extraction.py`, `src/url_signals.py`, `src/context_signals.py` | All 148 feature definitions |
| `src/data.py`, `src/domains.py` | Data preparation, domain grouping and overlap checks |
| `src/compare.py`, `src/selection.py`, `src/confirmation.py`, `src/train.py` | Fold comparison, validation, confirmation and full training |
| `src/evaluate.py`, `src/figures.py`, `src/monitor.py` | Metrics, plots and labeled batch monitoring |
| `data/`, `tests/`, `results/` | Prepared samples, baseline scores, tests, selection record, raw scores, tables and figures |
| `docs/` | One-page report, Chapter 6 method, feature list and dataset sources |

**Research data warning.** Files in `data/` contain real, potentially harmful URL strings. Keep the project for noncommercial academic use, treat strings solely as data and do not visit them. Load only the trusted model from this package. Checksums detect accidental changes. They cannot establish the origin of an untrusted replacement. See [dataset credits](docs/SOURCES.md) before sharing any data.
