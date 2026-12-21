# PhishGuard methodology and Chapter 6 evidence

## 1. Question and prediction rule

Can a URL-only classifier catch phishing while reducing the false alarms caused by the unusually uniform legitimate homepages in PhiUSIIL? Phishing is the positive event even though its stored label is **0**. Legitimate is **1**. An alert on a legitimate URL is a false positive (FP). A phishing URL below the cutoff is a false negative (FN).

The original program trained on 165,210 PhiUSIIL rows with 43 features. The experimental and submission programs both use 642,672 training rows and 148 features. This submission keeps the experimental data and features, compares models using five grouped folds, changes the number of features considered at a split from 12 to 16, and selects a new threshold on validation data. A separate dataset was added only for final evaluation. No trusted-site list affects the model score or any reported result. The web app alone shows a "Known official site" verdict for a short, hand-picked list of exact HTTPS hostnames (`src/known_hosts.py`), because the forest raises false alarms on many well-known addresses. This override has not been evaluated as a detector.

## 2. Data separation and fitted features

**Slides 9, 16–19, 29–33 and 46–47.** See [sources and partitions](SOURCES.md), [all feature names](FEATURES.csv) and the CSV audits in `results/`.

The program connects training rows if they share either a registrable domain or an identical original 43-feature profile, including transitive connections. These components stay together during group sampling and splitting. The offline suffix list groups private hosting tenants under their ICANN parent. IP addresses stay intact. Unknown suffixes fall back to the last two labels.

The 45 pairings of 10 distinct data partitions had zero shared URL strings, normalized hosts, parent domains or hashed 43-feature profiles. The 148 inputs include all 43, so matching complete profiles would also match the first 43. The same checks run across the five comparison folds and between the feature reference and classifier portions. This limits leakage. It does not rule out similar pages, shared collection artifacts or the same campaign on unrelated domains.

| Positions | Inputs | Interpretation |
|---|---:|---|
| 1–17 | 17 | Original lengths, counts, HTTPS, IP, port and URL structure |
| 18–43 | 26 | Occurrences of each letter in the hostname |
| 44–84 | 41 | Name and path structure, entropy, digits, suffix, query and fragment information |
| 85–103 | 19 | Relative frequencies and support for hostname and path triples, path terms, suffixes and file extensions |
| 104–148 | 45 | Nine summaries for each of five fragment families, including sequences in domain names, hostnames and paths, host terms and the first directory |

An independent subset of **188,204 training URLs** supplies frequency tables. Each fragment counts at most once per URL. The code drops fragments seen in fewer than ten training examples and smooths the phishing-to-legitimate frequency ratios. The other **454,468 training URLs** fit the classifier. A training example therefore cannot add its own label to its feature table. The app uses these frozen tables and the same feature functions as training. No website content, online reputation service or dataset-supplied numeric feature is used.

## 3. Comparison and fit diagnosis

**Slides 15–17, 21–27, 29–33 and 35–38.** The direct four-model study uses a fixed 10% sample of linked training groups (seed 714, 62,696 URLs) to keep exact k-nearest neighbors practical. Each candidate gets the same five stratified group folds (seed 21), with fresh frequency tables made inside each training fold. Logistic regression and k-NN fit their scalers inside pipelines. Each model uses its standard class decision for this comparison. Reported SD describes the five fold scores with divisor 5.

| Best setting per family | Training F1 | Held-fold phishing F1 ± SD |
|---|---:|---:|
| Random Forest, unrestricted depth | 100.00% | 81.99% ± 1.84 pp |
| Decision Tree, depth 8 | 82.86% | 77.65% ± 1.83 pp |
| k-NN, k = 5 | 87.05% | 75.47% ± 1.82 pp |
| Logistic Regression | 76.98% | 74.83% ± 2.19 pp |

The four example settings from slide 71 appear separately in `results/lecture_settings.csv`. The depth-5 tree there scored 75.65% mean F1. The depth-8 tree above won the tree grid.

**Paired results.** The highest-F1 forest beat the best tree in five folds out of five, averaging +4.34 percentage points (two-sided paired t-test, df = 4, p ≈ 0.000048). The settings were chosen on these folds and fold training sets overlap. Treat p-values as descriptive. They cannot establish that a new source will show the same gain.

**Feature check.** Two depth-26 forests used identical training rows and the square-root feature sampling rule. Moving from 43 to 148 inputs increased mean held-fold F1 from 74.50% to 81.57%. This measures the extra features together on mixed data. It does not isolate individual columns or describe the original saved model's test accuracy.

**What the curves show.** A one-level decision tree underfits (60.67% train, 58.58% held). At depth 20, its training F1 rises to 97.61% while held-fold F1 falls to 74.90% from 77.65% at depth 8. The unrestricted forest also overfits, with an 18.01-point gap. The selected forest still has a 17.34-point gap (99.03% versus 81.68%). For the experimental forest, increasing the training groups from 25% to 50% to 100% yielded 79.18%, 80.17% and 81.57% held-fold F1 with a fixed reference inside each fold. More varied training data merits further study.

**Supplementary check.** The selected forest was also checked with five grouped folds across all 454,468 classifier rows, conditional on the separate fixed reference. Mean phishing F1 at 50/100 was 87.81% ± 0.53 points. This is a training diagnostic with more data and a different cutoff. Use the test results below to describe the deployed rule.

See `grid.csv`, `fold_scores.csv`, `comparison.csv`, `paired.csv`, `learning_curve.csv`, `validation_curve.csv` and `forest_confirmation.csv` under `results/`.

## 4. Choosing the deployed forest

**Slides 39, 43–44 and 46–47.** Random Forest was the specified model family and had the highest cross-validation F1. The 200-tree experimental configuration plus the two highest-scoring other 200-tree configurations were refitted with the full training pool. Each tree uses 300,000 bootstrap draws. Selection then scanned **1,001 thresholds** per configuration on each of three validation sets, from 0 to 100 in steps of 0.1. The score is the mean of the phishing fractions in the reached leaves, multiplied by 100 for display.

The project assigns ten cost units to a miss and one to a false alarm. This is a project assumption reflecting the priority given to missed phishing. For each threshold, compute (FP + 10 × FN) / rows per validation set, then average the three rates equally. To protect recall, also require at most the experimental forest's number of misses at 5.4 on each split. Ties within a configuration favor fewer total misses and then the smaller cutoff.

| Configuration | Eligible cutoff | Mean validation cost per URL |
|---|---:|---:|
| Depth 26, minimum leaf 2, 12 features per split | 5.4 | 0.301864 |
| Unrestricted depth, minimum leaf 1, 12 features per split | 5.1 | 0.305263 |
| Depth 26, minimum leaf 2, 16 features per split | **4.8** | **0.299675** |

The chosen forest missed 41, 34 and 1,063 phishing URLs on the three validation sets. Their limits were 45, 46 and 1,069. The margin was small. These limits provide no guarantee for test data. The selection record and checksum were written before the final evaluation. `src/selection.py` receives training and validation inputs only. The app applies the threshold before rounding.

**Two optional policies** were fixed on validation as well. Without the recall limits, 10.8 minimized cost. At 60.7, each validation set had a false alarm rate of at most 5%. Review mode leaves scores from 4.8 up to 60.7 unresolved for a human. The upper cutoff can exceed 5% false alarms on new data.

## 5. Final evaluation and limits

Counts in `results/metrics.csv` compare all models at their own thresholds. `results/paired_errors.csv` shows which errors were corrected and introduced, while `results/review.csv` keeps referrals separate. Charts are in `results/figures/`. Recall = TP / (TP + FN). Precision = TP / (TP + FP). False alarm rate = FP / (FP + TN). F1 = 2TP / (2TP + FP + FN). Average precision and ROC AUC use all scores.

- On the 185,180-row comparison, the new default caught 43,163 of 43,524 phishing URLs but also flagged 88,863 of 141,656 legitimate URLs. It made **377 fewer misses and 49,059 fewer false alarms than the original**, yet made **4 more misses and 1,424 more false alarms than the experimental model**.
- The 10.8 cutoff reduced false alarms there to 68,941 and increased misses to 872. In review mode, 91,812 URLs required human review, including 11,523 phishing URLs. A referral is not a successful detection unless the reviewer resolves it.
- The new source contained 3,938 phishing and 9,133 legitimate URLs. The default missed 30 phishing URLs and flagged 7,844 legitimate URLs. This high false alarm rate limits practical use. Retain human oversight and describe the system as an academic classifier.
- The earlier test sets were used in previous project comparisons. They are informative for regression checks. The fresh source was reserved for this release. All comparisons use the same rows within a test. No test labels were used for fitting or choosing the release cutoff. Original and fresh legitimate samples are unusually uniform. Some evaluation dates precede validation dates. A strict future-period evaluation and a labeled holdout of unseen attack families remain open because suitable common timestamps and family identifiers are unavailable.

## 6. Monitoring over time

**Slides 46–47.** The app keeps no prediction history. For monthly checks, gather a new representative sample with independently verified labels, including unflagged URLs. Remove duplicates and credentials. Keep the same sampling method and include both classes. Run this command in an activated environment.

```powershell
python -m src.monitor batch.csv --history monitoring.csv
```

The input CSV needs `URL` and `label` columns with codes 0 and 1. The script reports changes in recall and false alarm rate versus the last comparable batch and stores aggregate metrics only. Investigate sustained changes, review the error cases and check for changes in source mix or label quality. If retraining is justified, use a later untouched evaluation set and repeat the grouping and validation protocol. Monitoring needs new labels and does not run automatically.

## Known limitation and future work

The model raises many false alarms on external legitimate URLs. One likely cause is a data collection artifact: legitimate homepages in training rarely end in a slash. Smaller exploratory changes (retraining with added slashes, or removing the slash before scoring) reduced some false alarms but missed more phishing, so neither was adopted. Future work needs more varied legitimate URLs and a new held-out test set.
