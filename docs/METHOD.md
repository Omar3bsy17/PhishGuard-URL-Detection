# PhishGuard study method and evidence

## 1. Question and prediction rule

Can a URL-only classifier catch phishing while reducing the false alarms caused by the unusually uniform legitimate homepages in PhiUSIIL? Phishing is the positive event even though its stored label is **0**. Legitimate is **1**. An alert on a legitimate URL is a false positive (FP). A phishing URL below the cutoff is a false negative (FN).

The supplied Random Forest release and this XGBoost version use the same training pool of 642,672 URLs and the same 148 ordered input definitions. This new fit preserves the supplied prepared data. The earlier XGBoost trial's exact settings and model were unavailable. All XGBoost results below were generated for the packaged model.

The Chapter 6 slide numbers here are inherited from the submitted method notes. The comparison retains the four lecture baselines. XGBoost is an extension beyond those examples. Course approval for that extension has not been established.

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

## 3. Training and comparison

**Slides 15–17, 21–27, 29–33 and 35–38 in the supplied notes.** We used the same 62,696 training URLs sampled by linked group (seed 714) and the same five stratified group folds (seed 21). The code checks every assignment against the uploaded fold CSV. Each fold builds new reference tables from a subset of its training groups (seed 202). None of the held-fold rows supplies counts, labels or statistics to its training data.

The submitted Random Forest, decision tree, logistic regression and k-NN comparison records were imported after matching the folds. To recompute them too, use `python -m src.train --rerun-baselines --confirm-cv`. Their best settings per family appear in `results/comparison.csv`, the lecture examples in `results/lecture_settings.csv`, and all candidates in `results/grid.csv`.

The four XGBoost candidates differ only in maximum depth. Each adds 350 trees at learning rate 0.08 using a binary logistic objective, CPU histogram training, minimum child weight 3, 85% row and feature sampling, L2 regularization 2 and seed 42. We chose these settings for this edition. The source label 0 becomes the positive booster target 1. We use the phishing score in column 1. The probability cutoff during CV is 0.5. Data and result labels remain in source convention.

| Maximum depth | Training F1 | Held-fold F1 | Fold SD |
|---:|---:|---:|---:|
| 4 | 88.09% | 82.61% | 1.84 pp |
| 6 | 93.67% | 83.04% | 1.88 pp |
| 8 | 98.13% | 83.04% | 1.98 pp |
| **10** | **99.79%** | **83.15%** | **2.02 pp** |

The highest mean held-fold phishing F1 selected depth 10. An exact tie favors the shallower tree. SD describes the five fold scores, with divisor five. The chosen setting has a **16.63 percentage point training gap**. Its lead over depth 6 is only 0.11 points. Both results suggest that a deeper tree can fit specific training examples while adding little on new groups. The selected model's held-fold F1 rose from 80.77% to 82.07% to 83.15% as the share of fitting groups grew from 25% to 50% to 100%. The reference subset within each fold was fixed for this learning curve.

The strongest earlier forest on these folds averaged 81.99% F1. XGBoost scored higher on each fold, with a mean gap of 1.16 points (paired t = 5.68, df = 4, two-sided p = 0.0047). Treat the test as descriptive. Settings were selected on the same folds and training folds overlap. The deployed forest in the upload used a different setting selected under a validation miss constraint. We compare that saved forest's scores in the test tables.

The optional confirmation run evaluates the selected depth on five grouped folds covering all 454,468 classifier rows, conditional on the disjoint training reference set. It uses 50/100 as a diagnostic. This supplementary run averaged 88.81% phishing F1 with a fold SD of 0.49 percentage points. Its results in `results/xgboost_confirmation.csv` do not determine the deployment cutoff.

## 4. Decision rule

**Slides 39, 43–44 and 46–47 in the supplied notes.** We refitted the winning configuration on all 454,468 classifier rows. The three validation batches total 234,524 URLs. For each batch, we count a false alarm as 1 and a missed phishing URL as 10. These are relative penalties set by the project. Training uses the logistic objective. The error penalties enter the separate threshold choice.

For each of the 1,001 candidate thresholds from 0 to 1 in steps of 0.001, calculate `(FP + 10 × FN) / rows` for each validation batch, then average those three rates equally. This gives a small validation batch the same influence as a large one. Ties favor fewer total misses and then a lower cutoff. A score exactly at the cutoff triggers an alert.

| Validation batch | Rows | False alarms at 6.2 | Misses at 6.2 | Cost per URL |
|---|---:|---:|---:|---:|
| PhiUSIIL | 35,308 | 391 | 89 | 0.036281 |
| DeepURLBench June | 22,681 | 6,951 | 106 | 0.353203 |
| DeepURLBench November and December | 176,535 | 35,968 | 2,299 | 0.333973 |

**Minimize cost** chose **6.2/100** with mean validation cost 0.241152. This is the minimum on the project's grid. The app uses the score before rounding. A new operating environment could warrant a different threshold.

**Prioritize detection** applies the original additional limits of 45, 46 and 1,069 validation misses. The best eligible cutoff was 2.0/100. The eligibility column in `validation_thresholds.csv` pertains only to this mode. **Review uncertain links** uses 2.0 as the lower cutoff and 63.9 as the upper one. At 63.9, each validation batch has at most 5% false alarms. Review cases stay unresolved and are counted separately.

The selection record, model files and checksums were written before test scoring. `results/selection.json` stores the cutoff, parameters, feature order and model digests. `verify_results.py` replays all validation cutoffs, including an independent comparison of every validation score against each threshold.

## 5. Test results

Each row below compares both models using their own validation-selected **Minimize cost** cutoff. The Random Forest cutoff was 10.8/100. The XGBoost cutoff is 6.2/100. Their score scales differ. These scores are uncalibrated and low scores cannot establish that a link is safe.

| Test batch | URLs | RF cost | XGBoost cost | XGBoost false alarms | XGBoost misses |
|---|---:|---:|---:|---:|---:|
| PhiUSIIL internal | 34,852 | 1,709 | 1,426 | 456 | 97 |
| DeepURLBench August | 123,141 | 51,746 | 48,062 | 39,912 | 815 |
| DeepURLBench January and February | 62,039 | 25,915 | 23,747 | 22,877 | 87 |
| DeepURLBench additional | 28,991 | 10,698 | 9,721 | 8,841 | 88 |
| EdgePhish-5G | 231,331 | 45,200 | 42,213 | 30,603 | 1,161 |
| Yadav et al. | 13,071 | 7,574 | 7,628 | 7,038 | 59 |
| **Total** | **493,425** | **142,842** | **132,797** | **109,727** | **2,307** |

- Overall, the booster corrected 19,348 earlier false alarms and introduced 8,703 others. It caught 831 previously missed phishing URLs but missed 891 that the forest caught. This saved 10,645 false alarms at the expense of 60 more misses. The resulting score is 7.03% lower in cost.
- The main comparison pools the August and January–February batches. It contains 185,180 URLs already counted above. The booster flagged 62,789 of 141,656 legitimate URLs and missed 902 of 43,524 phishing URLs. The forest flagged 68,941 and missed 872. At 44.32%, the booster's false alarm rate is still too high for automatic blocking.
- On Yadav et al., the booster raised 174 more false alarms and missed 12 fewer phishing URLs. Its cost rose by 54 units. The pooled improvement therefore does not hold for every source.
- A 1% missed-phishing target was not imposed in Minimize cost mode. XGBoost missed 1.11% of phishing across the six batches. In detection mode it missed 0.40% and the false alarm rate rose from 38.41% to 50.31%.

The six test sets are held out from this fit and selection, but were used in previous experiments. The main DeepURLBench comparison shares a source with training. Its August batch predates part of validation. This is not a strictly forward-in-time study. The Yadav and EdgePhish collections are separate sources. The sample composition, particularly homepage-only legitimate examples in two collections, limits the generality of these results. Common attack-family labels are unavailable. Future validation should include previously unused sources with ordinary pages, subdomains and queries.

Read `results/metrics.csv` for unrounded rates and counts. The row key `external` is the combined main comparison. The key `overall` covers each test URL once. Use `results/review.csv` for referrals and `results/paired_errors.csv` for corrected and introduced errors. Recall = TP / (TP + FN), precision = TP / (TP + FP), false alarm rate = FP / (FP + TN), missed-phishing rate = FN / (FN + TP) and F1 = 2TP / (2TP + FP + FN).

## 6. App and monitoring

The model uses XGBoost's native UBJ format. Frozen tables are compressed JSON. Prediction validates the checksums, feature names, default mode and class mapping. Each explanation uses native TreeSHAP contributions from the same booster. The bias term plus all contributions equals the raw margin up to floating-point precision. The three largest contributions are shown with their direction and log-odds units. They describe model behavior and do not establish causation.

For monthly checks, gather representative new URLs with verified labels, including links below the cutoff. Remove sensitive parameters and duplicates. Keep both classes and the same sampling method. In the active environment run `python -m src.monitor batch.csv --history monitoring.csv`. The CSV needs URL and label columns (0 for phishing, 1 for legitimate). The program writes aggregate metrics only. Investigate sustained changes in recall, false alarm rate and source mix. If retraining, reserve a later untouched test set before making choices.

## Technical references

- [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) explains how successive trees modify the score.
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html) documents the classifier and `pred_contribs` output.
- [Model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) describes saving and loading native models.
- [Tuning classification thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html) explains the separation of training and decision thresholds.
- [Dataset credits and preparation notes](SOURCES.md) identify all sources in the uploaded partitions.
