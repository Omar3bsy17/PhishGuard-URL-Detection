# Follow-up experiments (not the submitted model)

The app, model, results and tests in this project are unchanged.

## Overfitting check
v2 = www. removed and 45,346 legitimate URLs added (max_depth 26, min_samples_leaf 2).
v3 = same data with max_depth 16, min_samples_leaf 10.

| Measure | v2 | v3 |
|---|---|---|
| Training AUC (60,000 rows) | 0.995 | 0.972 |
| iv AUC | 0.991 | 0.992 |
| dev AUC | 0.923 | 0.919 |
| validation AUC | 0.916 | 0.913 |

The training gap narrowed, but unseen-data performance did not clearly improve.
The setting was chosen on validation data from 40-tree trials.

## Default cutoff, false alarms / phishing caught (%)
| Test | Submitted | v2 | v3 |
|---|---|---|---|
| it | 9.8 / 99.7 | 55.9 / 99.9 | 56.0 / 99.8 |
| august | 67.6 / 99.2 | 73.1 / 99.5 | 69.9 / 99.4 |
| confirm | 55.8 / 99.0 | 65.4 / 99.4 | 62.4 / 99.2 |
| blind | 52.1 / 99.3 | 61.8 / 99.4 | 58.7 / 99.2 |
| other_source | 48.3 / 99.8 | 55.0 / 99.9 | 47.4 / 99.8 |
| fresh | 85.9 / 99.2 | 84.0 / 99.3 | 85.7 / 99.3 |

## Limitations
- All legitimate PhiUSIIL URLs start with https://www., which likely flatters the internal result.
- The original test sets influenced these experiments, so they are no longer untouched.
- Added URLs come from github.com/ada-url/url-various-datasets and were not checked one by one.
