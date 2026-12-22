# Datasets and preparation

This noncommercial academic project stores filtered URL text, the binary class and source name in compressed Parquet files. Sources retain their respective terms. Redistribution or publication requires checking those terms. The original dataset remains part of the project. No full web pages, downloaded scripts or active browsing are required. The URLs themselves may be dangerous.

## Data in the ZIP

| File in data/ | Source and role | Rows | Phishing | Legitimate |
|---|---|---:|---:|---:|
| training.parquet | PhiUSIIL training rows | 165,210 | 70,979 | 94,231 |
| training.parquet | DeepURLBench training rows | 332,842 | 97,870 | 234,972 |
| training.parquet | PhreshPhish training rows | 136,367 | 66,367 | 70,000 |
| training.parquet | ISCX-URL2016 training rows | 8,253 | 6,654 | 1,599 |
| iv.parquet | PhiUSIIL internal validation | 35,308 | 14,950 | 20,358 |
| dev.parquet | DeepURLBench June 2022 validation | 22,681 | 3,561 | 19,120 |
| validation.parquet | DeepURLBench November–December 2022 validation | 176,535 | 72,024 | 104,511 |
| it.parquet | PhiUSIIL internal test | 34,852 | 14,591 | 20,261 |
| august.parquet | DeepURLBench August 2022 test | 123,141 | 40,055 | 83,086 |
| confirm.parquet | DeepURLBench January–February 2023 test | 62,039 | 3,469 | 58,570 |
| blind.parquet | Additional DeepURLBench test, July–August 2022 | 28,991 | 4,715 | 24,276 |
| other_source.parquet | EdgePhish-5G test | 231,331 | 140,951 | 90,380 |
| fresh.parquet | Yadav et al. v2, held-out source test | 13,071 | 3,938 | 9,133 |

The four training entries are parts of one file. Original prepared data and sampling details below come from the supplied project. The new audit recomputes counts and overlap checks on those prepared files. The 235,370 PhiUSIIL rows here are the original project's prepared training, validation and test partitions. The original preprocessing removed 425 duplicate URLs from 235,795 raw rows. The main external result pools August and confirmation for 185,180 unique URLs. Count those rows just once. DeepURLBench provides different rows to training, validation and tests. EdgePhish-5G and Yadav et al. supply test data only.

## Processing and reuse

- Preserve the experimental project's exact training pool. Supplemental DeepURLBench training URLs come from January 2020 to May 2022, using row groups 12–15 of the release without DNS. Sampling capped this data at six URLs per parent. PhreshPhish and ISCX were capped at eight per domain with at most 70,000 per PhreshPhish class. Duplicate and conflicting URL records were screened. These filters affect class ratios and measured rates.
- The internal legitimate training examples had no paths. The added data brought 210,454 legitimate URLs with paths. DeepURLBench includes few query strings. Neither this set nor the original captures all real browsing patterns.
- For the Yadav et al. source, start with the 60,000 raw addresses and labels from `merged_features_final.csv`. Trim strings, map the labels, remove conflicting labels and exact duplicates, and keep HTTP(S) strings of up to 2,048 characters with a nonempty host free of whitespace. Exclude matches on parent domain or original feature profile against the project partitions and earlier study pools. Shuffle with seed 216 and cap at 20 rows per domain. All retained legitimate examples in this source are homepages. Filtering changes the class mix. This test measures transfer to a curated sample.
- Earlier benchmark rows are scored as provided, including a long internal URL above the interactive input limit. The web form applies stricter validation to user input. Comparisons in `data/baselines/` store aligned labels and unrounded scores for the earlier models, with no need to retrain them. Earlier scores come from the experimental project. The originally supplied forest scores for all six test sets are also preserved in `data/rf_submission/` for auditing. They are compared with the newly fitted XGBoost model on the original row order. This build repeats earlier test collections and does not introduce a new external holdout.
- Training is reproducible from the prepared files, without downloading the original corpora or recreating historical sampling pools. The earlier forest model files and upstream source archives are outside this edition. This release uses the prepared data supplied with the Random Forest submission exclusively. `data/checksums.json` identifies the prepared input files. See `results/datasets.csv` and `results/overlap.csv` for independent counts and intersection checks.

## Attribution

The project filters and combines subsets, standardizes the labels and creates URL-derived statistics and fitted models. These adaptations do not imply endorsement by the source authors.

- A. Prasad and S. Chandra, [PhiUSIIL](https://archive.ics.uci.edu/dataset/967), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original project supplied the CSV and split.
- Deep Instinct Research Team, [DeepURLBench](https://huggingface.co/datasets/DeepInstinct/DeepURLBench), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). New rows used revision 945f24e377db6a605e6a43a18e479451d9c1e61d.
- Dalton et al., [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Mamun et al., [ISCX-URL2016](https://www.unb.ca/cic/datasets/url-2016.html), Canadian Institute for Cybersecurity. Only benign and phishing lists from the [GramBeddings mirror](https://github.com/fcdalgic/GramBeddings/tree/222157e1a61a01783383d1632269ad13a7542d96/data/ISCXURL2016) were used.
- Hassan S. AlBattra, [EdgePhish-5G](https://doi.org/10.5281/zenodo.19371661), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- D. K. Yadav, M. Tejash, S. Panda, P. Mishra, S. Nayak and A. A. Sekh, [Phishing and Legitimate Websites Dataset v2](https://doi.org/10.5281/zenodo.23477065), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
