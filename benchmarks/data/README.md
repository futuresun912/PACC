# Rebuild the 12 IJCAI 2015 datasets

Run these commands from the project root. Python prepares the inputs once. Training, prediction and evaluation read the resulting MATLAB files directly.

~~~sh
python3 -m pip install numpy scipy libarchive-c
python3 benchmarks/data/prepare.py --out input --cache raw
python3 benchmarks/data/prepare.py --out input --verify
~~~

Birds and Genbase also require the system libarchive shared library with RAR support. Versions used for verification were Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and libarchive-c 5.3. Append lowercase names for a subset, for example `scene flags`. After caching the downloads, use `--offline` with the same cache path. Use `--verify` to check prepared matrices without accessing the original files. Keep `raw` and `input` separate and outside distributable code archives. Dataset rights and terms remain with their providers.

Each `input/<dataset>.mat` contains double-precision `X` of size N × D and binary double-precision `Y` of size N × L, one observation per row. Six binary feature matrices use sparse storage. No learned transforms, row filtering, normalization, shuffling or split generation occur here. Apply data-dependent preprocessing inside the training partition. In particular, the two source partitions of Birds and Flags are combined for cross-validation.

## Input audit

[inputs.csv](inputs.csv) records the source filename and digest, numerical digest, storage, dimensions, nonzero features, positive labels, empty label sets and counts of distinct label combinations. [prepare.py](prepare.py) checks the original file before decoding and checks both the decoded and the saved matrices. A mismatched existing file raises an error. The numerical digest includes both matrices in order and excludes the MAT header timestamp and compression. See `fingerprint` for its byte convention.

The instance counts, label counts and cardinalities rounded to two decimals agree with Sun and Kudo (IJCAI 2015), Table 2. The Genbase column count differs by the protein identifier described below. Published per-row assignments, random seeds and original file hashes are unknown. Matching these statistics alone cannot establish identical training or testing conditions.

| File stem | N | D | L | Positives | Cardinality | Empty rows |
|---|---:|---:|---:|---:|---:|---:|
| scene | 2407 | 294 | 6 | 2585 | 1.07 | 0 |
| emotions | 593 | 72 | 6 | 1108 | 1.87 | 0 |
| flags | 194 | 19 | 7 | 658 | 3.39 | 0 |
| yeast | 2417 | 103 | 14 | 10241 | 4.24 | 0 |
| birds | 645 | 260 | 19 | 654 | 1.01 | 294 |
| genbase | 662 | 1185 | 27 | 829 | 1.25 | 0 |
| medical | 978 | 1449 | 45 | 1218 | 1.25 | 0 |
| enron | 1702 | 1001 | 53 | 5750 | 3.38 | 0 |
| languagelog | 1460 | 1004 | 75 | 1723 | 1.18 | 207 |
| mediamill | 43907 | 120 | 101 | 192118 | 4.38 | 1730 |
| bibtex | 7395 | 1836 | 159 | 17762 | 2.40 | 0 |
| corel5k | 5000 | 499 | 374 | 17610 | 3.52 | 0 |

## Provenance and coding

- [MLC toolbox, pinned revision](https://github.com/futuresun912/MLC_toolbox/tree/b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile) supplies Scene, Emotions, Yeast, Medical, Enron, Mediamill, Bibtex and Corel5k. Preserve the row order of `data` and transpose `target`.
- [Mulan Flags](https://downloads.sourceforge.net/project/mulan/datasets/flags.zip) supplies 129 and 65 examples in train then test order. The combined rows match the full ARFF as a multiset. The four multi-category fields are columns 1, 2, 5 and 6. Binary fields occupy 15–19. Column 9 is the supplied colour count. It matches the number of positive labels on 180 of 194 examples and is read directly from X. The label order is red, green, blue, yellow, white, black, orange. The archive requests citation of Gonçalves, Plastino and Freitas, *A Genetic Algorithm for Optimizing the Label Ordering in Multi-Label Classifier Chains*, ICTAI 2013, pp. 469–476.
- [Mulan Birds](https://downloads.sourceforge.net/project/mulan/datasets/birds.rar) supplies 322 and 323 examples in train then test order. Column 259 indicates whether segments exist, and 260 is a nominal location code with 12 observed levels. The last 19 columns of the original ARFF are labels. All 645 input vectors are distinct.
- [Mulan Genbase](https://downloads.sourceforge.net/project/mulan/datasets/genbase.rar) contains 1,186 non-label fields in the full `genbase.arff`. The first field is a distinct protein identifier for each of the 662 examples. Exclude that field and convert the 1,185 yes/no attributes to binary. The archive's two separate partitions together contain 661 unique IDs. They repeat Q9XEL8 and omit O88658. The full ARFF after ID removal matches the pinned toolbox's Genbase predictors and labels entry by entry.
- [MEKA LanguageLog](https://downloads.sourceforge.net/project/meka/Datasets/LLOG-F.arff) declares `LangLog: -C 75`. Read the **first** 75 columns as labels and the remaining 1,004 as predictors. Using the final 75 columns as labels would put true labels in X. There are 1,256 distinct predictor vectors. The two repeated groups of 187 and 19 rows have only empty label sets. Keep them for the paper-style evaluation, and distinguish ordinary random folds from experiments separating duplicate inputs. Results on random folds can benefit from repeated inputs.

## Repeated features and proxy columns

Run `python3 benchmarks/data/profile_inputs.py input input_profile.csv` after verification. This read-only study counts rows in repeated predictor groups, counts distinct (X,Y) pairs, and lists binary feature columns exactly equal to nonconstant label columns. Its output does not enter fitting. Column equality is descriptive. It cannot by itself establish data leakage or an error in the supplied schema.

The public Genbase inputs have 206 distinct vectors among 662 rows. Twenty label columns have at least one identical predictor. In Medical the eight matching labels have at most four positive examples each. In Bibtex features 952 and 1824 match label 135. The full Mulan ARFF names these fields iupap, xxiii and TAG_statphys23 respectively. Keep features in the original comparison. The separate Genbase stress test groups identical inputs and also measures removing equivalent predictors using only each training fold. The Enron and LanguageLog group checks keep exact copies together. Flags has an additional sensitivity test omitting the supplied number of colours. See run_groups.m and run_sensitivity.m.
