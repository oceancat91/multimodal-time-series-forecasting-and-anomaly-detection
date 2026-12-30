# Reproducing the experiments

All commands run at the repository root. The reference runs used CPython 3.13.14 on Windows with NumPy, scikit-learn and other dependencies pinned in [requirements.txt](requirements.txt). The code fixes its random seed to 20261230. Use the same environment and one BLAS/OpenMP thread for exact replay. Different operating systems and numerical libraries can change floating-point tie handling.

## Check the published evidence

The first command requires only Python's standard library. It checks 28 JSON files against the replay manifests, independently reconstructs macro scores from per-stream MAE and validates the paper tables. It does not rerun any model.

~~~sh
python evidence.py
python -m pip install -r requirements.txt
python -m pytest -q
~~~

For the reference CPU configuration, set the following before the remaining steps. In PowerShell use

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONUTF8='1'
~~~

For a POSIX shell use

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
~~~

## Public data and training

[News](NEWS.md) and [BGL](BGL.md) include source attribution, licensing, clocks and input rules. Both preparation programs download verified archives. For an offline run supply the original ZIP using `--archive PATH`. The experiment scripts write into the ignored `.local` directory. The tests use synthetic examples only.

~~~sh
python news.py
python bgl.py
python experiment.py news dev
python experiment.py news test
python audit_report.py news --data .local/news.npz --runs .local/news
python experiment.py bgl dev
python experiment.py bgl test
python audit_report.py bgl --data .local/bgl.npz --runs .local/bgl
python online.py news
python audit_online.py news
python online.py bgl
python audit_online.py bgl
~~~

## Restricted archive

Supply the original Social Sense cleaned CSV with SHA-256 `42d5d51e1ede29e839d0ec7f7def6f658a36faaa0de5231687e5703bb4b2ffc7`. The input reader accesses only platform, publish_time and text. Publication time is converted to Asia/Shanghai. All records contribute to counts, including replies and empty texts. Character bigrams and trigrams from the first 384 cleaned characters are hashed per record, binarized per record, summed by bin and L2 normalized. The aggregate input includes all zero-count bins.

~~~sh
python social.py /path/to/all_cleaned.csv
python social.py /path/to/all_cleaned.csv --earlier
python experiment.py social dev
python experiment.py social test
python audit_report.py social --data .local/social.npz --runs .local/social
python online.py social
python audit_online.py social
python online.py earlier
python audit_online.py earlier
~~~

The earlier cohort uses Bilibili, Weibo and Xiaohongshu. It has 2,208 bins from July through December 2025. The 2026 archive adds Douyin and Kuaishou. Its 2,760 bins end on August 18. A zero count can include an acquisition gap. Reconstructing counts does not verify historical availability or the original deduplication process.

## Independent replay

1. Use a second clean clone and rerun the relevant commands with the same ZIP/CSV bytes. Do not reuse the first run's prepared arrays. The recorded 001 replay regenerated all three panels. The 002 replay read those independently regenerated panels and separately rebuilt the earlier cohort.
2. In the first clone, compare the second clone's `.local` to the first. These examples export a separate copy under `.local/checked`, leaving the published files intact. For all panels including the restricted archive, omit `--datasets news bgl` from both commands.
3. Compare the generated JSON with the corresponding versioned results. The script normalizes line endings on export. The original and replay runs must match byte-for-byte on the same host before export. NPZ comparison uses the actual arrays including dtype and shape, making container timestamps irrelevant.

~~~sh
python collect.py ../second-clone/.local --datasets news bgl --dest .local/checked/001
python collect_online.py ../second-clone/.local/002 --datasets news bgl --dest .local/checked/002
git diff --no-index results/001/news .local/checked/001/news
git diff --no-index results/001/bgl .local/checked/001/bgl
git diff --no-index results/002/news .local/checked/002/news
git diff --no-index results/002/bgl .local/checked/002/bgl
~~~

The first experiment was evaluated at [1c1fe92](https://github.com/oceancat91/multimodal-time-series-forecasting-and-anomaly-detection/commit/1c1fe927788eb66331691076c1de63d70566af61). The second was evaluated at [446cf09](https://github.com/oceancat91/multimodal-time-series-forecasting-and-anomaly-detection/commit/446cf096b4043aac3f602790b035b49e4f7fed58). Current main includes both experiments and the export helpers. These checks establish same-host repeatability and independent evaluation of stored predictions. They do not establish reproducibility across different acquisition pipelines.

## Reading the results

* `metrics.json` contains absolute count errors in the horizon order recorded in `report.json`, plus segment and hourly detection outcomes when independent alert labels are available. A zero delay means the alarm fired during the first labelled hour.
* `report.json` gives the selected numeric comparator, macro scaled MAE, input and prediction fingerprints, and relative gains of `full` over each comparator for three block sizes. For 001 detector thresholds follow the saved arm order. The first and last dates are bin starts. Detection uses the same right-truncated window as forecasting.
* `replication.json` records independent checks, identical arrays and normalized SHA-256 hashes. The independent scoring code reconstructs truth, scores and thresholds, computes average precision with ties, and recomputes intervals with bootstrap multiplicities. Experiment 002 checks correction optimality by directional derivatives. The control `rolling` is a diagnostic in 002 and is outside the registered selection pool.
* `python evidence.py --write` regenerates [paper/tables.md](paper/tables.md) from the verified aggregates.
