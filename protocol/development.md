# Development log for 001

* The first attempted development run halted before scoring. Mixing vector and scalar indexing in the alarm calculation moved the time axis before the model axis. We now slice the horizon first. A synthetic perfect predictor and an independent alarm reconstruction check time alignment.
* Prefix-only development scoring retained every arm and the registered model settings. Social and news select `numeric_feedback` for forecasting. BGL selects `numeric` for forecasting and `numeric_feedback` for detection. The full model narrowly led the selected social model and trailed on the other two panels. No new hyperparameters were selected.
* The raw scores were checked against the independent scorer. The development artifacts below also lock the selected models and calibration thresholds for full replay.

| Panel | Development artifact SHA-256 |
| --- | --- |
| Social | `3c6f291e33b8616ca53a1557f978a6805ff4a307a86439ce98d71790f521a9ab` |
| News | `7611d793a4990da9c796f3a705d7e6008b44e3c3e7d21b0b8c788b67c810c1e8` |
| BGL | `457969aef51b5d1916a0e309523ae17d3ba58b6d8ce2e42074dfc5a4cfd9e9be` |

The digest hashes named arrays, shapes, dtypes and payloads in sorted key order. It is independent of ZIP metadata.
