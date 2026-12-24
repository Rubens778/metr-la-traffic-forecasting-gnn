# METR-LA data

Speeds from 207 road sensors in Los Angeles, one value every 5 minutes, in miles per hour.
This is the benchmark version published with DCRNN (Li et al., 2018, https://arxiv.org/abs/1707.01926).

## Files
| File | Content | SHA-256 |
|---|---|---|
| `METR-LA.h5` | Speed table, 34,272 times × 207 sensors | `64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05` |
| `adj_METR-LA.pkl` | Sensor ids, id-to-index map, 207 × 207 adjacency matrix | `a35687c6e15aa228dc45027b0ed2a0ea0f4ec78f573deb992c595092d12f61b3` |

`load_metr_la()` checks both files against `checksums.json` and stops with an error if one differs.

## Where the files come from
- `METR-LA.h5` is the same file as `METRLA/metr-la.h5` in the MegaCRN authors' repository. Its values equal the CSV at
  https://zenodo.org/records/5146275 (largest difference 7e-15).
- `adj_METR-LA.pkl` is identical to `adj_mx.pkl` in https://github.com/liyaguang/DCRNN.
- The DCRNN repository links to a Google Drive folder with the original files. We did not download that copy.

## Licence and attribution
- The Zenodo copy of the data is published under CC-BY-4.0. The DCRNN code repository is under the MIT licence.
- We found no separate licence statement for the HDF5 file itself.
- If you use the data, cite Li et al., "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic
  Forecasting", ICLR 2018, and the Zenodo record.

## Content
| Item | Value |
|---|---|
| Period | 1 March 2012 00:00 to **27 June 2012 23:55**, no missing timestamps |
| Speed | 0 to 70 mph |
| Zeros (missing readings) | 8.11% of all values |
| Zeros per sensor | 6.3% to 20.1%, median 7.0% |
| Adjacency | Directed, values 0 to 1, ones on the diagonal, 1,722 non-zero entries (1,515 off the diagonal) |

Split by window, in time order (70/10/20, as in DCRNN):

| Split | Windows | First input | First target | Last target |
|---|---|---|---|---|
| Train | 23,974 | 1 March 00:00 | 1 March 01:00 | 23 May 07:40 |
| Validation | 3,425 | 23 May 05:50 | 23 May 06:50 | 4 June 05:05 |
| Test | 6,850 | 4 June 03:15 | 4 June 04:15 | 27 June 23:55 |

## Known quirks
- **End date.** Papers say the data runs to 30 June 2012. The file ends on 27 June.
- **Zero means missing.** Zeros are ignored in the loss and in the metrics. The reference models still receive them as
  input values.
- **Full outages.** In 2,148 rows (6.3%) every sensor is zero. The longest run lasts 381 steps (almost 32 hours), from
  26 March 08:25 to 27 March 16:05.
- **The test period is worse.** About 12.1% of its values are zero, against 7.1% in the training period.
- **Clock change.** All sensors are zero from 02:00 to 02:55 on 11 March 2012, the hour skipped when US daylight saving
  time starts. This suggests that the timestamps are local clock time.
- **Neighbouring splits overlap.** Splitting is done after the windows are built, so the last windows of one split and the
  first windows of the next share rows, including 11 target steps. We keep this to stay comparable with published work.
  `purged_anchors(d.t_test, d.t_val)` returns the 6,827 test windows that share no row with validation.
- **Old file format.** The HDF5 file stores a Python 2 `freq` attribute that current pandas cannot use, so the loader
  rebuilds the time index from the timestamps. The pickle needs `encoding="latin1"`.
- **Binary files.** `.gitattributes` marks both files as binary. Without this, line-ending conversion on Windows can
  damage the pickle.
