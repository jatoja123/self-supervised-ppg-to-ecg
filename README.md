# self-supervised-ppg-to-ecg
This repo contains the implementation of End-to-end non-invasive ECG signal generation from PPG signal: a self-supervised learning approach


### End-to-end non-invasive ECG signal generation from PPG signal: a self-supervised learning approach

## [Paper](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2026.1694995/full) - [Repository](https://github.com/m1237/self-supervised-ppg-to-ecg)

<hr style="height:1px" />

<img src="./images/game-scenes.jpg"/>

### Abstract

Electrocardiogram (ECG) signals are frequently utilized for detecting important cardiac events, such as variations in ECG intervals, as well as for monitoring essential physiological metrics, including heart rate (HR) and heart rate variability (HRV). However, the accurate measurement of ECG traditionally requires a clinical environment, thereby limiting its feasibility for continuous, everyday monitoring. In contrast, Photoplethysmography (PPG) offers a non-invasive, cost-effective optical method for capturing cardiac data in daily settings and is increasingly utilized in various clinical and commercial wearable devices. However, PPG measurements are significantly less detailed than those of ECG. In this study, we propose a novel approach to synthesize ECG signals from PPG signals, facilitating the generation of robust ECG waveforms using a simple, unobtrusive wearable setup. Our approach utilizes a Transformer-based Generative Adversarial Network model, designed to accurately capture ECG signal patterns and enhance generalization capabilities. Additionally, we incorporate self-supervised learning techniques to enable the model to learn diverse ECG patterns through specific tasks. Model performance is evaluated using various metrics, including heart rate calculation and root mean squared error (RMSE) on two different datasets. The comprehensive performance analysis demonstrates that our model exhibits superior efficacy in generating accurate ECG signals (with reducing 83.9% and 72.4% of the heart rate calculation error on MIMIC III and Who is Alyx? datasets, respectively), suggesting its potential application in the healthcare domain to enhance heart rate prediction and overall cardiac monitoring. As an empirical proof of concept, we also present an Atrial Fibrillation (AF) detection task, showcasing the practical utility of the generated ECG signals for cardiac diagnostic applications. To encourage replicability and reuse in future ECG generation studies, we have made both the dataset and the code publicly available.

### Prerequisites
- Pytorch
- Numpy
- Scikit-learn
- Scipy
- Pandas
- h5py
- Matplotlib

## Data-Processing

Dataset files must be downloaded separately. Who is Alyx? is read from
`data/who-is-alyx` or `data/who-is-alyx-2.1`. A DVC checkout must contain the
actual physiological JSON files, not just their `.dvc` pointers.

The pipeline lives in `code/data/`:

```
raw files --[adapter: code/data/sources/<name>.py]--> synchronized chunks
          --[code/data/preprocess.py]--> filtered, normalized windows
          --[code/data/windows.py]--> cache/windows/<name>_<hash>.npz
          --[code/data/roles.py + splits.py]--> data of every stage (SSL, train, val, test)
          --[code/data/datasets.py]--> torch Dataset
```

* **Adapter** (one per dataset) reads the raw format and synchronizes ECG and
  PPG. It yields `Chunk`s: continuous, gap-free fragments of both signals on
  one uniform clock.
* **Shared preprocessing** (identical for all datasets): resample to
  `sampling_rate`, band-pass (ECG FIR 0.5–45 Hz, PPG Butterworth 0.5–8 Hz),
  windows with `overlap`, removal of flat windows, min-max to `[-1, 1]` per
  window.
* **Cache**: the first run with given settings preprocesses everything and
  saves one `.npz` per dataset; later runs load it in seconds. The cache is
  rebuilt when the list of recordings changes or with
  `--set rebuild_data_cache=true`. Delete `cache/windows/` after changing
  preprocessing code (or bump `CACHE_VERSION` in `code/data/windows.py`).

The Alyx adapter supports JSON entries of the form
`"sample_index": [value, "receipt timestamp"]`, as well as timestamp-keyed
signals. For indexed recordings it reconstructs the sample clock at 130 Hz
(ECG) or 64 Hz (PPG), anchored at the first receipt timestamp. Bluetooth
receipt timestamps occur in batches and are not individual sample times.
Missing indices are treated as gaps. Unmarked sample loss and differences
in device delivery latency cannot be corrected from these files alone.
For each paired recording, it matches PPG systolic peaks to ECG R peaks,
shifts the PPG time axis so matched beats coincide, interpolates both signals
onto the `sampling_rate` grid with cubic splines and cuts it at gaps.

## Train 

Run `train.py` for the training. For evaluation run `eval.py`. Cross-validation should be done within train set.
Run `self_supervised_transformation.py` to make self-supervised ECG transformations.

Check the default dataset without starting training:

```powershell
.\.venv\Scripts\python.exe code/train.py --set check_data=true
```

### Backfill test metrics on existing W&B runs

Install the declared dependencies with `uv sync`, then run from the project root:

```powershell
.\.venv\Scripts\python.exe code/backfill_test_metrics.py --entity YOUR_WANDB_ENTITY --dry-run
.\.venv\Scripts\python.exe code/backfill_test_metrics.py --entity YOUR_WANDB_ENTITY
```

The script scans W&B run summaries for missing `test/eval/*` fields, matches each
run to `results/<run>/best_model.pt` by W&B run ID (or by run name when the local
W&B ID is unavailable), and updates that same run's summary. It never replaces
existing metric values. Use `--metrics FD_mean rho_mean` to select specific
metrics or `--results-dir PATH` for another checkpoint directory.

For each checkpoint, its saved configuration supplies the datasets, sampling rate,
window size, overlap, subject fraction, seed and held-out subject. The script
calls the same loading and splitting functions as `train.py`; `data_fraction`
selects subjects, while the held-out test subject is preserved. It checks the
saved configuration against W&B before evaluation and skips runs without a
matching local checkpoint. `RMSE_*_normalized` is measured on the pipeline's
normalized `[-1, 1]` signals, not in millivolts. These metrics come from
`code/eval.py`; the original `test/l1`, `test/rmse_normalized` and
`test/pearson` values are left intact.

### Other datasets

The models and training loop are independent of the file format. Add an
adapter `code/data/sources/my_data.py`:

```python
from data.sources.base import Chunk, Source

def sessions(root):            # cheap listing; a change invalidates the cache
    return sorted(p.name for p in root.iterdir())

def iter_chunks(root, fs):     # fs = target rate (optional hint)
    for name in sessions(root):
        ecg, ppg, native_fs = ...   # read, synchronize, drop gaps / NaNs
        yield Chunk(subject=..., session=name, ecg=ecg, ppg=ppg, fs=native_fs)

SOURCE = Source(default_root=lambda: Path("data/my-dataset"),
                sessions=sessions, iter_chunks=iter_chunks)
```

register it in `code/data/sources/__init__.py` (`SOURCES["my_data"] = my_data.SOURCE`)
and select it in the YAML config with its roles:

```yaml
datasets:
  alyx:    {use: [split]}
  my_data: {use: [ssl, train], dir: D:/my-dataset}   # dir is optional
```

| Role | Meaning |
| --- | --- |
| `split` | Evaluation dataset: its subjects are divided into train / validation / test (`num_*_subjects`, `data_fraction`, `held_out_subject` apply only here). |
| `train` | The whole dataset is added to GAN training; never used for validation or test. |
| `ssl` | The whole dataset is used for SSL pretraining; for a `split` dataset only its training subjects. |

SSL validation uses the validation subjects of the `split` dataset. The default
is `alyx: {use: [split, ssl]}`. The setup of the paper is
`alyx: [split]` plus `[ssl, train]` for BIDMC, CAPNO and WESAD.
BIDMC is available as `bidmc` (read from `data/BIDMC`); its characteristics,
including the ~0.66 s PPG delay the adapter removes, are in `zbiory_danych.md`.
WESAD is available as `wesad` (reads `data/WESAD/SX/SX.pkl` with an unpickler that
admits only numpy arrays); its PPG delay drifts, so the adapter tracks it locally.
CapnoBase is available as `capnobase` (reads the `*_signal.csv` files). WESAD and CapnoBase
share the beat-level alignment in `code/data/sources/beat_alignment.py`.
With one `split` dataset its subject IDs stay unchanged (`held_out_subject: 44`);
other datasets, or several `split` datasets, use `<dataset>/<id>`.
On the command line: `--set "datasets={alyx: {use: [split]}, my_data: {use: [ssl, train]}}"`.



### Citation
Please cite our paper below when using or referring to our work.
```
@article{yalcin_end_to_end_2026,
	author = {Yalcin, Murat and Latoschik, Marc Erich},
	year = {2026},
	month = {02},
	title = {End-to-end non-invasive ECG signal generation from PPG signal: a self-supervised learning approach},
	volume = {17},
	journal = {Frontiers in Physiology},
	url   = {https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2026.1694995},
	issn	= {1664-042X},
	doi = {10.3389/fphys.2026.1694995}
}
```

