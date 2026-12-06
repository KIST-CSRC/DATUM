# DATUM: Domain Alignment Through Unified Multimodal representation

Gold nanorod (AuNR) synthesis protocols that report identical numerical conditions often report different
longitudinal plasmon resonance peaks (λmax). DATUM is a laboratory-aware framework that jointly represents numerical
synthesis conditions and procedural text to translate the λmax reported in the literature into the λmax measured on
our autonomous synthesis hardware. The model takes three inputs: (i) the paper text, the synthesis procedure from the
Methods section of the paper; (ii) the laboratory text, the description of the protocol executed on the laboratory
hardware; and (iii) the numerical synthesis conditions of the seed and growth stages. It predicts a single output,
the longitudinal plasmon resonance peak λmax measured on the hardware.

DATUM has a three-layer architecture:

1. **Paper–laboratory co-attention.** Bidirectional co-attention between the paper text and the laboratory text
   (token embeddings from the frozen MatSciBERT encoder) produces the fused text memory.
2. **Text–condition cross-attention.** The query is the element-wise sum of the embeddings of the numerical
   conditions, the current flow state y<sub>t</sub> and the flow time t; the keys and values come from the fused text
   memory.
3. **Conditional flow matching (CFM).** The model learns the velocity that transports the reported value
   (y<sub>0</sub>) to the measured value (y<sub>1</sub>) with target velocity v\* = y<sub>1</sub> − y<sub>0</sub>.
   At inference the velocity field is integrated from y<sub>0</sub> with a fourth-order Runge–Kutta solver.

<p align="center"><img src="assets/structure_DATUM.png" width="900" alt="DATUM architecture"></p>
<p align="center"><sub><b>a</b> Bidirectional co-attention between laboratory text and paper text produces a fused text
memory. <b>b</b> Cross-attention interprets the fused text memory in the context of the numerical synthesis
conditions. <b>c</b> Conditional flow matching transports the reported value toward the measured value.</sub></p>

The experiments use two hardware platforms, Hardware 1 (`lab1`) and Hardware 2 (`lab2`). The two platforms are
identical except for the hotplate. The same set of syntheses was executed on both, and DATUM is trained and evaluated
separately for each hardware; the two datasets are never pooled.

## Contents

| Path | What it is |
|---|---|
| `configs/lab1.yaml`, `configs/lab2.yaml` | One configuration file per hardware: data paths, data split (split file, random seed, hold-out fraction), text encoder, model architecture, loss, learning rate, weight decay, number of training epochs, batch size and ensemble seeds |
| `data/` | `lab1/`, `lab2/` (one folder per hardware: `index.csv` and one file per experiment, `experiments/exp_<idx>.csv`), `full_table.csv` |
| `splits/` | DOIs of the training set and of the hold-out test set |
| `cache/` | Precomputed MatSciBERT token embeddings of the paper texts and of the laboratory text. Archived on Zenodo, see *Installation* |
| `checkpoints/` | Trained checkpoints, archived on Zenodo, see *Installation*. Per hardware and ensemble member: 12 final models (`final_s00_1.pt`, ...). The suffix `_1` / `_2` is the member, in the order of `members` in the config |
| `results/` | Tables written by `evaluate.py` from the released checkpoints |
| `lspr_cfm/` | `model.py` (networks, loss, ODE solver), `data.py` (`ExperimentFolder`, `LabData`: experiment files, text, split, inputs), `engine.py` (`Experiment`, `CheckpointStore`, `Trainer`, `Predictor`), `protocol.py` (reads the laboratory text, which is not redistributed) |
| `train.py`, `evaluate.py`, `predict.py` | Entry points |
| `scripts/make_splits.py` | Rebuilds the per-hardware experiment folders and the split files from `full_table.csv` and the split seed |
| `examples/new_recipes.csv` | Example input for `predict.py` |
| `assets/structure_DATUM.png` | Architecture figure of DATUM |

## Installation

Python 3.10.

```bash
python -m pip install -r requirements.txt
```

The models of the paper were trained and evaluated on an NVIDIA RTX A4000 GPU. Set `DEVICE = "cuda"` to run on a
GPU and `DEVICE = "cpu"` to run on the CPU. Every script also runs without a GPU; a GPU makes the computation faster.

### Checkpoints and text embeddings

`checkpoints/` (trained models, 702 MB) and `cache/` (text embeddings, 280 MB) are too large for the git
repository and are archived on Zenodo. Download `checkpoints.zip` from https://doi.org/10.5281/zenodo.24889618 and
`cache.zip` from https://doi.org/10.5281/zenodo.24889857, and unpack both in the repository root. The embeddings are
under restricted access because the source texts are under the copyright of their publishers; access can be requested
on the record page.

```bash
unzip checkpoints.zip    # creates checkpoints/lab1 and checkpoints/lab2
unzip cache.zip          # creates cache/text_emb_lab1.pt and cache/text_emb_lab2.pt
```

`train.py`, `evaluate.py` and `predict.py` need `cache/`; `evaluate.py` and `predict.py` also need `checkpoints/`.

## Quick start

All scripts are run from the repository root. There are no command-line options: each script ends with an
`if __name__ == "__main__":` block that sets its inputs as variables (`CONFIG`, `CHECKPOINTS`, ...). Edit them there
and run the script.

### 1. Reproduce the reported results from the released checkpoints

```python
# evaluate.py
CONFIG = "configs/lab1.yaml"     # then "configs/lab2.yaml"
CHECKPOINTS = None               # the released checkpoints (output.checkpoints of the config)
DEVICE = "cuda"
```

```bash
python evaluate.py
```

This prints the tables below and writes them, with the per-recipe predictions, to `results/lab1` and `results/lab2`.

The models predict λmax in nm. The reported, measured and predicted peak wavelengths are converted to photon energy,
E = hc/λmax (E in eV = 1239.84 / λmax in nm), and R², RMSE and MAE are computed on the photon energy. The printed
tables and the CSV files also list the same metrics on the wavelength (nm).

Held-out test set (not used for training or for model selection):

| Hardware | Split seed | R² | RMSE (eV) | MAE (eV) |
|---|---|---|---|---|
| Hardware 1 (`lab1`) | 649 | 0.950 | 0.057 | 0.042 |
| Hardware 2 (`lab2`) | 147 | 0.943 | 0.053 | 0.036 |

### 2. Predict new recipes

```python
# predict.py
CONFIG = "configs/lab1.yaml"
INPUT = "examples/new_recipes.csv"
OUTPUT = "predictions.csv"
DEVICE = "cuda"
```

```bash
python predict.py
```

The input is a CSV with one row per recipe: `recipe_id`, `paper_lambda_nm` and the condition columns listed in the
config. The output has the DATUM prediction, the prediction of each ensemble member and the standard deviation over
the individual models. The text encoder (`m3rg-iitd/matscibert`) is downloaded from the Hugging Face hub the first
time a new text is embedded.

The three example rows use the conditions of three held-out recipes of Hardware 1 together with a generic methods
description written for this example; their predictions are 663.8, 614.0 and 778.6 nm.

### 3. Retrain from scratch

```python
# train.py
CONFIG = "configs/lab1.yaml"
CHECKPOINTS = "runs/lab1"
WORKERS = 6
DEVICE = "cuda"

# evaluate.py
CONFIG = "configs/lab1.yaml"
CHECKPOINTS = "runs/lab1"
RESULTS = "runs/lab1/results"
DEVICE = "cuda"
```

```bash
python train.py
python evaluate.py
```

`train.py` trains every model of the experiment (12 models per ensemble member). Finished models are skipped when the
script is run again.

## Data

The literature dataset comprises 226 peer-reviewed publications reporting CTAB-based seed-mediated synthesis of
AuNRs. Each publication contributes one record identified by its DOI, consisting of the numerical synthesis
conditions of the seed and growth stages, the reported longitudinal λmax and the procedure text from the Methods
section of the paper. Every protocol was re-executed on Hardware 1 and Hardware 2.

`data/full_table.csv` holds all 226 records with the λmax measured on both hardwares. `data/lab1/` and `data/lab2/`
each hold the 212 recipes whose synthesis conditions are complete, one CSV file per experiment, with the λmax
measured on that hardware written as it is (0 when no longitudinal plasmon peak was observed):

```
data/
  full_table.csv
  lab1/
    index.csv                # paper_id, file: the experiments of Hardware 1, in training row order
    experiments/
      exp_001.csv            # one experiment = one recipe = one row (columns below)
      ...
  lab2/
    index.csv
    experiments/
      ...
```

A file is named after the recipe number `idx` of `full_table.csv`, so the same recipe has the same file name in
`lab1/` and `lab2/` (a DOI cannot be used as a file name). The loader reads the files in the order of `index.csv`;
this order fixes the mini-batch order of training and is needed to reproduce the released checkpoints.

The code leaves out an experiment when it loads the data: when its measured λmax is 0 or below
`min_lab_lambda_nm` of the config (200 nm for Hardware 1, 535 nm for Hardware 2). This keeps 211 experiments for
Hardware 1 and 188 for Hardware 2; they are listed first in `index.csv`, and the experiments left out follow.
The 14 records of `full_table.csv` with a missing condition are not in the folders.

| Column | Meaning |
|---|---|
| `paper_id` | DOI of the paper |
| `paper_lambda_nm` | Longitudinal λmax reported in the paper (y<sub>0</sub>) |
| `lab_lambda_nm` | Longitudinal λmax measured on the hardware when the recipe was re-executed (y<sub>1</sub>, the target) |
| condition columns | 19 synthesis conditions, corrected values (see below). Volumes (mL) and concentrations (M) of HAuCl4, AgNO3, CTAB, ascorbic acid and HCl in the growth solution, seed volume (mL), volumes and concentrations of HAuCl4, CTAB and NaBH4 in the seed solution, growth and seed temperature (°C) (Supplementary Table S4) |
| `reported_values` | Cells whose value in the paper table differs from the corrected value, as `column=value;column=value` (empty for most recipes) |

**Paper texts.** The Methods section of each paper was not extracted automatically with NLP: the authors downloaded
the PDF of every paper and collected the text by hand. The copyright of these texts is held by the publishers of the
papers, so they cannot be released. Instead, the package contains the precomputed token embeddings generated by the
frozen MatSciBERT encoder (`cache/text_emb_lab1.pt`, `cache/text_emb_lab2.pt`); each text is cut to its first 256
tokens. These embeddings are the text inputs used by the model, so training and evaluation can be rerun without the
original text. To regenerate the embeddings, place the texts in `data/methods_text.jsonl` (one JSON object per line:
`{"paper_id": "<DOI>", "text": "..."}`) and delete the cache.

**Laboratory text.** The second text input of the co-attention block describes the protocol executed on the
hardware: preparation of the seed solution, seed-mediated growth, UV-Vis characterisation and the hotplate of the
hardware (the only part that differs between Hardware 1 and Hardware 2). It follows the Experimental Section of the
article that describes the platform (J. Am. Chem. Soc. 2026, 148, 19170) and, like the paper texts, is not
redistributed. It is 466–482 tokens long, is not truncated (`protocol_max_tokens: 512`) and is the same for every
recipe of a hardware. Its token embeddings are stored in the same cache files and are also used for the new recipes
of `predict.py`. To regenerate the embeddings, place this text in `data/procedure_text.json`
(`{"lab1": "...", "lab2": "..."}`).

**Corrected conditions.** In 6 papers, 12 cells of the collected table were off by a factor of 1000 against the
Methods text (mL entered as µL, or the reverse). The condition columns of the experiment files and of
`full_table.csv` hold the corrected values, and `reported_values` keeps the value as first collected. Members with
`condition_corrections: true` use the corrected values; Hardware 1 member 2 (`condition_corrections: false`)
was trained on the values as first collected and reads them from `reported_values`.

## Evaluation protocol

- **Split.** The recipes of each hardware are split at the publication level into a training set (80%) and a
  held-out test set (20%), stratified by the reported λmax, with `random_state` = split seed (649 for Hardware 1,
  147 for Hardware 2). `python scripts/make_splits.py` (`WRITE = False`) rebuilds the split from
  `data/full_table.csv` and checks it against the released files.
- **Held-out test.** The final models are trained on the entire training set and predict the held-out test set once.
  No model selection is performed on the held-out test set.
- **Fixed training length.** Every model is trained for the fixed number of epochs given in the config. There is no
  early stopping and no checkpoint selection. Normalisation statistics, the kernel start point and the memory of
  training recipes are computed from the training rows of each model only.
- **Metrics.** R², RMSE and MAE on the photon energy (eV); the same metrics on the wavelength (nm) are written to
  the tables as well.
- **Prediction.** For each hardware, the final ensemble consists of two members, each comprising 12 models trained
  with different random seeds. The DATUM prediction is the equal-weight average of the two members; each member is the
  average of its 12 models.

## Model and training configuration

The YAML files hold the settings of every experiment. In summary:

| | Hardware 1, member 1 | Hardware 1, member 2 | Hardware 2, member 1 | Hardware 2, member 2 |
|---|---|---|---|---|
| Width (`d_model` / `d_hidden`) | 256 / 512 | 256 / 512 | 96 / 192 | 96 / 192 |
| Learning rate / weight decay | 3e-4 / 1e-4 | 3e-4 / 1e-4 | 1e-3 / 1e-3 | 1e-3 / 1e-3 |
| Epochs | 80 | 25 | 50 | 2 |

Common to all: AdamW, batch size 16, gradient-norm clipping at 5, constant learning rate, 4 attention heads,
dropout 0.1 (0.2 in the attention blocks), weighted smooth-L1 loss on the velocity, straight-line probability path,
fourth-order Runge–Kutta integration with 50 steps at inference.

## Reproducibility

- A model is identified by its torch seed, `seed_base + 1000 × index`. The released checkpoints were trained on an NVIDIA RTX A4000 GPU. On the same GPU, with the package versions of
  `requirements.txt` and `DEVICE = "cuda"`, `train.py` retrains models that match the released checkpoints, and
  `evaluate.py` reproduces the tables above. On another GPU or on the CPU, a different order of floating-point
  operations can change the results slightly.
- The released embeddings were computed in the same environment. Regenerating them from the paper texts (see
  *Data*) reproduces them to about 1e-5, which changes predictions by far less than 0.01 nm.
