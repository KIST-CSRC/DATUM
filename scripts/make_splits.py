"""Rebuild the per-lab experiment folders and the split files from the full table, so that the split is defined by its
seed alone.

  python scripts/make_splits.py

  WRITE = False   rebuild in memory and check against the shipped files
  WRITE = True    overwrite data/lab*/ (index.csv, experiments/exp_<idx>.csv) and splits/*.json

Experiments of a lab: every recipe whose paper wavelength is at least 200 nm and whose conditions are complete (212).
The measured value is written as it is; 0 means that no longitudinal peak was observed. The conditions are the
corrected values of the full table; reported_values keeps the cells whose value in the paper table was off by a unit error.
Rows a model learns from: the measured value is not 0 and is at least min_lab_lambda_nm of the config (200 nm for
lab 1, 535 nm for lab 2). They come first in index.csv, in training row order; the other experiments follow.
Hold-out: 20 % of the rows, stratified by deciles of the paper wavelength, random_state = seed.
Folds: 5 folds of the remaining rows, stratified by (wavelength decile, sign of lab - paper), random_state = seed.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore", message="The least populated class")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lspr_cfm.data import REPORTED_COLUMN, ExperimentFolder, load_config, usable_rows

LABS = ("lab1", "lab2")
FULL_TABLE = ROOT / "data" / "full_table.csv"


def stratify_bins(vals, n_bins=10):
    """Quantile bins of `vals`; the number of bins is reduced until every bin has at least two members."""
    vals = np.asarray(vals, dtype=float)

    def build(k):
        edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, k + 1)))
        if edges.size <= 2:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-6, k + 1)
        return np.digitize(vals, edges[1:-1], right=False)

    k = n_bins
    bins = build(k)
    while k > 1 and np.unique(bins, return_counts=True)[1].min() < 2:
        k -= 1
        bins = build(k)
    return bins if k > 1 else np.zeros(len(vals), dtype=int)


class LabSplitBuilder:
    """Experiment folder and split file of one lab, rebuilt from the full table."""

    LAB_COLUMN = {"lab1": "lab1_lambda_nm", "lab2": "lab2_lambda_nm"}
    ROW_SHUFFLE_SEED = {"lab1": None, "lab2": 31}
    MIN_PAPER_LAMBDA = 200.0

    def __init__(self, lab, raw):
        self.lab = lab
        self.cfg = load_config(ROOT / "configs" / f"{lab}.yaml")
        self.data_cfg, self.split_cfg = self.cfg["data"], self.cfg["split"]
        self.cols = list(self.data_cfg["condition_columns"])
        self.folder = ExperimentFolder(self.data_cfg["experiments"])
        self.experiments, self.numbers, self.n_usable, self.measured = self._build(raw)

    @property
    def numeric_columns(self):
        return ["paper_lambda_nm", "lab_lambda_nm"] + self.cols

    @property
    def columns(self):
        return ["paper_id"] + self.numeric_columns + [REPORTED_COLUMN]

    def _complete(self, t):
        t = t.dropna(subset=["paper_lambda_nm"] + self.cols)
        return t[t["paper_lambda_nm"] >= self.MIN_PAPER_LAMBDA]

    def _build(self, raw):
        """(all experiments in folder order, their recipe numbers, number of usable rows at the top,
        ids of the usable measurements before the condition filter, sorted by idx; None for lab 1)."""
        t = raw.copy()
        t["lab_lambda_nm"] = pd.to_numeric(t[self.LAB_COLUMN[self.lab]], errors="coerce")
        usable = t[usable_rows(t, self.data_cfg)]
        measured, seed = None, self.ROW_SHUFFLE_SEED[self.lab]
        if seed is not None:
            usable = usable.sort_values("idx")
            measured = usable["paper_id"].to_numpy()
            usable = usable.sample(frac=1, random_state=seed)
        usable = self._complete(usable)
        complete = self._complete(t)
        rest = complete[~complete["paper_id"].isin(usable["paper_id"])]
        table = pd.concat([usable, rest], ignore_index=True)
        table[self.numeric_columns] = table[self.numeric_columns].astype(float)
        table[REPORTED_COLUMN] = table[REPORTED_COLUMN].fillna("")
        return table[self.columns], table["idx"].to_numpy(), len(usable), measured

    def training_table(self):
        return self.experiments.iloc[: self.n_usable].reset_index(drop=True)

    def split(self):
        table = self.training_table()
        seed, test_size, n_folds = int(self.split_cfg["seed"]), float(self.split_cfg["test_size"]), int(self.split_cfg["n_folds"])
        n = len(table)
        order = np.arange(n)
        if self.measured is not None:
            perm = pd.DataFrame({"i": np.arange(len(self.measured))}).sample(frac=1, random_state=seed)["i"].to_numpy()
            pos = {p: i for i, p in enumerate(table["paper_id"])}
            order = np.array([pos[self.measured[i]] for i in perm if self.measured[i] in pos])
        lam = table["paper_lambda_nm"].to_numpy()[order]
        lab = table["lab_lambda_nm"].to_numpy()[order]
        dev, test = train_test_split(np.arange(n), test_size=test_size, random_state=seed, stratify=stratify_bins(lam))
        dev, test = np.sort(dev), np.sort(test)
        labels = stratify_bins(lam[dev])
        with_sign = labels * 2 + ((lab - lam)[dev] >= 0).astype(int)
        if np.unique(with_sign, return_counts=True)[1].min() >= 2:
            labels = with_sign
        if np.unique(labels, return_counts=True)[1].min() >= 2:
            it = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(dev, labels)
        else:
            it = KFold(n_folds, shuffle=True, random_state=seed).split(dev)
        ids = table["paper_id"].to_numpy()
        rows = lambda a: [str(x) for x in ids[np.sort(order[a])]]
        return {"lab": self.lab, "seed": seed, "test_size": test_size, "n_folds": n_folds,
                "dev": rows(dev), "test": rows(test), "folds": [rows(dev[va]) for _, va in it]}

    @property
    def split_file(self):
        return ROOT / self.split_cfg["file"]

    def write(self):
        self.folder.write(self.experiments, self.numbers)
        self.split_file.write_text(json.dumps(self.split(), indent=1), newline="\n")
        return (f"{self.lab}: wrote {self.data_cfg['experiments']}/ ({len(self.experiments)} experiment files, "
                f"{self.n_usable} usable) and {self.split_cfg['file']}")

    def check(self):
        shipped = self.folder.read()
        same_table = list(shipped["paper_id"]) == list(self.experiments["paper_id"]) and np.allclose(
            shipped[self.numeric_columns].to_numpy(float), self.experiments[self.numeric_columns].to_numpy(float))             and list(shipped[REPORTED_COLUMN].fillna("")) == list(self.experiments[REPORTED_COLUMN])
        same_usable = usable_rows(shipped, self.data_cfg).sum() == self.n_usable
        split, old = self.split(), json.loads(self.split_file.read_text())
        same_split = all(old[k] == split[k] for k in ("dev", "test", "folds"))
        return (f"{self.lab}: {len(self.experiments)} experiments, {self.n_usable} usable, {len(split['dev'])} development / "
                f"{len(split['test'])} hold-out (seed {split['seed']}) | folder identical to shipped files: {same_table and same_usable} | "
                f"split identical to shipped file: {same_split}")


if __name__ == "__main__":
    WRITE = False

    raw = pd.read_csv(FULL_TABLE)
    for lab in LABS:
        builder = LabSplitBuilder(lab, raw)
        print(builder.write() if WRITE else builder.check())
