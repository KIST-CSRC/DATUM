"""Configuration, data table, text embeddings, split and feature construction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent

NO_PEAK = 0.0
REPORTED_COLUMN = "reported_values"


def parse_reported(text):
    """{condition column: value as written in the paper table} from 'column=value;column=value' (empty: {})."""
    if not isinstance(text, str) or not text.strip():
        return {}
    pairs = (item.split("=", 1) for item in text.split(";"))
    return {col.strip(): float(value) for col, value in pairs}


class ExperimentFolder:
    """The experiments of one hardware: index.csv (paper_id, file) and experiments/exp_<idx>.csv, one file per
    recipe. The order of index.csv is the row order of the table; it fixes the mini-batch order of a training run."""

    INDEX = "index.csv"
    FILES = "experiments"

    def __init__(self, folder):
        self.path = ROOT / folder

    @property
    def index_file(self):
        return self.path / self.INDEX

    @property
    def files_dir(self):
        return self.path / self.FILES

    @staticmethod
    def file_name(number):
        return f"exp_{int(number):03d}.csv"

    def read(self):
        """Every experiment of the folder as one table, in the order of index.csv."""
        index = pd.read_csv(self.index_file)
        table = pd.concat([pd.read_csv(self.files_dir / f) for f in index["file"]], ignore_index=True)
        assert list(table["paper_id"]) == list(index["paper_id"]), f"{self.index_file} does not match the experiment files"
        return table

    def write(self, table, numbers):
        """Write `table` as one file per row and index.csv with the row order. `numbers` is the recipe number (idx of
        data/full_table.csv) of each row. Files of experiments no longer in the table are removed."""
        files = [self.file_name(n) for n in numbers]
        assert len(set(files)) == len(files), "recipe numbers must be unique"
        self.files_dir.mkdir(parents=True, exist_ok=True)
        for old in self.files_dir.glob("exp_*.csv"):
            if old.name not in files:
                old.unlink()
        for i, f in enumerate(files):
            table.iloc[[i]].to_csv(self.files_dir / f, index=False, lineterminator="\n")
        pd.DataFrame({"paper_id": table["paper_id"].to_numpy(), "file": files}).to_csv(self.index_file, index=False, lineterminator="\n")


def usable_rows(table, data_cfg):
    """Mask of the experiments a model can learn from: a peak was measured (the value is not 0, which marks a spectrum
    without a longitudinal peak) and it is at least `min_lab_lambda_nm` of the config."""
    y = pd.to_numeric(table[data_cfg["target_column"]], errors="coerce")
    return (y.notna() & (y != NO_PEAK) & (y >= float(data_cfg["min_lab_lambda_nm"]))).to_numpy()


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = [m["name"] for m in cfg["members"]]
    assert len(set(names)) == len(names), "member names must be unique"
    return cfg


HC_EV_NM = 1239.841984


def metrics(y_true, y_pred):
    """RMSE, MAE and R2 of wavelengths in nm, and the same after converting both to photon energy in eV."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    out = {}
    for tag, a, b in (("", y_true, y_pred), ("_eV", HC_EV_NM / y_true, HC_EV_NM / y_pred)):
        err = b - a
        out.update({"RMSE" + tag: float(np.sqrt(np.mean(err ** 2))), "MAE" + tag: float(np.mean(np.abs(err))),
                    "R2" + tag: float(1.0 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2))})
    return out


METRIC_KEYS = ("RMSE", "MAE", "R2", "RMSE_eV", "MAE_eV", "R2_eV")


def encode_texts(texts, cfg, max_tokens):
    """Token embeddings (last hidden state) of the frozen text encoder, one tensor [n_tokens, hidden] per text.
    A text longer than `max_tokens` is cut to its first tokens. Identical texts share one tensor."""
    from transformers import AutoModel, AutoTokenizer
    te = cfg["text_encoder"]
    tok = AutoTokenizer.from_pretrained(te["name"])
    enc = AutoModel.from_pretrained(te["name"]).eval()
    done = {}
    with torch.no_grad():
        for t in texts:
            if t not in done:
                x = tok([t], truncation=True, max_length=int(max_tokens), return_tensors="pt")
                done[t] = enc(**x).last_hidden_state[0].clone()
    return [done[t] for t in texts]


class LabData:
    """One hardware's table (rows = recipes) with text embeddings. Optional `extra` rows (new recipes without a
    measured value) are appended after the table rows; they can be predicted but never used for training."""

    def __init__(self, cfg, extra=None, extra_texts=None):
        d = cfg["data"]
        table = ExperimentFolder(d["experiments"]).read()
        table = table[usable_rows(table, d)].reset_index(drop=True)
        self.cfg, self.cols, self.n_table = cfg, list(d["condition_columns"]), len(table)
        texts, text_file = {}, ROOT / d["methods_text"]
        self.has_texts = text_file.exists()
        if self.has_texts:
            with open(text_file, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    texts[r["paper_id"]] = r["text"]
        methods = [texts.get(p, "") for p in table[d["id_column"]]]
        if extra is not None:
            table = pd.concat([table, extra], ignore_index=True)
            methods += list(extra_texts)
        self.ids = table[d["id_column"]].astype(str).to_numpy()
        assert len(set(self.ids)) == len(self.ids), "recipe ids must be unique"
        self.paper = table[d["paper_lambda_column"]].to_numpy(dtype=float)
        self.y = table[d["target_column"]].to_numpy(dtype=float) if d["target_column"] in table else np.full(len(table), np.nan)
        self.X_table, self.X_corrected = self._conditions(table)
        assert np.isfinite(self.X_corrected).all() and np.isfinite(self.paper).all(), "missing condition or paper wavelength"
        self.methods_emb, self.protocol_emb = self._embeddings(methods, self._protocol_texts())

    def _conditions(self, table):
        """(conditions as reported in the paper table, corrected conditions), one row per recipe.

        The condition columns of an experiment file hold the corrected values; `reported_values` lists the cells whose
        value in the paper table was off by a unit error. Conditions are held in single precision, as in the original
        training pipeline, except the corrected cells, which keep the value of the file."""
        exact = table[self.cols].to_numpy(dtype=np.float64)
        corrected = table[self.cols].to_numpy(dtype=np.float32).astype(np.float64)
        reported = corrected.copy()
        texts = table[REPORTED_COLUMN] if REPORTED_COLUMN in table else [None] * len(table)
        for i, text in enumerate(texts):
            for col, value in parse_reported(text).items():
                j = self.cols.index(col)
                corrected[i, j] = exact[i, j]
                reported[i, j] = np.float64(np.float32(value))
        return reported, corrected

    def _protocol_texts(self):
        """Laboratory text of every row: the procedure of the hardware, the same for every row. The text is not
        redistributed (see protocol.py); without it this returns None and every row takes the procedure embedding of
        the shipped cache."""
        from .protocol import procedure_text
        d = self.cfg["data"]
        self.procedure_file = d["protocol_text_file"]
        text = procedure_text(ROOT / self.procedure_file, d["protocol_lab"])
        return None if text is None else [text] * len(self.ids)

    def _embeddings(self, methods, protocols):
        """Embeddings of the methods text and of the laboratory text for every row.
        Rows found in the cache use the cached tensors; the rest are encoded with the text encoder."""
        te = self.cfg["text_encoder"]
        f = ROOT / self.cfg["data"]["text_embedding_cache"]
        cache = torch.load(f, map_location="cpu", weights_only=True) if f.exists() else {"paper_ids": [], "methods": [], "protocol": []}
        at = {p: i for i, p in enumerate(cache["paper_ids"])}
        todo = [i for i, p in enumerate(self.ids) if p not in at]
        new = {}
        if todo and not self.has_texts and min(todo) < self.n_table:
            raise FileNotFoundError(f"{f} has no embedding for {sum(i < self.n_table for i in todo)} recipe(s) of the table and the methods texts "
                                    f"({self.cfg['data']['methods_text']}) are not available to compute them. Restore the shipped cache, or supply the texts.")
        if todo and protocols is None and not cache["protocol"]:
            raise FileNotFoundError(f"{f} is missing and the laboratory text ({self.procedure_file}) is not available to compute its "
                                    f"embedding. Restore the shipped cache, or supply the text.")
        if todo:
            print(f"encoding {len(todo)} text(s) with {te['name']} ...", flush=True)
            m_new = encode_texts([methods[i] for i in todo], self.cfg, te["max_tokens"])
            l_new = ([cache["protocol"][0]] * len(todo) if protocols is None
                     else encode_texts([protocols[i] for i in todo], self.cfg, te["protocol_max_tokens"]))
            new = {i: (m_new[j], l_new[j]) for j, i in enumerate(todo)}
            if not f.exists() and len(todo) == self.n_table == len(self.ids):
                f.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"paper_ids": list(self.ids), "methods": m_new, "protocol": l_new, "encoder": te["name"],
                            "max_tokens": int(te["max_tokens"]), "protocol_max_tokens": int(te["protocol_max_tokens"])}, f)
        m = [cache["methods"][at[p]] if p in at else new[i][0] for i, p in enumerate(self.ids)]
        l = [cache["protocol"][at[p]] if p in at else new[i][1] for i, p in enumerate(self.ids)]
        return m, l

    def index_of(self, ids):
        pos = {p: i for i, p in enumerate(self.ids)}
        return np.array(sorted(pos[p] for p in ids), dtype=int)

    def split(self):
        """(dev rows, hold-out rows, [(train rows, validation rows) for each fold]) from the split file."""
        s = json.loads((ROOT / self.cfg["split"]["file"]).read_text())
        dev, test = self.index_of(s["dev"]), self.index_of(s["test"])
        assert len(dev) + len(test) == self.n_table and not np.intersect1d(dev, test).size
        folds = []
        for val_ids in s["folds"]:
            va = self.index_of(val_ids)
            folds.append((np.setdiff1d(dev, va), va))
        assert np.array_equal(np.sort(np.concatenate([va for _, va in folds])), dev)
        return dev, test, folds


def _kernel_fit_predict(F_fit, d_fit, F_query):
    """Laplacian-kernel ridge regression of the shift (lab - paper); alpha and gamma chosen by 5-fold CV inside the fit rows."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    grid = {"kernelridge__alpha": [0.01, 0.03, 0.1, 0.3, 1.0], "kernelridge__gamma": [0.01, 0.03, 0.1, 0.3, 1.0]}
    g = GridSearchCV(make_pipeline(StandardScaler(), KernelRidge(kernel="laplacian")), grid,
                     cv=KFold(5, shuffle=True, random_state=0), scoring="neg_root_mean_squared_error", n_jobs=1)
    return g.fit(F_fit, d_fit).predict(F_query)


_PRIOR_CACHE = {}


def kernel_start(data, X, train):
    """Kernel estimate of the in-house wavelength (nm) for every row, used as the start point y0 of the flow.
    Training rows get out-of-fold estimates (5 folds inside the training rows), so that the estimate never contains
    the row's own measurement. All other rows get the estimate of the model fitted on all training rows."""
    from sklearn.model_selection import KFold
    key = (id(data), X.tobytes(), train.tobytes())
    if key not in _PRIOR_CACHE:
        F, d = np.c_[X, data.paper], data.y - data.paper
        out = np.full(len(data.y), np.nan)
        for a, b in KFold(5, shuffle=True, random_state=0).split(train):
            out[train[b]] = _kernel_fit_predict(F[train[a]], d[train[a]], F[train[b]])
        rest = np.setdiff1d(np.arange(len(out)), train)
        out[rest] = _kernel_fit_predict(F[train], d[train], F[rest])
        _PRIOR_CACHE[key] = out + data.paper
    return _PRIOR_CACHE[key]


def build_inputs(data, member, train, norm=None):
    """Standardised inputs for one ensemble member. Statistics come from the training rows only (or from `norm`,
    the statistics stored in a checkpoint). Returns (inputs, norm)."""
    X = data.X_corrected if member["condition_corrections"] else data.X_table
    if norm is None:
        x_mean, x_std = np.nanmean(X[train], axis=0, keepdims=True), np.nanstd(X[train], axis=0, keepdims=True)
        norm = {"mu": float(np.mean(data.y[train])), "sd": float(np.std(data.y[train])), "x_mean": x_mean, "x_std": np.where(x_std < 1e-8, 1.0, x_std)}
    mu, sd = norm["mu"], norm["sd"]
    Xs = (X - np.asarray(norm["x_mean"])) / np.asarray(norm["x_std"])
    assert member["start"] in ("paper_lambda", "kernel"), member["start"]
    start = data.paper if member["start"] == "paper_lambda" else kernel_start(data, X, train)
    if member["architecture"] == "ensemble":
        Xs = np.c_[Xs, (data.paper - mu) / sd]
    inputs = {"X": Xs.astype(np.float32), "y0": ((start - mu) / sd).astype(np.float32), "y1": ((data.y - mu) / sd).astype(np.float32)}
    return inputs, norm


class RecipeDataset(torch.utils.data.Dataset):
    def __init__(self, data, inputs, rows):
        self.d, self.rows = data, np.asarray(rows)
        self.X = torch.tensor(inputs["X"][self.rows], dtype=torch.float32)
        self.y0 = torch.tensor(inputs["y0"][self.rows], dtype=torch.float32).reshape(-1, 1)
        self.y1 = torch.tensor(inputs["y1"][self.rows], dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        return {"X": self.X[i], "y0": self.y0[i], "y1": self.y1[i], "p_emb": self.d.methods_emb[r], "l_emb": self.d.protocol_emb[r], "row": r}


def _pad(seqs):
    """Pad token sequences to the longest in the batch. Returns (tokens [B, T, H], padding mask [B, T], True = padding)."""
    T = max(s.size(0) for s in seqs)
    out = torch.zeros((len(seqs), T, seqs[0].size(1)), dtype=seqs[0].dtype)
    mask = torch.ones((len(seqs), T), dtype=torch.bool)
    for i, s in enumerate(seqs):
        out[i, : s.size(0)] = s
        mask[i, : s.size(0)] = False
    return out, mask


def make_collate(device):
    def collate(items):
        p_emb, p_msk = _pad([b["p_emb"] for b in items])
        l_emb, l_msk = _pad([b["l_emb"] for b in items])
        batch = {"X": torch.stack([b["X"] for b in items]), "y0": torch.stack([b["y0"] for b in items]), "y1": torch.stack([b["y1"] for b in items]),
                 "p_emb": p_emb, "p_msk": p_msk, "l_emb": l_emb, "l_msk": l_msk}
        batch = {k: v.to(device) for k, v in batch.items()}
        batch["rows"] = [b["row"] for b in items]
        return batch
    return collate
