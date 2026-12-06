"""Experiment, model list, checkpoints, training of one model and prediction from a checkpoint."""
import random
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from .data import ROOT, LabData, RecipeDataset, build_inputs, load_config, make_collate
from .model import EnsembleFlowNet, build_network, cfm_loss, integrate


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class ModelJob:
    """One model of an experiment. stage 'final': trained on all development rows (fold = 0).
    stage 'cv': trained on four of the five folds, `fold` (1-5) being the one it predicts."""

    member: str
    stage: str
    fold: int
    index: int

    def seed(self, cfg):
        return int(cfg["ensemble"]["seed_base"]) + self.fold + 1000 * self.index

    def describe(self):
        where = "final" if self.stage == "final" else f"cv fold {self.fold}"
        return f"{self.member} / {where} / model {self.index}"


class CheckpointStore:
    """All checkpoints of a lab in one folder. The suffix _1, _2, ... is the position of the member in `members`
    of the config (lab1: _1 = ensemble, _2 = base)."""

    def __init__(self, cfg, folder):
        self.cfg, self.folder = cfg, resolve(folder)
        self.member_names = [m["name"] for m in cfg["members"]]

    def path(self, job):
        k = self.member_names.index(job.member) + 1
        name = f"final_s{job.index:02d}_{k}.pt" if job.stage == "final" else f"cv_fold{job.fold}_s{job.index:02d}_{k}.pt"
        return self.folder / name

    def exists(self, job):
        return self.path(job).exists()

    def load(self, job):
        return torch.load(self.path(job), map_location="cpu", weights_only=True)

    def save(self, job, ckpt):
        path = self.path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(ckpt, tmp)
        tmp.rename(path)


class Experiment:
    """Configuration of one hardware with its data, split and checkpoint folder. The data are loaded on first use."""

    def __init__(self, config, checkpoints=None, device="cpu", extra=None, extra_texts=None):
        self.cfg = load_config(config)
        self.device = device
        self.store = CheckpointStore(self.cfg, checkpoints or self.cfg["output"]["checkpoints"])
        self._extra = (extra, extra_texts)

    @property
    def name(self):
        return self.cfg["name"]

    @property
    def member_names(self):
        return self.store.member_names

    def member(self, name):
        return next(m for m in self.cfg["members"] if m["name"] == name)

    @cached_property
    def data(self):
        extra, texts = self._extra
        return LabData(self.cfg, extra=extra, extra_texts=texts)

    @cached_property
    def split(self):
        """(development rows, hold-out rows, [(train rows, validation rows) for each fold])."""
        return self.data.split()

    def load(self):
        """Load the data and the split now instead of on first use."""
        _ = self.split
        return self

    def jobs(self, stage="all"):
        """Every model of the experiment, member by member: final models first, then the cross-validation models."""
        e, n_folds, out = self.cfg["ensemble"], int(self.cfg["split"]["n_folds"]), []
        for name in self.member_names:
            if stage in ("final", "all"):
                out += [ModelJob(name, "final", 0, i) for i in range(int(e["n_final_models"]))]
            if stage in ("cv", "all"):
                out += [ModelJob(name, "cv", k, i) for k in range(1, n_folds + 1) for i in range(int(e["n_cv_models"]))]
        return out

    def train_rows(self, job):
        dev, _, folds = self.split
        return dev if job.stage == "final" else folds[job.fold - 1][0]

    def train(self, job, log=None):
        """Train the model of `job` and save its checkpoint."""
        ckpt = Trainer(self.data, self.cfg, self.device).fit(self.member(job.member), self.train_rows(job), job.seed(self.cfg), log)
        ckpt.update({"lab": self.name, "member": job.member, "stage": job.stage, "fold": job.fold, "seed_index": job.index})
        self.store.save(job, ckpt)

    def predict(self, job, rows):
        """Predicted in-house wavelength (nm) of `rows` from the checkpoint of `job`."""
        return Predictor(self.data, self.cfg, self.device).predict(self.member(job.member), self.store.load(job), rows)


class Trainer:
    """Trains one model on given rows for a fixed number of epochs (no validation, no early stopping)."""

    def __init__(self, data, cfg, device="cpu"):
        self.data, self.cfg, self.device = data, cfg, device

    def _loader(self, dataset, torch_seed):
        gen = torch.Generator()
        gen.manual_seed(torch_seed)
        return torch.utils.data.DataLoader(dataset, batch_size=int(self.cfg["training"]["batch_size"]), shuffle=True,
                                           collate_fn=make_collate(self.device), generator=gen)

    def _epoch(self, net, loader, opt, norm, position):
        net.train()
        total, n = 0.0, 0
        for batch in loader:
            if isinstance(net, EnsembleFlowNet):
                net.self_pos = torch.tensor([position[r] for r in batch["rows"]])
            loss = cfm_loss(net, batch, self.cfg["loss"], norm["mu"], norm["sd"])
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=float(self.cfg["training"]["grad_clip"]))
            opt.step()
            total, n = total + loss.item(), n + 1
        return total / max(n, 1)

    def fit(self, member, train, torch_seed, log=None):
        """Checkpoint dict of a model trained on the rows `train` with the torch seed `torch_seed`."""
        log = log or (lambda s: None)
        inputs, norm = build_inputs(self.data, member, train)
        dataset = RecipeDataset(self.data, inputs, train)
        set_seed(torch_seed)
        loader = self._loader(dataset, torch_seed)
        net = build_network(member, self.cfg, x_dim=inputs["X"].shape[1]).to(self.device)
        set_memory(net, inputs, train, self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=float(member["lr"]), weight_decay=float(member["weight_decay"]))
        position = {int(r): j for j, r in enumerate(train)}
        epochs, t0 = int(member["epochs"]), time.time()
        for epoch in range(1, epochs + 1):
            loss = self._epoch(net, loader, opt, norm, position)
            if epoch % 10 == 0 or epoch == epochs:
                log(f"  epoch {epoch:3d}/{member['epochs']}  loss {loss:.4f}  {time.time() - t0:.0f}s")
        net.eval()
        return {"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "norm": {"mu": norm["mu"], "sd": norm["sd"], "x_mean": torch.tensor(norm["x_mean"]), "x_std": torch.tensor(norm["x_std"])},
                "train_ids": [str(x) for x in self.data.ids[train]], "torch_seed": int(torch_seed)}


class Predictor:
    """Predicts the in-house wavelength (nm) of rows of a LabData from one checkpoint."""

    BATCH_SIZE = 64

    def __init__(self, data, cfg, device="cpu"):
        self.data, self.cfg, self.device = data, cfg, device

    def predict(self, member, ckpt, rows):
        train = self.data.index_of(ckpt["train_ids"])
        inputs, norm = build_inputs(self.data, member, train, norm=ckpt["norm"])
        net = build_network(member, self.cfg, x_dim=inputs["X"].shape[1]).to(self.device)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        set_memory(net, inputs, train, self.device)
        loader = torch.utils.data.DataLoader(RecipeDataset(self.data, inputs, rows), batch_size=self.BATCH_SIZE, shuffle=False,
                                             collate_fn=make_collate(self.device))
        out = [integrate(net, b, int(self.cfg["flow"]["ode_steps"])).cpu().numpy().ravel() for b in loader]
        return np.concatenate(out).astype(np.float64) * norm["sd"] + norm["mu"]


def set_memory(net, inputs, train, device):
    """Give an ensemble network the memory of its training recipes (conditions and observed shifts)."""
    if isinstance(net, EnsembleFlowNet):
        net.set_memory(torch.tensor(inputs["X"][train]).to(device), torch.tensor((inputs["y1"] - inputs["y0"])[train]).to(device))
