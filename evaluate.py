"""Evaluate an experiment from its checkpoints. Set the variables under `if __name__ == "__main__":` and run

  python evaluate.py

  CHECKPOINTS = None          the shipped checkpoints (output.checkpoints of the config)
  CHECKPOINTS = "runs/lab1"   checkpoints from train.py

Two protocols, both with RMSE, MAE and R2 on the wavelength in nm and on the photon energy in eV (columns *_eV;
predictions are converted with E = 1239.84 / wavelength before the error is computed):
  hold-out          models trained on the whole development set predict the hold-out set (never used in training)
  cross-validation  for each of the five development folds, models trained on the other four folds predict it

Every model is trained for a fixed number of epochs, so neither protocol selects anything on the rows it scores.
The prediction is the equal-weight average of the members, each member being the average of its model seeds.
Tables are printed and written to the results folder as CSV.
"""
import numpy as np
import pandas as pd

from lspr_cfm.data import METRIC_KEYS, metrics
from lspr_cfm.engine import Experiment, resolve


class Evaluator:
    """Hold-out and cross-validation scores of an experiment, printed and written as CSV tables."""

    def __init__(self, experiment, results=None):
        self.exp = experiment
        self.data = experiment.data
        self.dev, self.test, self.folds = experiment.split
        self.names = experiment.member_names
        self.id_column = experiment.cfg["data"]["id_column"]
        self.results = resolve(results or experiment.cfg["output"]["results"])
        self.results.mkdir(parents=True, exist_ok=True)

    def _predictions(self, stage, rows_of):
        """{(member, fold): array [n_models, n_rows]} for every checkpoint of the stage that exists."""
        out = {}
        for job in self.exp.jobs(stage):
            if self.exp.store.exists(job):
                out.setdefault((job.member, job.fold), []).append(self.exp.predict(job, rows_of(job.fold)))
        return {k: np.array(v) for k, v in out.items()}

    @staticmethod
    def _show(table):
        print(table.round({k: 4 if k.endswith("_eV") and not k.startswith("R2") else 3 for k in METRIC_KEYS}).to_string(index=False))

    def _save(self, table, name):
        table.to_csv(self.results / name, index=False)

    def holdout(self):
        test, y = self.test, self.data.y[self.test]
        P = self._predictions("final", lambda fold: test)
        if len(P) < len(self.names):
            print("\nhold-out: no final checkpoints found for " + ", ".join(n for n in self.names if (n, 0) not in P))
            return
        ens = np.mean([P[(n, 0)].mean(0) for n in self.names], axis=0)
        table = pd.DataFrame([{"n_models": sum(len(P[(n, 0)]) for n in self.names), **metrics(y, ens)}])
        print(f"\n== hold-out set (n = {len(test)})")
        self._show(table)
        self._save(table, "holdout_metrics.csv")
        self._save(pd.DataFrame({self.id_column: self.data.ids[test], "paper_lambda_nm": self.data.paper[test], "lab_lambda_nm": y,
                                 "pred_datum_nm": ens, "abs_error_nm": np.abs(ens - y)}),
                   "holdout_predictions.csv")

    def cross_validation(self):
        folds, y = self.folds, self.data.y
        P = self._predictions("cv", lambda fold: folds[fold - 1][1])
        ks = [k for k in range(1, len(folds) + 1) if all((n, k) in P for n in self.names)]
        if len(ks) < len(folds):
            print(f"\ncross-validation: checkpoints of all members found for {len(ks)} of {len(folds)} folds; skipped")
            return
        rows, parts = [], []
        for k in ks:
            va = folds[k - 1][1]
            ens = np.mean([P[(n, k)].mean(0) for n in self.names], axis=0)
            rows.append({"fold": k, "n": len(va), **metrics(y[va], ens)})
            parts.append(pd.DataFrame({self.id_column: self.data.ids[va], "fold": k, "paper_lambda_nm": self.data.paper[va],
                                       "lab_lambda_nm": y[va], "pred_datum_nm": ens}))
        table, cv = pd.DataFrame(rows), pd.concat(parts, ignore_index=True)
        n_models = len(P[(self.names[0], ks[0])])
        print(f"\n== 5-fold cross-validation on the development set (n = {len(cv)}, {n_models} model(s) per member and fold)")
        summary = pd.DataFrame([{"fold": "mean", "n": len(cv), **{k: table[k].mean() for k in METRIC_KEYS}},
                                {"fold": "sd", "n": len(cv), **{k: table[k].std() for k in METRIC_KEYS}},
                                {"fold": "pooled", "n": len(cv), **metrics(cv["lab_lambda_nm"], cv["pred_datum_nm"])}])
        table = pd.concat([table.astype({"fold": str}), summary], ignore_index=True)
        self._show(table)
        self._save(table, "cv_metrics.csv")
        self._save(cv, "cv_predictions.csv")

    def run(self, stage="all"):
        pd.set_option("display.width", 200)
        print(f"{self.exp.name}: {len(self.dev)} development rows, {len(self.test)} hold-out rows "
              f"(split seed {self.exp.cfg['split']['seed']}); checkpoints: {self.exp.store.folder}")
        if stage in ("holdout", "all"):
            self.holdout()
        if stage in ("cv", "all"):
            self.cross_validation()
        print(f"\ntables written to {self.results}")


if __name__ == "__main__":
    CONFIG = "configs/lab1.yaml"
    CHECKPOINTS = None
    RESULTS = None
    STAGE = "all"
    DEVICE = "cpu"

    Evaluator(Experiment(CONFIG, CHECKPOINTS, DEVICE), RESULTS).run(STAGE)
