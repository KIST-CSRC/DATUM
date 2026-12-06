"""Predict the in-house LSPR peak of new recipes with the trained ensemble. Set the variables under
`if __name__ == "__main__":` and run

  python predict.py

Input CSV, one row per recipe:
  recipe_id          any unique label
  paper_lambda_nm    LSPR peak reported in the paper
  <20 conditions>    the columns listed under data.condition_columns in the config
  methods_text       methods section of the paper (optional; an empty text is used if the column is missing)

The methods text is embedded with the text encoder named in the config (downloaded from the Hugging Face hub on
first use). The ensemble models also attend over the training recipes of the hardware, read from the config.
"""
import numpy as np
import pandas as pd

from lspr_cfm.data import load_config
from lspr_cfm.engine import Experiment


class NewRecipes:
    """Recipes read from a CSV file, turned into extra rows of the hardware table (ids prefixed with 'new:', which
    never collide with an id of the training table)."""

    ID_PREFIX = "new:"

    def __init__(self, path, data_cfg):
        self.path, self.d = path, data_cfg
        self.table = pd.read_csv(path)
        self._check_columns()

    def _check_columns(self):
        need = ["recipe_id", "paper_lambda_nm"] + list(self.d["condition_columns"])
        missing = [c for c in need if c not in self.table.columns]
        if missing:
            raise SystemExit(f"{self.path}: missing column(s): {', '.join(missing)}")

    def __len__(self):
        return len(self.table)

    def texts(self):
        if "methods_text" not in self.table.columns:
            return [""] * len(self)
        return self.table["methods_text"].fillna("").astype(str).tolist()

    def rows(self):
        extra = self.table[list(self.d["condition_columns"])].copy()
        extra[self.d["id_column"]] = [self.ID_PREFIX + str(r) for r in self.table["recipe_id"]]
        extra[self.d["paper_lambda_column"]] = self.table["paper_lambda_nm"].to_numpy(dtype=float)
        return extra


class RecipePredictor:
    """Prediction of the final models of every member for new recipes."""

    def __init__(self, config, input_path, checkpoints=None, device="cpu"):
        self.recipes = NewRecipes(input_path, load_config(config)["data"])
        self.exp = Experiment(config, checkpoints, device, extra=self.recipes.rows(), extra_texts=self.recipes.texts())
        self.names = self.exp.member_names

    def _member_predictions(self):
        """{member: [prediction of each final model]} for the new rows."""
        data = self.exp.data
        rows = np.arange(data.n_table, len(data.ids))
        P = {n: [] for n in self.names}
        for job in self.exp.jobs("final"):
            if self.exp.store.exists(job):
                P[job.member].append(self.exp.predict(job, rows))
        empty = [n for n in self.names if not P[n]]
        if empty:
            raise SystemExit(f"no final checkpoints in {self.exp.store.folder} for member(s): {', '.join(empty)}")
        return P

    def predict(self):
        P = self._member_predictions()
        member = {n: np.mean(P[n], axis=0) for n in self.names}
        new = self.recipes.table
        self.n_models = sum(len(P[n]) for n in self.names)
        return pd.DataFrame({"recipe_id": new["recipe_id"], "paper_lambda_nm": new["paper_lambda_nm"],
                             "predicted_lab_lambda_nm": np.mean([member[n] for n in self.names], axis=0),
                             **{f"pred_{n}_nm": member[n] for n in self.names},
                             "model_sd_nm": np.concatenate([P[n] for n in self.names]).std(axis=0)})

    def run(self, output):
        """Predict, write the table to `output` and print it."""
        out = self.predict()
        out.to_csv(output, index=False)
        pd.set_option("display.width", 200)
        print(out.round(1).to_string(index=False))
        print(f"\n{self.n_models} models ({', '.join(self.names)}); written to {output}")
        return out


if __name__ == "__main__":
    CONFIG = "configs/lab1.yaml"
    INPUT = "examples/new_recipes.csv"
    OUTPUT = "predictions.csv"
    CHECKPOINTS = None
    DEVICE = "cpu"

    RecipePredictor(CONFIG, INPUT, CHECKPOINTS, DEVICE).run(OUTPUT)
