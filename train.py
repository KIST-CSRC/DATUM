"""Train every model of an experiment. Set the variables under `if __name__ == "__main__":` and run

  python train.py

  STAGE = "final"   models trained on the whole development set (evaluated on the hold-out set)
  STAGE = "cv"      models trained on four of the five development folds (evaluated on the fifth)
  STAGE = "all"     both

Models whose checkpoint file already exists are skipped, so an interrupted run can be resumed.
Each model is trained on one CPU thread; this keeps the result of a given seed reproducible.
"""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from lspr_cfm.engine import Experiment


class Worker:
    """Trains models in one process. The experiment (data and split) is loaded once per process by `init`."""

    experiment = None

    @classmethod
    def init(cls, config, checkpoints, device):
        torch.set_num_threads(1)
        cls.experiment = Experiment(config, checkpoints, device).load()

    @classmethod
    def run(cls, job, verbose=False):
        """(job, 'exists' or 'trained', seconds)."""
        exp = cls.experiment
        if exp.store.exists(job):
            return job, "exists", 0.0
        t0 = time.time()
        exp.train(job, log=print if verbose else None)
        return job, "trained", time.time() - t0


class TrainingRun:
    """The models selected on the command line, trained one after another or in parallel worker processes."""

    def __init__(self, config, checkpoints=None, stage="all", members=None, workers=1, device="cpu"):
        self.config, self.device, self.workers = config, device, workers
        self.experiment = Experiment(config, checkpoints, device)
        self.checkpoints = self.experiment.store.folder
        self.jobs = self._select(stage, members)

    def _select(self, stage, members):
        """Jobs of the stage, filtered by member, the longest-training member first."""
        exp = self.experiment
        jobs = exp.jobs(stage)
        if members:
            jobs = [j for j in jobs if j.member in members.split(",")]
        return sorted(jobs, key=lambda j: -int(exp.member(j.member)["epochs"]))

    def _report(self, k, result):
        job, status, sec = result
        state = "already there, skipped" if status == "exists" else f"trained in {sec:.0f} s"
        print(f"[{k}/{len(self.jobs)}] {job.describe()}: {state}", flush=True)

    def _run_serial(self):
        Worker.init(self.config, self.checkpoints, self.device)
        for k, job in enumerate(self.jobs, 1):
            print(f"training {job.member} / {job.stage} / fold {job.fold} / model {job.index}", flush=True)
            self._report(k, Worker.run(job, verbose=True))

    def _run_parallel(self):
        with ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"), initializer=Worker.init,
                                 initargs=(self.config, self.checkpoints, self.device)) as ex:
            for k, result in enumerate(ex.map(Worker.run, self.jobs), 1):
                self._report(k, result)

    def run(self):
        print(f"{self.experiment.name}: {len(self.jobs)} models -> {self.checkpoints}  ({self.workers} worker(s))", flush=True)
        if self.workers <= 1:
            self._run_serial()
        else:
            self._run_parallel()
        print("done", flush=True)


if __name__ == "__main__":
    CONFIG = "configs/lab1.yaml"
    CHECKPOINTS = "runs/lab1"
    STAGE = "all"
    MEMBERS = None
    WORKERS = 6
    DEVICE = "cpu"

    TrainingRun(CONFIG, checkpoints=CHECKPOINTS, stage=STAGE, members=MEMBERS,
                workers=WORKERS, device=DEVICE).run()
