"""GBR + ExtraTrees + Ridge stacked regression baseline from the MatSciBERT experiment."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict_stacked_delta(x_train: np.ndarray, delta_train: np.ndarray, x_test: np.ndarray, paper_test: np.ndarray, *, random_state: int = 42) -> np.ndarray:
    """Predict lab values by stacking delta regressors, then adding paper values."""
    gbr = GradientBoostingRegressor(random_state=random_state, n_estimators=600, learning_rate=.03, max_depth=3, subsample=.8)
    trees = ExtraTreesRegressor(random_state=random_state, n_estimators=800, max_depth=None, min_samples_split=2)
    gbr.fit(x_train, delta_train); trees.fit(x_train, delta_train)
    scaler = StandardScaler().fit(x_train)
    train_meta = np.column_stack((scaler.transform(x_train), gbr.predict(x_train), trees.predict(x_train)))
    test_meta = np.column_stack((scaler.transform(x_test), gbr.predict(x_test), trees.predict(x_test)))
    return paper_test + Ridge(alpha=1.).fit(train_meta, delta_train).predict(test_meta)
