"""Conventional regression heads used by ``ablation_regression.py``.

Imports are local so installing an optional package is required only for its
corresponding estimator (for example, XGBoost).
"""

from __future__ import annotations

from typing import Any, Iterable


def build_regression_heads(names: Iterable[str] = ("ridge", "extratrees", "xgb"), *, random_state: int = 42) -> dict[str, Any]:
    """Construct requested conventional heads without fitting them."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, Ridge
    catalog: dict[str, Any] = {
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=.01, max_iter=5000),
        "elasticnet": ElasticNet(alpha=.01, l1_ratio=.5, max_iter=5000),
        "bayesridge": BayesianRidge(max_iter=500),
        "rf": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=.5, random_state=random_state, n_jobs=-1),
        "extratrees": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=.5, random_state=random_state, n_jobs=-1),
    }
    selected = set(names)
    if "xgb" in selected:
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise ImportError("Install xgboost to use the 'xgb' regression head.") from error
        catalog["xgb"] = XGBRegressor(n_estimators=500, learning_rate=.03, max_depth=5, subsample=.8,
                                      colsample_bytree=.8, reg_alpha=.1, reg_lambda=1., tree_method="hist",
                                      random_state=random_state, n_jobs=-1, verbosity=0)
    unknown = selected - catalog.keys()
    if unknown:
        raise ValueError(f"Unknown or unavailable regression head(s): {sorted(unknown)}")
    return {name: catalog[name] for name in names}
