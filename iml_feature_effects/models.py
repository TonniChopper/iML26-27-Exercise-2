"""Models from underfit to overfit.

We use two model classes, each with one "complexity knob", so it is easy to argue where a model is:

* k-nearest neighbours: large k averages over many points (almost a constant, underfit), k = 1 memorises
  every training point (overfit).
* gradient boosting with trees of depth 6: 1 round is far too little (underfit), many rounds fit the
  training data almost perfectly (overfit on noisy data).

The models of each family are listed from least to most complex.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KNN_K = [200, 50, 15, 5, 1]
GB_ROUNDS = [1, 5, 20, 100, 500]


def knn(k: int) -> BaseEstimator:
    """kNN on standardized features (distances would be dominated by large-scale features otherwise)."""
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))


def gb(rounds: int, seed: int = 0) -> BaseEstimator:
    return GradientBoostingRegressor(n_estimators=rounds, max_depth=6, random_state=seed)


def get_models(seed: int = 0) -> dict[str, BaseEstimator]:
    """Unfitted models keyed by name, e.g. ``knn_k5`` or ``gb_n100``, ordered by complexity within a family."""
    models = {f"knn_k{k}": knn(k) for k in KNN_K}
    models |= {f"gb_n{n}": gb(n, seed) for n in GB_ROUNDS}
    return models


def family(name: str) -> str:
    """``"knn"`` or ``"gb"`` for a model name from :func:`get_models`."""
    return name.split("_")[0]


def complexity(name: str) -> int:
    """Position of the model in its family, 0 = least complex."""
    knob = int(name.split("_")[1][1:])
    return KNN_K.index(knob) if family(name) == "knn" else GB_ROUNDS.index(knob)
