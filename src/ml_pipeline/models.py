from typing import Callable, Protocol
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ClassifierStrategy(Protocol):
    """Интерфейс стратегии классификации."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class LogRegStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = LogisticRegression(random_state=random_state, max_iter=200)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


class RandomForestStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = RandomForestClassifier(n_estimators=50, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


_STRATEGIES: dict[str, Callable[[int], ClassifierStrategy]] = {
    "logreg": LogRegStrategy,
    "rf": RandomForestStrategy,
}


def get_model_strategy(name: str, random_state: int) -> ClassifierStrategy:
    if name not in _STRATEGIES:
        available = ", ".join(_STRATEGIES.keys())
        raise ValueError(f"Неизвестная модель '{name}'. Доступны: {available}")
    return _STRATEGIES[name](random_state)
