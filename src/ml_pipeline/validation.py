from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class DataValidationHandler(ABC):
    """Базовое звено цепочки проверок входных данных."""

    def __init__(self) -> None:
        self._next_handler: Optional[DataValidationHandler] = None

    def set_next(self, handler: "DataValidationHandler") -> "DataValidationHandler":
        self._next_handler = handler
        return handler

    def handle(self, X: np.ndarray, y: np.ndarray) -> None:
        self._check(X, y)
        if self._next_handler is not None:
            self._next_handler.handle(X, y)

    @abstractmethod
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        """Конкретная проверка текущего звена."""


class NonEmptyAndShapeHandler(DataValidationHandler):
    """Проверяет, что массивы не пусты и имеют одинаковое число строк."""

    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0 or y.size == 0:
            raise ValueError("Датасет пуст.")
        if len(X) != len(y):
            raise ValueError(f"Несовпадение длин X ({len(X)}) и y ({len(y)}).")


class FiniteValuesHandler(DataValidationHandler):
    """Проверяет отсутствие NaN и бесконечных значений в признаках."""

    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("В признаках X обнаружены NaN или бесконечные значения.")


class TargetClassesHandler(DataValidationHandler):
    """Проверяет, что в целевой переменной есть минимум 2 класса."""

    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            raise ValueError("Для классификации требуется минимум 2 класса.")


def build_default_validator() -> DataValidationHandler:
    """Собирает стандартную цепочку валидаторов."""
    shape_check = NonEmptyAndShapeHandler()
    finite_check = FiniteValuesHandler()
    classes_check = TargetClassesHandler()

    shape_check.set_next(finite_check).set_next(classes_check)
    return shape_check

