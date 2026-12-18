from pathlib import Path
import numpy as np
import pytest

from ml_pipeline.config import ExperimentConfig
from ml_pipeline.models import get_model_strategy
from ml_pipeline.pipeline import ClassificationPipeline
from ml_pipeline.validation import (
    FiniteValuesHandler,
    NonEmptyAndShapeHandler,
    TargetClassesHandler,
    build_default_validator,
)


def test_validation_chain_rejects_nan_and_single_class() -> None:
    """Проверка данных: цепочка валидаторов корректно отлавливает ошибки на каждом звене."""
    validator = build_default_validator()

    #Проверка на пустой массив (первое звено)
    with pytest.raises(ValueError, match="пуст"):
        validator.handle(np.array([]), np.array([]))

    #Проверка на NaN (второе звено)
    X_nan = np.array([[1.0, 2.0], [np.nan, 4.0]])
    y_ok = np.array([0, 1])
    with pytest.raises(ValueError, match="NaN"):
        validator.handle(X_nan, y_ok)

    #Проверка на единственный класс (третье звено)
    X_ok = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_one_class = np.array([0, 0])
    with pytest.raises(ValueError, match="минимум 2 класса"):
        validator.handle(X_ok, y_one_class)


def test_custom_short_validation_chain() -> None:
    """Проверка гибкости Chain of Responsibility: можно собрать сокращенную цепочку."""
    chain = NonEmptyAndShapeHandler()
    chain.set_next(FiniteValuesHandler())

    # Не должно упасть на 1 классе, так как TargetClassesHandler не включен в цепочку
    chain.handle(np.array([[1.0], [2.0]]), np.array([0, 0]))


def test_no_data_leakage_in_preprocessing(tmp_path: Path) -> None:
    """Важный сценарий: скейлер обучается строго на train, test не влияет на параметры."""
    X = np.array([
        [10.0], [10.0], [10.0], [10.0],
        [10.0], [10.0], [10.0], [10.0],
        [10000.0], [10000.0],
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])

    cfg = ExperimentConfig(test_size=0.2, random_state=42, output_path=tmp_path / "report.json")
    pipeline = ClassificationPipeline(
        config=cfg,
        validator=build_default_validator(),
        model=get_model_strategy("logreg", 42),
        data_loader=lambda: (X, y),
    )
    pipeline.run()

    assert not np.isclose(pipeline.scaler.mean_[0], 2008.0)


def test_end_to_end_reproducibility(tmp_path: Path) -> None:
    """Сквозной сценарий: одинаковый random_state дает идентичный результат."""
    cfg1 = ExperimentConfig(model_name="rf", random_state=42, output_path=tmp_path / "r1.json")
    cfg2 = ExperimentConfig(model_name="rf", random_state=42, output_path=tmp_path / "r2.json")

    rep1 = ClassificationPipeline(cfg1, build_default_validator(), get_model_strategy("rf", 42)).run()
    rep2 = ClassificationPipeline(cfg2, build_default_validator(), get_model_strategy("rf", 42)).run()

    assert rep1["status"] == "success"
    assert rep1["metric_value"] == rep2["metric_value"]
    assert (tmp_path / "r1.json").exists()

