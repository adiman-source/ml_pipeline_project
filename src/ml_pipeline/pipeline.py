import json
from typing import Any, Callable
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ml_pipeline.config import ExperimentConfig
from ml_pipeline.models import ClassifierStrategy
from ml_pipeline.validation import DataValidationHandler

DataLoader = Callable[[], tuple[np.ndarray, np.ndarray]]


def load_iris_data() -> tuple[np.ndarray, np.ndarray]:
    data = load_iris()
    return data.data, data.target


class ClassificationPipeline:
    """Координатор шагов ML-эксперимента."""

    def __init__(
        self,
        config: ExperimentConfig,
        validator: DataValidationHandler,
        model: ClassifierStrategy,
        data_loader: DataLoader = load_iris_data,
    ) -> None:
        self.config = config
        self.validator = validator
        self.model = model
        self.data_loader = data_loader
        self.scaler = StandardScaler()

    def run(self) -> dict[str, Any]:
        # 1. Данные
        X, y = self.data_loader()

        # 2. Проверка (Chain of Responsibility)
        self.validator.handle(X, y)

        # 3. Воспроизводимое разделение на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

        # 4. Предобработка (fit строго на train)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 5. Обучение (Strategy)
        self.model.fit(X_train_scaled, y_train)

        # 6. Оценка
        preds = self.model.predict(X_test_scaled)
        metric_value = self._compute_metric(y_test, preds)

        # 7. Сохранение результата
        report = {
            "status": "success",
            "config": self.config.to_dict(),
            "model": self.config.model_name,
            "metric": self.config.metric_name,
            "metric_value": round(float(metric_value), 4),
        }
        self._save_report(report)
        return report

    def _compute_metric(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if self.config.metric_name == "accuracy":
            return accuracy_score(y_true, y_pred)
        if self.config.metric_name == "f1_macro":
            return f1_score(y_true, y_pred, average="macro")
        raise ValueError(f"Неподдерживаемая метрика: {self.config.metric_name}")

    def _save_report(self, report: dict[str, Any]) -> None:
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.output_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)