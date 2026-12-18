import argparse
import json
from pathlib import Path

from ml_pipeline.config import ExperimentConfig
from ml_pipeline.models import get_model_strategy
from ml_pipeline.pipeline import ClassificationPipeline
from ml_pipeline.validation import build_default_validator


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Запуск ML-пайплайна классификации")
    parser.add_argument("--model", default="logreg", help="Имя модели (logreg, rf)")
    parser.add_argument("--metric", default="accuracy", help="Метрика (accuracy, f1_macro)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Доля тестовой выборки")
    parser.add_argument("--seed", type=int, default=42, help="Фиксированный random_state")
    parser.add_argument("--output", type=Path, default=Path("artifacts/report.json"))
    args = parser.parse_args()

    return ExperimentConfig(
        model_name=args.model,
        metric_name=args.metric,
        test_size=args.test_size,
        random_state=args.seed,
        output_path=args.output,
    )


def main() -> None:
    config = parse_args()
    validator = build_default_validator()
    model = get_model_strategy(config.model_name, config.random_state)

    pipeline = ClassificationPipeline(
        config=config,
        validator=validator,
        model=model,
    )
    report = pipeline.run()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

