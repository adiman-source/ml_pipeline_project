from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "iris"
    test_size: float = 0.2
    random_state: int = 42
    model_name: str = "logreg"
    metric_name: str = "accuracy"
    output_path: Path = Path("artifacts/report.json")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data
