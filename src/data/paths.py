from pathlib import Path


def model_data_dir(root: Path) -> Path:
    data_dir = root / "data"
    if (data_dir / "models" / "xgboost_production.pkl").exists():
        return data_dir
    return root / "notebooks" / "data"
