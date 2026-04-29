from pathlib import Path
import json
from model_utils import train_and_save

DATA_PATH = Path("data/heart.csv")
ARTIFACTS_DIR = Path("artifacts")

if __name__ == "__main__":
    info = train_and_save(DATA_PATH, ARTIFACTS_DIR)
    with open(ARTIFACTS_DIR / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("Training complete.")
    print(f"Best model: {info['best_model_name']}")
    print(f"Saved to: {info['model_path']}")
