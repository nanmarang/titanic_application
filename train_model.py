"""Train a simple Titanic Decision Tree model and save it to model.joblib."""

from pathlib import Path
import joblib
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model.joblib"
LOCAL_CSV = PROJECT_DIR.parent / "project-04-titanic-classifier" / "data" / "titanic.csv"


def train_and_save(output_path: Path = MODEL_PATH) -> DecisionTreeClassifier:
    """Train DecisionTreeClassifier(max_depth=4) and save it with joblib."""
    raw = pd.read_csv(LOCAL_CSV) if LOCAL_CSV.exists() else sns.load_dataset("titanic")
    df = raw[["survived"] + FEATURES].dropna().copy()
    df["sex"] = (df["sex"] == "female").astype(int)

    X = df[FEATURES]
    y = df["survived"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, output_path)
    print(f"Saved {output_path.name} (test accuracy: {acc:.1%})")
    return model


if __name__ == "__main__":
    train_and_save()
