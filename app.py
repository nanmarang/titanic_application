"""Simple Streamlit web app to predict Titanic passenger survival."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


@st.cache_resource
def load_model(path: Path = MODEL_PATH):
    """Load the saved model once and cache it across clicks."""
    if not path.exists():
        raise FileNotFoundError(f"Missing model file: {path}")
    return joblib.load(path)


def build_input_row(pclass: int, sex: str, age: int | float, fare: int | float) -> pd.DataFrame:
    """Validate inputs and return a 1-row DataFrame matching training feature order."""
    if pclass not in (1, 2, 3):
        raise ValueError("Passenger class must be 1, 2, or 3.")
    if sex not in ("female", "male"):
        raise ValueError("Sex must be 'female' or 'male'.")
    if age is None or not isinstance(age, (int, float)) or not (1 <= age <= 80):
        raise ValueError("Age must be a number between 1 and 80.")
    if fare is None or not isinstance(fare, (int, float)) or not (0 <= fare <= 500):
        raise ValueError("Fare must be a number between 0 and 500.")

    sex_num = 1 if sex == "female" else 0
    return pd.DataFrame([[pclass, sex_num, age, fare]], columns=FEATURES)


def main() -> None:
    st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
    st.title("Titanic Survival Predictor")
    st.write("Adjust the passenger details below to estimate survival probability.")

    pclass = st.selectbox("Passenger Class (1 = Upper, 2 = Middle, 3 = Lower)", [1, 2, 3], index=1)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    age = st.slider("Age", min_value=1, max_value=80, value=29)
    fare = st.slider("Ticket Fare ($)", min_value=0, max_value=500, value=32)

    if st.button("Predict Survival"):
        try:
            model = load_model(MODEL_PATH)
            row = build_input_row(pclass, sex, age, fare)
            prob = float(model.predict_proba(row)[0][1])
        except FileNotFoundError:
            st.error("Model file `model.joblib` was not found. Run `python train_model.py` first.")
            st.stop()
        except ValueError as err:
            st.error(f"Invalid input: {err}")
            st.stop()
        except Exception:
            st.error("Something went wrong while running the prediction.")
            st.stop()

        outcome = "Likely Survived" if prob >= 0.5 else "Likely Did Not Survive"
        st.metric("Survival Probability", f"{prob:.0%}", delta=outcome)
        st.caption(
            "Educational demo only (not advice). Uses a Decision Tree trained on "
            "714 historical Titanic passenger records with class, sex, age, and fare."
        )


if __name__ == "__main__":
    main()
