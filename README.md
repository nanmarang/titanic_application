Simple Titanic Survival Streamlit App

A simple, beginner-friendly Streamlit web app that loads a trained Titanic Decision Tree model (`model.joblib`) and predicts survival probability in real time.

## Files

```text
project-05-titanic-streamlit-app/
├── app.py              # Simple Streamlit app with cached model loading & validation
├── train_model.py      # Trains DecisionTreeClassifier(max_depth=4) and saves model.joblib
├── model.joblib        # Saved scikit-learn model
├── requirements.txt    # Packages for Streamlit Community Cloud
├── test_app.py         # Simple unit tests for the app and model loading
└── README.md           # Run and deployment guide
