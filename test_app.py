"""Simple unit tests for the Titanic Survival Streamlit app (Project 05)."""

from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from sklearn.tree import DecisionTreeClassifier

import app as app_module


class _StopApp(Exception):
    """Sentinel raised by mocked st.stop()."""


def _fake_st(pclass: int, sex: str, age: int, fare: int, clicked: bool) -> MagicMock:
    st_mock = MagicMock()
    st_mock.selectbox.return_value = pclass
    st_mock.radio.return_value = sex
    st_mock.slider.side_effect = [age, fare]
    st_mock.button.return_value = clicked
    st_mock.stop.side_effect = _StopApp()
    return st_mock


class TestTitanicApp(unittest.TestCase):
    def test_build_input_row_valid(self) -> None:
        df = app_module.build_input_row(pclass=1, sex="female", age=25, fare=100)
        self.assertEqual(list(df.columns), ["pclass", "sex", "age", "fare"])
        self.assertEqual(df.iloc[0].tolist(), [1, 1, 25, 100])

        df_male = app_module.build_input_row(pclass=3, sex="male", age=30, fare=10)
        self.assertEqual(df_male.iloc[0].tolist(), [3, 0, 30, 10])

    def test_build_input_row_invalid(self) -> None:
        for kwargs in [
            {"pclass": 4, "sex": "female", "age": 25, "fare": 50},
            {"pclass": 2, "sex": "other", "age": 25, "fare": 50},
            {"pclass": 2, "sex": "male", "age": float("nan"), "fare": 50},
            {"pclass": 2, "sex": "male", "age": 25, "fare": -5},
        ]:
            with self.assertRaises(ValueError):
                app_module.build_input_row(**kwargs)

    def test_load_model(self) -> None:
        model = app_module.load_model.__wrapped__(app_module.MODEL_PATH)
        self.assertIsInstance(model, DecisionTreeClassifier)
        with self.assertRaises(FileNotFoundError):
            app_module.load_model.__wrapped__(Path("does_not_exist.joblib"))

    def test_high_and_low_survival_predictions(self) -> None:
        st_high = _fake_st(pclass=1, sex="female", age=25, fare=100, clicked=True)
        with patch.object(app_module, "st", st_high):
            app_module.main()
        st_high.metric.assert_called_once()
        self.assertEqual(st_high.metric.call_args.kwargs["delta"], "Likely Survived")
        self.assertGreater(float(st_high.metric.call_args.args[1].rstrip("%")), 80.0)
        st_high.caption.assert_called_once()

        st_low = _fake_st(pclass=3, sex="male", age=35, fare=8, clicked=True)
        with patch.object(app_module, "st", st_low):
            app_module.main()
        self.assertEqual(st_low.metric.call_args.kwargs["delta"], "Likely Did Not Survive")
        self.assertLess(float(st_low.metric.call_args.args[1].rstrip("%")), 20.0)

    def test_missing_model_shows_friendly_error(self) -> None:
        st_mock = _fake_st(pclass=2, sex="female", age=29, fare=32, clicked=True)
        missing = Path(__file__).resolve().parent / "missing_model.joblib"
        with patch.object(app_module, "st", st_mock), patch.object(app_module, "MODEL_PATH", missing):
            with self.assertRaises(_StopApp):
                app_module.main()
        st_mock.error.assert_called_once()
        self.assertIn("model.joblib", st_mock.error.call_args.args[0])
        st_mock.stop.assert_called_once()

    def test_invalid_input_shows_friendly_error(self) -> None:
        st_mock = _fake_st(pclass=99, sex="female", age=29, fare=32, clicked=True)
        with patch.object(app_module, "st", st_mock):
            with self.assertRaises(_StopApp):
                app_module.main()
        st_mock.error.assert_called_once()
        self.assertIn("Invalid input", st_mock.error.call_args.args[0])
        st_mock.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
