"""Load the dataset and make the train/test split."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "diabetes_data.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

TARGET = "Diagnosis"
# PatientID is a row identifier and DoctorInCharge holds a single constant value.
NON_FEATURE_COLUMNS = ["PatientID", "DoctorInCharge"]

RANDOM_STATE = 42
TEST_SIZE = 0.25


def load_data(path=DATA_PATH):
    """Return the 43 predictor columns and the binary target."""
    df = pd.read_csv(path).drop(columns=NON_FEATURE_COLUMNS)
    return df.drop(columns=TARGET), df[TARGET]


def split(X, y):
    """Stratified 75/25 split. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
