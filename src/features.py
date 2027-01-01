"""Feature sets and scaling."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Features a person could report without a clinic visit: demographics,
# lifestyle, symptoms, medical history and environment. The other 18 columns
# are lab results, blood pressure, medications and questionnaire scores.
ACCESSIBLE = [
    "Age", "Gender", "Ethnicity", "SocioeconomicStatus", "EducationLevel", "BMI",
    "Smoking", "AlcoholConsumption", "PhysicalActivity", "DietQuality", "SleepQuality",
    "FamilyHistoryDiabetes", "GestationalDiabetes", "PolycysticOvarySyndrome",
    "PreviousPreDiabetes", "Hypertension", "FrequentUrination", "ExcessiveThirst",
    "UnexplainedWeightLoss", "BlurredVision", "SlowHealingSores", "TinglingHandsFeet",
    "HeavyMetalsExposure", "OccupationalExposureChemicals", "WaterQuality",
]

FEATURE_SETS = ("full", "accessible")


def select(X, feature_set):
    """Return the columns of one feature set: 'full' (all 43) or 'accessible' (25)."""
    if feature_set == "full":
        return X
    if feature_set == "accessible":
        return X[ACCESSIBLE]
    raise ValueError(f"unknown feature set: {feature_set}")


def scale_all_rows(X):
    """Standardise each column to mean 0 and SD 1, using every row of X.

    This is what the original notebook does. The scaler is fit before the
    train/test split, so it sees the rows that are later used for testing.
    """
    scaled = StandardScaler().fit_transform(X)
    return pd.DataFrame(scaled, columns=X.columns, index=X.index)
