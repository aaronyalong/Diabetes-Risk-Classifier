"""Feature sets."""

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
