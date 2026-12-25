
# Original NHANES column names mapped to project-friendly names

COLUMN_MAPPING = {
    "SEQN": "participant_id",
    "RIDAGEYR": "age",
    "RIAGENDR": "sex",
    "RIDRETH3": "race_ethnicity",
    "BMXHT": "height_cm",
    "BMXWT": "weight_kg",
    "BMXBMI": "bmi",
    "SMQ020": "smoked_100_cigarettes",
    "SMQ040": "current_smoking_frequency",
    "SMD030": "age_started_smoking",
    "SMD055": "age_last_smoked_regularly",
    "SMD057": "cigarettes_per_day_when_quit",
    "SMQ050Q": "quit_smoking_duration",
    "SMQ050U": "quit_smoking_unit",
    "SPXNFEV1": "fev1",
    "SPXNFVC": "fvc",
    "SPXNSTAT": "spirometry_status",
    "SPXNQFV1": "fev1_quality",
    "SPXNQFVC": "fvc_quality"
}

RACE_ETHNICITY_MAPPING = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other Race - Including Multi-Racial"
}

SEX_MAPPING = {
    "Male": 1,
    "Female": 2
}

SMOKING_MAPPING = {
    "Yes": 1,
    "No": 2
}

SMOKING_FREQUENCY_MAPPING = {
    "Every day": 1,
    "Some days": 2,
    "Not at all": 3
}

# Minimum columns required for the basic model

BASIC_MODEL_COLUMNS = [
    "age",
    "sex",
    "race_ethnicity",
    "height_cm",
    "weight_kg",
    "fev1"
]


# Columns needed for the smoking-extended model

SMOKING_MODEL_COLUMNS = [
    "race_ethnicity",
    "smoked_100_cigarettes",
    "current_smoking_frequency",
    "age_started_smoking",
    "age_last_smoked_regularly",
    "cigarettes_per_day_when_quit",
    "quit_smoking_duration",
    "quit_smoking_unit"
]


# Columns needed for spirometry quality checks

QUALITY_COLUMNS = [
    "fvc",
    "spirometry_status",
    "fev1_quality",
    "fvc_quality"
]

print("Configuration file created.")
