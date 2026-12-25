import pandas as pd

from DataToolkit.logger import logger

from DataToolkit.config import COLUMN_MAPPING

from DataToolkit.exceptions import DataValidationError, DataCleaningError
from DataToolkit.data_validator import validate_cleaning_columns

def rename_columns(data):

    try:
        data = data.rename(columns=COLUMN_MAPPING)

        logger.info("Column names standardized successfully.")

        return data

    except Exception as error:

        logger.error(f"Could not rename columns: {error}")

        raise DataValidationError("Column renaming failed.")

def clean_special_codes(data):

    cleaned_data = data.copy()

    special_codes = {
      "smoked_100_cigarettes": [7, 9],
      "current_smoking_frequency": [7, 9],
      "age_started_smoking": [777, 999],
      "age_last_smoked_regularly": [777, 999],
      "cigarettes_per_day_when_quit": [777, 999],
      "quit_smoking_duration": [77777, 99999],
      "quit_smoking_unit": [7, 9]
    }

    for column, codes in special_codes.items():
        cleaned_data[column] = cleaned_data[column].replace(
            codes, float("nan")
        )
    cleaned_data["age_started_smoking"] = cleaned_data[
    "age_started_smoking"
    ].replace(5.397605346934028e-79, 0)

    logger.info("Special missing-value codes cleaned successfully.")

    return cleaned_data

def filter_complete_exams(data):

    cleaned_data = data[
        data["spirometry_status"] == 1
    ].copy()

    logger.info("Complete spirometry exams selected successfully.")

    return cleaned_data


def filter_valid_lung_data(data):

    cleaned_data = data.dropna(
        subset=["fev1", "fvc"]
    ).copy()

    logger.info("Valid FEV1 and FVC measurements selected successfully.")

    return cleaned_data


def filter_quality_grades(data):

    cleaned_data = data[
        data["fev1_quality"].isin(["A", "B"]) &
        data["fvc_quality"].isin(["A", "B"])
    ].copy()

    logger.info("A/B spirometry quality grades selected successfully.")

    return cleaned_data


def filter_age(data):

    cleaned_data = data[
        (data["age"] >= 20) &
        (data["age"] <= 79)
    ].copy()

    logger.info("Participants aged 20 to 79 selected successfully.")

    return cleaned_data

def classify_smoking(data):

    cleaned_data = data.copy()

    def get_smoking_group(row):

        if row["smoked_100_cigarettes"] == 2:
            return "Never smoker"

        elif row["smoked_100_cigarettes"] == 1:

            if row["current_smoking_frequency"] == 3:
                return "Former smoker"

            elif row["current_smoking_frequency"] in [1, 2]:
                return "Current smoker"

        return "Unknown"

    cleaned_data["smoking_group"] = cleaned_data.apply(
        get_smoking_group,
        axis=1
    )

    logger.info("Smoking groups classified successfully.")

    return cleaned_data

def fill_demographic_missing_values(data):

    cleaned_data = data.copy()

    demographic_columns = [
        "height_cm",
        "weight_kg",
        "bmi"
    ]

    for column in demographic_columns:

        median_value = cleaned_data[column].median()

        cleaned_data[column] = cleaned_data[column].fillna(
            median_value
        )

    logger.info("Demographic missing values handled successfully.")

    return cleaned_data
def clean_dataset(data):

    try:
        cleaned_data = rename_columns(data)

        validate_cleaning_columns(cleaned_data)

        cleaned_data = clean_special_codes(cleaned_data)

        cleaned_data = filter_complete_exams(cleaned_data)

        cleaned_data = filter_valid_lung_data(cleaned_data)

        cleaned_data = filter_quality_grades(cleaned_data)

        cleaned_data = filter_age(cleaned_data)

        cleaned_data = classify_smoking(cleaned_data)

        logger.info("Complete dataset cleaning pipeline finished.")

        return cleaned_data

    except DataCleaningError:
        raise

    except Exception as error:

        logger.error(f"Dataset cleaning failed: {error}")

        raise DataCleaningError(
            f"Dataset cleaning pipeline failed: {error}"
        ) from error
