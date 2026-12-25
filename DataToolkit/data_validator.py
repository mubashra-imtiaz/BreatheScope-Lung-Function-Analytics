

from DataToolkit.logger import logger

from DataToolkit.exceptions import DataValidationError

from DataToolkit.config import (
    COLUMN_MAPPING,
    BASIC_MODEL_COLUMNS,
    SMOKING_MODEL_COLUMNS,
    QUALITY_COLUMNS
)


def validate_columns(data, required_columns):

    missing_columns = []

    for column in required_columns:

        if column not in data.columns:
            missing_columns.append(column)

    if missing_columns:

        logger.error(f"Missing columns: {missing_columns}")

        raise DataValidationError(
            f"Required columns are missing: {missing_columns}"
        )

    logger.info("Column validation successful.")

    return True


def validate_cleaning_columns(data):

    required_columns = list(COLUMN_MAPPING.values())

    return validate_columns(data, required_columns)


def validate_model_columns(data):

    required_columns = list(dict.fromkeys(
        BASIC_MODEL_COLUMNS
        + SMOKING_MODEL_COLUMNS
        + QUALITY_COLUMNS
        + ["smoking_group"]
    ))

    return validate_columns(data, required_columns)
