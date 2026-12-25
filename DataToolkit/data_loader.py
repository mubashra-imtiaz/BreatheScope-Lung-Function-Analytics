
import pandas as pd

from DataToolkit.logger import logger
from DataToolkit.exceptions import DataReadError, DataMergeError


def load_csv(file_path):

    try:
        data = pd.read_csv(file_path)

        logger.info("CSV file loaded successfully.")

        return data

    except Exception as error:

        logger.error(f"Could not read CSV: {error}")

        raise DataReadError("CSV file could not be read.")


def load_excel(file_path):

    try:
        data = pd.read_excel(file_path)

        logger.info("Excel file loaded successfully.")

        return data

    except Exception as error:

        logger.error(f"Could not read Excel: {error}")

        raise DataReadError("Excel file could not be read.")

def load_xpt(file_path):

    try:
        data = pd.read_sas(file_path, format="xport")

        logger.info("XPT file loaded successfully.")

        return data

    except Exception as error:

        logger.error(f"Could not read XPT: {error}")

        raise DataReadError("XPT file could not be read.")

def load_file(file_path):

    file_path = str(file_path)

    if file_path.endswith(".csv"):
        return load_csv(file_path)

    elif file_path.endswith(".xlsx"):
        return load_excel(file_path)

    elif file_path.endswith(".xpt"):
        return load_xpt(file_path)

    else:
        raise DataReadError("Unsupported file format.")

def merge_data(dataframes):

    try:
        merged_data = dataframes[0]

        for data in dataframes[1:]:
            merged_data = pd.merge(
                merged_data,
                data,
                on="SEQN",
                how="inner"
            )

        logger.info("Datasets merged successfully.")

        return merged_data

    except Exception as error:

        logger.error(f"Could not merge datasets: {error}")

        raise DataMergeError("Datasets could not be merged.")

def export_csv(data, file_path):

    try:
        data.to_csv(file_path, index=False)

        logger.info("CSV file exported successfully.")

    except Exception as error:

        logger.error(f"Could not export CSV: {error}")

        raise DataReadError("CSV file could not be exported.")
