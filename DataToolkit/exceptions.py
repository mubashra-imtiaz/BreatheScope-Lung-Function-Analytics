
class DataToolkitError(Exception):
    pass


class DataReadError(DataToolkitError):
    pass


class DataValidationError(DataToolkitError):
    pass


class DataMergeError(DataToolkitError):
    pass


class DataCleaningError(DataToolkitError):
    pass
