"""Actionable exceptions raised while indexing an offline nuScenes release."""


class NuScenesIndexError(ValueError):
    """Base error for malformed or unsafe nuScenes inputs."""


class MissingTableError(NuScenesIndexError):
    """A required nuScenes JSON table is absent."""


class DatasetFileError(NuScenesIndexError):
    """A referenced dataset file is missing or outside the configured root."""


class CalibrationError(NuScenesIndexError):
    """Camera calibration cannot safely be used for projection."""


class SplitLeakageError(NuScenesIndexError):
    """A split manifest assigns a scene or sample to more than one split."""


class UnsupportedVersionError(NuScenesIndexError):
    """The index only supports the explicitly validated nuScenes release."""
