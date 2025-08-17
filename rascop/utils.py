""" A set of utility classes and functions used throughout the repository. """

from enum import Enum

import numpy as np


def find_closest(array: np.ndarray, values, return_values: bool = False):
    """Finds indices of the values closest to `values` in a given array."""
    ids = np.searchsorted(array, values, side="left")

    # find indexes where previous index is closer
    arr_values = array[np.minimum(ids, len(array) - 1)]
    prev_values = array[np.maximum(ids - 1, 0)]
    prev_idx_is_less = (ids == len(array)) | (np.fabs(values - prev_values) < np.fabs(values - arr_values))

    if isinstance(ids, np.ndarray):
        ids[prev_idx_is_less] -= 1
    elif prev_idx_is_less:
        ids -= 1

    ids = np.maximum(0, ids)

    if return_values:
        return array[ids]
    else:
        return ids


class ExplicitEnum(str, Enum):
    """
    Enum with more explicit error message for missing values.
    """

    @classmethod
    def _missing_(cls, value):
        raise ValueError(
            f"{value} is not a valid {cls.__name__}, please select one of {list(cls._value2member_map_.keys())}"
        )

    @classmethod
    def has_value(cls, value):
        return value in cls._value2member_map_

    @classmethod
    def list(cls):
        return list(map(lambda c: c.value, cls))
