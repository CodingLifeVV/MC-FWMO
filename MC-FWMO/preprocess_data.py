
import pandas as pd
import numpy as np

import constants

def read_CSV(path):
    df = pd.read_csv(path)
    matrix = df.to_numpy()
    X, y = matrix[:, :-1], matrix[:, -1]
    return X, y

def list_to_array(*args):
    arrays = [np.array(arg) for arg in args]
    return arrays

def convert_dtype(arr1, arr2):
    """
    Convert the dtype of arr1 to match the dtype of arr2.

    Parameters:
    arr1 (numpy.ndarray): The first array.
    arr2 (numpy.ndarray): The second array.

    Returns:
    numpy.ndarray: The first array with dtype matching arr2.
    """
    if arr1.dtype != arr2.dtype:
        arr1 = arr1.astype(arr2.dtype)
    return arr1