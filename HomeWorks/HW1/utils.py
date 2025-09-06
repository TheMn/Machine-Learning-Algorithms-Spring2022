import numpy as np

def mean_normalize(X_train, X_test):
    """Normalizes the features using mean normalization.

    This function computes the mean and the range (max - min) of the training
    data and uses these values to normalize both the training and test data.

    Args:
        X_train: A numpy array representing the training data.
        X_test: A numpy array representing the test data.

    Returns:
        A tuple containing the normalized training and test data.
    """
    mean = np.mean(X_train, axis=0)
    norm = np.max(X_train, axis=0) - np.min(X_train, axis=0)
    return (X_train - mean)/norm, (X_test - mean)/norm