import numpy as np

def linear_kernel(x, y):
    """Computes the linear kernel between two vectors.

    Args:
        x: A numpy array representing the first vector.
        y: A numpy array representing the second vector.

    Returns:
        The dot product of x and y.
    """
    return np.dot(x, y)


def polynomial_kernel(x, y, p):
    """Computes the polynomial kernel between two vectors.

    Args:
        x: A numpy array representing the first vector.
        y: A numpy array representing the second vector.
        p: The power of the polynomial.

    Returns:
        The polynomial kernel value.
    """
    return (1 + np.dot(x, y)) ** p


def gaussian_kernel(x, y, sigma):
    """Computes the Gaussian (RBF) kernel between two vectors.

    Args:
        x: A numpy array representing the first vector.
        y: A numpy array representing the second vector.
        sigma: The bandwidth parameter of the kernel.

    Returns:
        The Gaussian kernel value.
    """
    return np.exp(-(np.linalg.norm(x-y)**2) / (2 * (sigma ** 2)))