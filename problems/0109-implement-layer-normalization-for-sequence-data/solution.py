import numpy as np

def layer_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    return (X - np.mean(X, axis = -1,keepdims = True)) / (
        np.var(X, axis = -1,keepdims = True) + epsilon
    )**0.5 * gamma + beta