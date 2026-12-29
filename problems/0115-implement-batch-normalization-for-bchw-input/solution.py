import numpy as np

def batch_normalization(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray = None,
    running_var: np.ndarray = None,
    momentum: float = 0.1,
    epsilon: float = 1e-5,
    training: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    C = X.shape[1]
    if running_mean is None:
        running_mean = np.zeros((1, C, 1, 1))
    if running_var is None:
        running_var = np.ones((1, C, 1, 1))

    computed_mean = np.mean(X,axis = (0, 2, 3),keepdims = True)
    computed_var = np.var(X,axis = (0, 2, 3),keepdims = True)

    if training:
        X_norm = (X - computed_mean) / (computed_var + epsilon)**0.5
    else:
        X_norm = (X - running_mean) / (running_var + epsilon)**0.5

    running_mean = (1 - momentum) * running_mean + momentum * computed_mean
    running_var = (1 - momentum) * running_var + momentum * computed_var
    X_norm = X_norm * gamma + beta 

    return (X_norm, running_mean, running_var)