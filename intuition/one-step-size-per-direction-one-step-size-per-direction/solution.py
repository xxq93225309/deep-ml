import numpy as np
def steps(slopes_seen, step_size):
    slopes = np.asarray(slopes_seen)

    current_grad = slopes[:, -1]
    accumulated_grad = np.abs(np.mean(slopes, axis=1))
    root_mean_squared = np.mean(slopes**2, axis=1)**0.5
    print(accumulated_grad, root_mean_squared)

    return - step_size * np.sign(current_grad) * (accumulated_grad / root_mean_squared)
