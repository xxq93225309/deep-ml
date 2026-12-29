def step(grad, lr):
    import numpy as np
    # grad: this batch's gradient, [for w1, for w2] (a numpy array); it points uphill. Ordinary ones are 2.5 to 5 long
    # lr: the learning rate, 0.1
    # return the update to add to the weights, [change to w1, change to w2]
    m = np.max(np.abs(grad))
    if m > 5:
        multiplier = 5 / m
    else:
        multiplier = 1
    return - lr * grad * multiplier

