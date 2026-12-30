def target(correct, classes, doubt):
    import numpy as np
    res = np.array([doubt / classes for h in range(classes)])
    res[correct] += (1 - doubt)
    return res