import numpy as np

def attend(query, keys, values):
    weight = np.exp(np.array(keys) @ np.array(query) / np.sqrt(len(query)))
    weight = weight / weight.sum()

    return weight @ np.array(values)
