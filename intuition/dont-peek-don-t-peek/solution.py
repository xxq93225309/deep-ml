import numpy as np

def listen(query, keys, position):
    pos = np.concatenate([np.ones(position + 1),np.zeros(len(keys) - position - 1)])

    w = np.exp(np.array(keys) @ np.array(query)) * pos

    return w / w.sum()