import numpy as np

def listen(query, keys):
    # query: what "it" is looking for, [animal, place]
    # keys: one row per word, what each word is, [animal, place]
    # return one share per word: how much "it" listens to it
    keys = np.array(keys)
    res = np.exp(keys @ np.array(query))
    return res / res.sum()
