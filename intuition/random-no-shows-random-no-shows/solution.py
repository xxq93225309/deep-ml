import numpy as np
def drop(activations, kept, keep_chance):
    return np.array(activations) * np.array(kept) / keep_chance