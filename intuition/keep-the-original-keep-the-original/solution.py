def block(signal, layer_weight):
    import numpy as np
    # signal: a list of numbers coming into the block
    # layer_weight: the layer computes change = layer_weight * signal
    # return what this block passes on to the next one
    signal = np.array(signal)
    chg = np.array(layer_weight) * np.array(signal)

    return signal + chg
