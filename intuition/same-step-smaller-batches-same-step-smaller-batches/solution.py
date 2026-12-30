def big_batch_slope(batch_slopes, batch_sizes):
    # batch_slopes: each small batch's AVERAGE slope over its photos
    # batch_sizes: how many photos were in each small batch
    # return the slope one big batch of all those photos would give
    import numpy as np
    return (np.array(batch_slopes) * np.array(batch_sizes)).sum() / np.array(batch_sizes).sum()