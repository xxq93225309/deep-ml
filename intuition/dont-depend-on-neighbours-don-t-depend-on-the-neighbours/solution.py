def normalize(batch):
    # batch: a list of examples, each a list of one layer's outputs
    # return the batch rescaled to a standard size, same shape
    new_batch = []
    import numpy as np
    for row in batch:
        mean, std = np.mean(row), np.std(row)
        new_row = [(r-mean)/std for r in row]
        new_batch.append(new_row)
    return new_batch
