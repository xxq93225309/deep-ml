import math
import torch
import numpy as np

def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:
    return torch.tensor(
        [[math.sin(pos * 
        np.exp(-np.log(1e4) * (2*i*d_model))) if i%2 == 0
        else math.cos(pos *
        np.exp(-np.log(1e4) * (2*(i-1)*d_model)))
        for i in range(d_model)]
        for pos in range(seq_len)]
    )
