import torch
import numpy as np

def cross_entropy(logits, targets):
    logits = np.array(logits)
    w = logits - logits.max(axis=1, keepdims=True)
    w = np.exp(w) / np.exp(w).sum(axis=1, keepdims=True)
    Y = np.eye(logits.shape[1])[targets]
    return torch.tensor((-Y * np.log(w)).sum(axis=1).mean(),dtype=torch.float32)
