import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return X@W_q, X@W_k, X@W_v

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    def softmax(x):
        x = np.exp(x - x.max(axis = 1,keepdims = True))
        return x / x.sum(axis=1, keepdims = True)

    d = K.shape[1]
    weights = softmax(Q@K.T/np.sqrt(d))
    return weights @ V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    d = int(Q.shape[1] / n_heads)
    return np.concatenate([
        self_attention(Q[:,d * h: d * (h+1)], 
        K[:,d * h: d * (h+1)], 
        V[:,d * h: d * (h+1)], )
        for h in range(n_heads)
    ],axis=1)