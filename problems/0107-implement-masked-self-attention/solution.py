import numpy as np

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def masked_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray) -> np.ndarray:
    def softmax(x):
        x = x - x.max(axis = 1,keepdims = True)
        return np.exp(x) / np.exp(x).sum(axis=1, keepdims = True)
    d = K.shape[1]
    return softmax(Q@K.T/np.sqrt(d)+mask)@V