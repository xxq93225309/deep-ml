import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None) -> tuple:
    """    
    Args:
        Q: Query matrix of shape (seq_len_q, d_k)
        K: Key matrix of shape (seq_len_k, d_k)
        V: Value matrix of shape (seq_len_k, d_v)
        mask: Optional binary mask of shape (seq_len_q, seq_len_k)
    
    """
    def softmax(x, mask = None):
        x = np.exp(x - x.max(axis = 1,keepdims = True))
        if mask is not None: 
            x *= mask
        return x / x.sum(axis=1, keepdims = True)

    d = K.shape[1]
    weights = softmax(Q@K.T/np.sqrt(d), mask)

    return weights @ V, weights 