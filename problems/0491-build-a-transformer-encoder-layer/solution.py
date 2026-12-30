import numpy as np

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    
    def layer_norm(x, gamma, beta):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)

        x_norm = (x - mean) / np.sqrt(var + eps)

        return gamma * x_norm + beta

    def softmax(x):
        x = np.exp(x - x.max(axis=2, keepdims = True))
        return x / x.sum(axis=2, keepdims = True)

    d = X.shape[2]
    assert d % num_heads == 0

    Q, K, V = X @ weights['W_q'], X @ weights['W_k'], X @ weights['W_v']
    d_v = int(d // num_heads)
    
    O = np.concatenate([
        softmax(Q[:,:,h*d_v:(h+1)*d_v] 
        @ K[:,:,h*d_v:(h+1)*d_v].transpose(0, 2, 1) 
        / np.sqrt(d_v)) @ V[:,:,h*d_v:(h+1)*d_v] 
        for h in range(num_heads)
    ],axis = 2) @ weights['W_o'] + X

    O = layer_norm(O, weights['gamma1'],weights['beta1'])

    Z = np.maximum(0, O @ weights['W1'] + weights['b1']) @ weights['W2'] + weights['b2'] + O

    Z = layer_norm(Z, weights['gamma2'],weights['beta2'])

    return Z