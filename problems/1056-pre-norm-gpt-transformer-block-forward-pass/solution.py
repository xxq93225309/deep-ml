
import numpy as np

def pre_norm_transformer_block(x, params, num_heads):
    def layer_norm(x, gamma, beta):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + 1e-5)
        return gamma * x_norm + beta

    def softmax(x):
        x = np.exp(x - x.max(axis=2, keepdims = True))
        return x / x.sum(axis=2, keepdims = True)

    def MHA(X, num_heads, W_q, W_k, W_v):
        d = X.shape[-1]
        assert d % num_heads == 0
        d_v = int(d // num_heads)
        Q, K, V = X @ W_q, X @ W_k, X @ W_v
        def attention(Q, K, V):
            return softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(d_v)) @ V
        return np.concatenate([
            attention(Q[:,:,h*d_v:(h+1)*d_v], K[:,:,h*d_v:(h+1)*d_v], V[:,:,h*d_v:(h+1)*d_v])
            for h in range(num_heads)
        ],axis = 2)

    def gelu(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi)*(x + 0.044715*x**3)))

    def ffn(X, W1, b1, W2, b2):
        return gelu(X @ W1 + b1) @ W2 + b2
    
    ln1 = layer_norm(x, params['ln1_gamma'], params['ln1_beta'])
    attn = MHA(ln1, num_heads, params['W_q'], params['W_k'], params['W_v']) @ params['W_o'] + x
    ln2 = layer_norm(attn, params['ln2_gamma'], params['ln2_beta'])
    return ffn(ln2, params['W_ff1'], params['b_ff1'], params['W_ff2'], params['b_ff2']) + attn
