import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad variants, which derive gradients from it via autograd. This version uses `grad` only — the objective value `f` is never evaluated.
    m = v = 0
    for i in range(1, num_iterations+1):
        g = grad(x0)
        m = beta1 * m + (1-beta1) * g
        v = beta2 * v + (1-beta2) * g**2
        m_hat = m/(1 - beta1**i)
        v_hat = v/(1 - beta2**i)
        ratio = m_hat / (v_hat**0.5 + epsilon)
#        print(f"\ni: {i}, x0: {x0}, g: {g}, m: {m_hat}, sqrt(v): {v_hat**0.5}, ratio: {ratio}")
        x0 -= ratio * learning_rate
    return x0