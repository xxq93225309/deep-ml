import numpy as np

def adamw_update(w, g, m, v, t, lr, beta1, beta2, epsilon, weight_decay):
  m = beta1 * m + (1 - beta1) * g
  v = beta2 * v + (1 - beta2) * g**2

  w -= lr * weight_decay * w
  w -= lr * m / (1 - beta1 ** t) / ((
    v / (1 - beta2 ** t)
  )**0.5 + epsilon)

  return w, m, v
