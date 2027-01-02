# --- cell 1 ---
import numpy as np

def optimizer_step(param, grad, state, lr):
    beta1=0.9
    beta2=0.999
    epsilon=1e-8
   
    try:
        m, v, t = state['m'], state['v'], state['t']
    except:
        m = 0
        v = 0
        t = 1

    m = beta1 * m + (1-beta1) * grad
    v = beta2 * v + (1-beta2) * grad**2
    
    m_hat = m/(1 - beta1**t)
    v_hat = v/(1 - beta2**t)
    
    ratio = m_hat / (v_hat**0.5 + epsilon)    
    new_param = param - ratio * lr
    
    state['m'], state['v'], state['t'] = m, v, t + 1
    
    return new_param, state