def clip_gradients_by_global_norm(gradients: list[list[float]], max_norm: float) -> list[list[float]]:
    import numpy as np
    """
    Clip gradients by global norm.
    
    Args:
        gradients: List of gradient arrays
        max_norm: Maximum allowed global norm
    
    Returns:
        List of clipped gradient arrays
    """
    n = sum(sum(i**2 for i in row) for row in gradients)**0.5
    if n <= max_norm: return gradients
    return [[i*max_norm/n for i in row] for row in gradients]
