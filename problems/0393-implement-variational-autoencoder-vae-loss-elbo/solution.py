import numpy as np

def vae_loss(x: np.ndarray, x_reconstructed: np.ndarray, mu: np.ndarray, log_var: np.ndarray) -> tuple:
    """
    Compute the VAE loss (negative ELBO).

    Args:
        x: np.ndarray of shape (batch_size, features), original input
        x_reconstructed: np.ndarray of shape (batch_size, features), reconstructed input
        mu: np.ndarray of shape (batch_size, latent_dim), latent mean
        log_var: np.ndarray of shape (batch_size, latent_dim), latent log-variance

    Returns:
        tuple: (total_loss, reconstruction_loss, kl_divergence) as floats
    """
    reconstruction_loss = ((x - x_reconstructed)**2).sum(axis = -1).mean()
    kl_divergence = 0.5 * (mu**2 + np.exp(log_var) - 1 - log_var).sum(axis = -1).mean()

    return (reconstruction_loss + kl_divergence), reconstruction_loss, kl_divergence

