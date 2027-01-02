import numpy as np

def train_gan(mean_real: float, std_real: float, latent_dim: int = 1, 
              hidden_dim: int = 16, learning_rate: float = 0.001, epochs: int = 5000, 
              batch_size: int = 128, seed: int = 42):

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    np.random.seed(seed)

    class Generator:
        def __init__(self, hidden_dim, latent_dim=1):
            self.hidden_dim = hidden_dim
            self.latent_dim = latent_dim
            self.initiate_weights()

        def initiate_weights(self):
            self.W1 = np.random.normal(0, 0.01, 
            (self.latent_dim, self.hidden_dim))
            self.b1 = np.zeros(self.hidden_dim)
            self.W2 = np.random.normal(0, 0.01, (self.hidden_dim, 1))
            self.b2 = np.zeros(1)
            self.clear_cache()

        def clear_cache(self):
            self.grad = {
                'W1':0,
                'b1':0,
                'W2':0,
                'b2':0,
            }
            self.cache = {
                'h1':None,
                'a1':None,
            }

        def generate(self, x):
            self.cache['x'] = x       
            self.cache['h1'] = x @ self.W1 + self.b1
            self.cache['a1'] = np.maximum(0, self.cache['h1'])
            return self.cache['a1'] @ self.W2 + self.b2

        def evaluate(self, d_gen, grad):
            loss_g = - np.log(d_gen).mean()

            x, a1, h1 = self.cache['x'], self.cache['a1'], self.cache['h1']
            dloss_do1 = -1/batch_size/d_gen * grad

            self.grad['b2'] += dloss_do1.sum(axis = 0)
            self.grad['W2'] += a1.T @ dloss_do1
            dloss_dh1 = dloss_do1 @ self.W2.T * (h1 > 0)
            self.grad['b1'] += dloss_dh1.sum(axis = 0)
            self.grad['W1'] += x.T @ dloss_dh1
            
            return loss_g

        def update(self, lr):
            self.W1 -= lr * self.grad['W1']
            self.b1 -= lr * self.grad['b1']
            self.W2 -= lr * self.grad['W2']
            self.b2 -= lr * self.grad['b2']

    class Discriminator(Generator):
        def __init__(self, hidden_dim):
            self.hidden_dim = hidden_dim
            self.latent_dim = 1
            self.initiate_weights()

        def generate(self, x):
            o1 = super().generate(x)
            res = sigmoid(o1)
            return res

        def evaluate(self, x, label):
            gen_x = self.generate(x)

            loss_d = -np.log(
                label * gen_x + (1-label) * (1-gen_x)
            ).mean()

            dloss_do1 = (gen_x - label) / len(x)

            a1, h1 = self.cache['a1'], self.cache['h1']
    
            self.grad['b2'] += dloss_do1.sum(axis = 0)
            self.grad['W2'] += a1.T @ dloss_do1
            dloss_dh1 = dloss_do1 @ self.W2.T * (h1 > 0)
            self.grad['b1'] += dloss_dh1.sum(axis = 0)
            self.grad['W1'] += x.T @ dloss_dh1
            
            return loss_d
        
    # training             
    gen = Generator(hidden_dim, latent_dim)
    dis = Discriminator(hidden_dim)

    for e in range(epochs):
        gen.clear_cache()
        dis.clear_cache()
        x_real = np.random.normal(mean_real, std_real, (batch_size, 1))
        z = np.random.normal(0, 1, (batch_size, latent_dim))
        x_gen = gen.generate(z)

        loss_d = dis.evaluate(x_real, 1) + dis.evaluate(x_gen, 0)
        dis.update(learning_rate)

        z = np.random.normal(0, 1, (batch_size, latent_dim))
        x_gen = gen.generate(z)
        d_gen = dis.generate(x_gen)

        h1 = dis.cache['h1']
        grad = (
            d_gen * (1 - d_gen) * dis.W2.T
            * (h1 > 0)
        ) @ dis.W1.T
        loss_g = gen.evaluate(d_gen, grad)
        gen.update(learning_rate)

    def gen_forward(z):
        return gen.generate(z), gen.cache['a1'], gen.cache['h1']

    return gen_forward
