import math

class CosineAnnealingLRScheduler:
    def __init__(self, initial_lr, T_max, min_lr):
        # Initialize initial_lr, T_max, and min_lr
        self.initial_lr = initial_lr
        self.T_max = T_max 
        self.min_lr = min_lr 

    def get_lr(self, epoch):
        epoch = min(epoch,self.T_max)
        return round(self.min_lr + 1/2 * (self.initial_lr - self.min_lr)*(
            1 + math.cos(math.pi * epoch / self.T_max)
        ),4)
