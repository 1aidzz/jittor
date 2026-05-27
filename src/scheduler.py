import math


class CosineAnnealingLR:
    """Cosine annealing learning rate scheduler.

    Args:
        optimizer: Jittor optimizer.
        T_max: total number of epochs.
        eta_min: minimum learning rate.
    """

    def __init__(self, optimizer, T_max, eta_min=1e-5):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.lr
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        lr = self.eta_min + (self.base_lr - self.eta_min) * \
             (1 + math.cos(math.pi * self.current_epoch / self.T_max)) / 2
        self.optimizer.lr = lr
        return lr
