"""Optimisers and learning-rate schedules."""
import math

import numpy as np


class Optimizer:
    def __init__(self, params, lr):
        # params: dict name -> Param
        self.params = params
        self.lr = lr

    def zero_grad(self):
        for p in self.params.values():
            p.zero_grad()

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """SGD with (classical) momentum:  v <- mu v - lr g ;  w <- w + v."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocity = {k: np.zeros_like(p.value) for k, p in params.items()}

    def step(self):
        for k, p in self.params.items():
            v = self.velocity[k]
            v *= self.momentum
            v -= self.lr * p.grad
            p.value += v


class Adam(Optimizer):
    """Adam with bias correction (Kingma & Ba, 2015)."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params, lr)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = {k: np.zeros_like(p.value) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.value) for k, p in params.items()}
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        c1 = 1.0 - b1 ** self.t
        c2 = 1.0 - b2 ** self.t
        for k, p in self.params.items():
            m, v = self.m[k], self.v[k]
            m *= b1
            m += (1 - b1) * p.grad
            v *= b2
            v += (1 - b2) * p.grad * p.grad
            m_hat = m / c1
            v_hat = v / c2
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class StepLR:
    """Multiply the learning rate by gamma every step_size epochs."""

    def __init__(self, optimizer, step_size, gamma=0.1):
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.step_size, self.gamma = step_size, gamma
        self.epoch = 0

    def step(self):
        self.epoch += 1
        self.opt.lr = self.base_lr * self.gamma ** (self.epoch // self.step_size)
        return self.opt.lr


class CosineLR:
    """Linear warm-up for ``warmup`` epochs, then cosine decay to lr_min."""

    def __init__(self, optimizer, total_epochs, warmup=0, lr_min=0.0):
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.total, self.warmup, self.lr_min = total_epochs, warmup, lr_min
        self.epoch = 0
        if warmup > 0:
            self.opt.lr = self.base_lr / (warmup + 1)

    def lr_at(self, epoch):
        if epoch < self.warmup:
            return self.base_lr * (epoch + 1) / (self.warmup + 1)
        t = (epoch - self.warmup) / max(1, self.total - self.warmup)
        return self.lr_min + 0.5 * (self.base_lr - self.lr_min) * (1 + math.cos(math.pi * min(t, 1.0)))

    def step(self):
        self.epoch += 1
        self.opt.lr = self.lr_at(self.epoch)
        return self.opt.lr
