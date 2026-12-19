"""Loss functions."""
import numpy as np


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_with_cross_entropy(logits, target, class_weights=None):
    """Mean cross-entropy of softmax(logits) against integer targets.

    Numerically stable: the row maximum is subtracted before exponentiating
    and log-softmax is computed as z - log(sum(exp(z))), so neither exp()
    overflows nor log(0) appears.

    With ``class_weights`` the loss is sum_i w[y_i] * l_i / sum_i w[y_i]
    (the same normalisation as torch.nn.CrossEntropyLoss(weight=...)).

    Returns (loss, d_logits)."""
    n = logits.shape[0]
    z = logits - logits.max(axis=1, keepdims=True)
    log_sum = np.log(np.exp(z).sum(axis=1, keepdims=True))
    log_p = z - log_sum
    idx = np.arange(n)
    nll = -log_p[idx, target]
    if class_weights is None:
        w = np.ones(n, dtype=logits.dtype)
    else:
        w = np.asarray(class_weights, dtype=logits.dtype)[target]
    norm = w.sum()
    loss = (w * nll).sum() / norm
    d = np.exp(log_p)
    d[idx, target] -= 1.0
    d *= (w / norm)[:, None]
    return loss, d


def l2_regularization(W, reg_strength):
    """reg * ||W||^2 and its gradient 2 * reg * W."""
    loss = reg_strength * np.sum(W * W)
    grad = 2.0 * reg_strength * W
    return loss, grad
