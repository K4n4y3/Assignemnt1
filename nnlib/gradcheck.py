"""Numerical gradient checking with central differences (float64)."""
import numpy as np

from .layers import Dropout


def rel_error(analytic, numeric, near_zero=1e-8):
    """Elementwise |a - n| / max(|a|, |n|). Entries where both are below
    ``near_zero`` are not 'not close to zero' gradients and are excluded."""
    a, n = np.asarray(analytic, float), np.asarray(numeric, float)
    scale = np.maximum(np.abs(a), np.abs(n))
    mask = scale > near_zero
    if not mask.any():
        return 0.0, 0
    return float(np.max(np.abs(a - n)[mask] / scale[mask])), int(mask.sum())


def numeric_gradient(f, x, delta=1e-5, max_checks=None, rng=None):
    """Central-difference gradient of scalar f() w.r.t. array x (in place).
    If max_checks is set, only that many random coordinates are checked;
    the returned arrays then hold NaN elsewhere."""
    grad = np.full(x.shape, np.nan)
    idxs = list(np.ndindex(x.shape))
    if max_checks is not None and len(idxs) > max_checks:
        rng = rng or np.random.default_rng(0)
        pick = rng.choice(len(idxs), size=max_checks, replace=False)
        idxs = [idxs[i] for i in pick]
    for ix in idxs:
        old = x[ix]
        x[ix] = old + delta
        fp = f()
        x[ix] = old - delta
        fm = f()
        x[ix] = old
        grad[ix] = (fp - fm) / (2 * delta)
    return grad


def check_gradient(f, x, delta=1e-5, tol=1e-5, max_checks=None, rng=None):
    """f(x) -> (loss, analytic_grad). Returns (ok, max_rel_error)."""
    _, analytic = f(x)
    analytic = analytic.copy()
    num = numeric_gradient(lambda: f(x)[0], x, delta, max_checks, rng)
    m = ~np.isnan(num)
    err, _ = rel_error(analytic[m], num[m])
    return err < tol, err


def check_layer_gradient(layer, x, delta=1e-5, tol=1e-5, max_checks=None, seed=0):
    """Checks d(sum(out * R))/dx for a fixed random R."""
    rng = np.random.default_rng(seed)
    R = rng.standard_normal(layer.forward(x.copy()).shape)

    def f(xx):
        out = layer.forward(xx)
        for p in layer.params().values():
            p.zero_grad()
        return float(np.sum(out * R)), layer.backward(R)

    return check_gradient(f, x, delta, tol, max_checks, rng)


def check_layer_param_gradient(layer, x, param_name, delta=1e-5, tol=1e-5, max_checks=None, seed=0):
    rng = np.random.default_rng(seed)
    p = layer.params()[param_name]
    R = rng.standard_normal(layer.forward(x.copy()).shape)

    def f(w):
        p.value = w
        out = layer.forward(x)
        for q in layer.params().values():
            q.zero_grad()
        layer.backward(R)
        return float(np.sum(out * R)), p.grad

    return check_gradient(f, p.value, delta, tol, max_checks, rng)


def freeze_dropout(model, x):
    """Run one forward pass to learn the input shape of every Dropout layer
    and freeze a mask of that shape, so the model becomes deterministic."""
    h = x
    for l in model.layers:
        if isinstance(l, Dropout):
            l.freeze_mask(h.shape, h.dtype)
        h = l.forward(h)


def check_model_gradient(model, X, y, delta=1e-5, tol=1e-5, max_checks=200, seed=0):
    """Checks every parameter of the model. Returns {name: (ok, err, n_nonzero)}.
    Dropout masks must be frozen beforehand (``freeze_dropout``)."""
    rng = np.random.default_rng(seed)
    results = {}
    for name, p in model.params().items():
        def f(w, p=p):
            p.value = w
            loss = model.compute_loss_and_gradients(X, y)
            return loss, p.grad

        _, analytic = f(p.value)
        analytic = analytic.copy()
        num = numeric_gradient(lambda: f(p.value)[0], p.value, delta, max_checks, rng)
        m = ~np.isnan(num)
        err, n_nz = rel_error(analytic[m], num[m])
        results[name] = (err < tol, err, n_nz)
    return results
