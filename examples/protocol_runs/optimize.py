"""Iterative optimizers for the readout-SNR sweep.

Two strategies maximize a black-box ``objective(**params) -> float`` whose evaluation runs a full
qutip dynamics (so it is *not* autodifferentiable):

- :func:`coordinate_ascent` — repeat 1-D grid ``argmax`` over each parameter, fixing the running
  best, cycling all parameters until the optimum stops moving (``tol``) or ``max_iters`` is hit.
- :func:`torch_finite_diff` — Adam gradient *ascent* on numerically estimated (finite-difference)
  gradients, for when a continuous optimizer is preferred. ``torch`` is imported lazily.

Both return a ``history`` of the per-iteration optimum so convergence can be plotted.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Objective = Callable[..., float]
Grids = dict[str, np.ndarray]


def coordinate_ascent(objective: Objective, grids: Grids,
                      x0: dict[str, float] | None = None, max_iters: int = 10,
                      tol: float = 1e-4) -> dict:
    """Maximize ``objective`` by cyclic 1-D grid search. Each cycle sweeps every parameter's grid
    holding the others at the running best and keeps the ``argmax``. Stops when a full cycle leaves
    the objective value unchanged within ``tol`` or after ``max_iters`` cycles.

    Returns ``{optimum, history, converged, iterations}`` where ``history`` is one
    ``{**params, "_value": float}`` per cycle.
    """
    names = list(grids)
    current = {n: (x0[n] if x0 and n in x0 else float(grids[n][len(grids[n]) // 2]))
               for n in names}
    history: list[dict[str, float]] = []
    prev_value: float | None = None
    converged = False
    for _ in range(max_iters):
        for n in names:
            vals = np.asarray(grids[n], dtype=float)
            scores = np.array([objective(**{**current, n: float(v)}) for v in vals])
            current[n] = float(vals[int(np.argmax(scores))])
        value = objective(**current)
        history.append({**current, "_value": value})
        if prev_value is not None and abs(value - prev_value) <= tol:
            converged = True
            break
        prev_value = value
    return {"optimum": dict(current), "history": history, "converged": converged,
            "iterations": len(history)}


def torch_finite_diff(objective: Objective, x0: dict[str, float],
                      bounds: dict[str, tuple[float, float]],
                      steps: dict[str, float] | None = None, lr: float = 0.2,
                      max_iters: int = 50, tol: float = 1e-4) -> dict:
    """Adam gradient ascent on finite-difference gradients of ``objective``. ``bounds`` clamps each
    parameter; ``steps`` sets the per-parameter finite-difference increment (default 1% of range).
    Returns the same shape as :func:`coordinate_ascent`.
    """
    import torch

    names = list(x0)
    if steps is None:
        steps = {n: 0.01 * (bounds[n][1] - bounds[n][0]) for n in names}
    lo = np.array([bounds[n][0] for n in names])
    hi = np.array([bounds[n][1] for n in names])
    eps = np.array([steps[n] for n in names])

    def unpack(vec: np.ndarray) -> dict[str, float]:
        return {n: float(vec[i]) for i, n in enumerate(names)}

    def fd_gradient(vec: np.ndarray) -> np.ndarray:
        grad = np.zeros_like(vec)
        for i in range(vec.size):
            up, dn = vec.copy(), vec.copy()
            up[i] += eps[i]
            dn[i] -= eps[i]
            grad[i] = (objective(**unpack(up)) - objective(**unpack(dn))) / (2 * eps[i])
        return grad

    x = torch.tensor([x0[n] for n in names], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([x], lr=lr)
    history: list[dict[str, float]] = []
    prev_value: float | None = None
    converged = False
    for _ in range(max_iters):
        vec = x.detach().numpy()
        value = objective(**unpack(vec))
        history.append({**unpack(vec), "_value": value})
        if prev_value is not None and abs(value - prev_value) <= tol:
            converged = True
            break
        prev_value = value
        opt.zero_grad()
        x.grad = torch.tensor(-fd_gradient(vec))  # ascend -> minimize the negated objective
        opt.step()
        with torch.no_grad():
            x.clamp_(torch.tensor(lo), torch.tensor(hi))
    optimum = unpack(x.detach().numpy())
    return {"optimum": optimum, "history": history, "converged": converged,
            "iterations": len(history)}
