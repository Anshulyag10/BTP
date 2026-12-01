"""Independent references. HHW Monte Carlo is not an analytical solution."""
import numpy as np
import torch
from scipy.special import ndtr


def black_scholes_call(x, problem):
    x = np.asarray(x, dtype=float)
    s = x[:, 0]
    tau = problem.maturity-x[:, -1]
    if np.any(s < 0) or np.any(tau < -1e-12):
        raise ValueError("Reference requires S>=0 and t<=T")
    tau = np.maximum(tau, 0)
    discounted = problem.strike*np.exp(-problem.rate*tau)
    out = np.maximum(s-discounted, 0.)
    if problem.volatility == 0:
        return out
    active = (tau > 0) & (s > 0)
    root = problem.volatility*np.sqrt(tau[active])
    d1 = (np.log(s[active]/problem.strike)+(problem.rate+.5*problem.volatility**2)*tau[active])/root
    out[active] = s[active]*ndtr(d1)-discounted[active]*ndtr(d1-root)
    return out


def error_metrics(prediction, reference):
    pred = np.asarray(prediction).reshape(-1)
    ref = np.asarray(reference).reshape(-1)
    if pred.shape != ref.shape or not pred.size or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Metrics require equal nonempty finite arrays")
    diff = pred-ref
    denominator = np.linalg.norm(ref)
    return {"mse": float(np.mean(diff**2)), "mae": float(np.mean(np.abs(diff))),
            "max_absolute_error": float(np.max(np.abs(diff))),
            "relative_l2": float(np.linalg.norm(diff)/denominator) if denominator else None}


def hhw_monte_carlo(points, problem, paths=20000, steps=512, seed=911):
    """Antithetic log-Euler S, full-truncation v, Euler r; trapezoidal discount.

    Standard error uses independent antithetic pair means. It measures sampling
    uncertainty ONLY, not time-discretization bias. Refine steps to assess bias.
    """
    if paths < 4 or paths % 2 or steps < 1:
        raise ValueError("Use an even path count >=4 and steps >=1")
    eigenvalues, vectors = np.linalg.eigh(problem.correlation)
    correlation_root = vectors@np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
    result = []
    for index, (s0, v0, r0, t0) in enumerate(np.asarray(points)):
        if s0 < 0 or v0 < 0 or not 0 <= t0 <= problem.maturity:
            raise ValueError("Invalid HHW evaluation point")
        tau = problem.maturity-t0
        if tau == 0 or s0 == 0:
            result.append((max(s0-problem.strike, 0.), 0.))
            continue
        dt = tau/steps
        rng = np.random.default_rng(seed+index)
        log_s = np.full(paths, np.log(s0))
        v, r = np.full(paths, v0), np.full(paths, r0)
        integral = np.zeros(paths)
        for _ in range(steps):
            z = rng.standard_normal((paths//2, 3))@correlation_root.T
            dw = np.concatenate((z, -z))*np.sqrt(dt)
            vp = np.maximum(v, 0)
            root = np.sqrt(vp)
            log_s += (r-.5*vp)*dt+root*dw[:, 0]
            v += problem.kappa_v*(problem.theta_v-vp)*dt+problem.sigma_v*root*dw[:, 1]
            next_r = r+problem.kappa_r*(problem.theta_r-r)*dt+problem.sigma_r*dw[:, 2]
            integral += .5*(r+next_r)*dt
            r = next_r
        discounted = np.exp(-integral)*np.maximum(np.exp(log_s)-problem.strike, 0)
        pairs = .5*(discounted[:paths//2]+discounted[paths//2:])
        result.append((float(pairs.mean()), float(pairs.std(ddof=1)/np.sqrt(len(pairs)))))
    return np.array(result)


def autograd_operator(function, x, problem):
    """Independent small-problem diagnostic; not used for model training."""
    xx = torch.as_tensor(x, dtype=torch.float64).detach().requires_grad_(True)
    value = function(xx)
    gradient = torch.autograd.grad(value.sum(), xx, create_graph=True)[0]
    c, drift, diffusion = problem.coefficients(xx)
    output = c*value+(gradient*drift).sum(1)
    for j in range(xx.shape[1]):
        if gradient[:, j].requires_grad:
            hessian_row = torch.autograd.grad(gradient[:, j].sum(), xx, create_graph=True,
                                              retain_graph=True, allow_unused=True)[0]
            if hessian_row is not None:
                output += (diffusion[:, j, :]*hessian_row).sum(1)
    return output.detach()
