"""Backward-time option PDEs, with coordinates (S,t) or (S,v,r,t)."""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.stats import qmc

VALUE, PDE, S_GAMMA, V_DELTA, R_GAMMA = range(5)


@dataclass(frozen=True)
class BlackScholes:
    strike: float = 1.0
    maturity: float = 1.0
    rate: float = 0.05
    volatility: float = 0.2
    s_max: float = 4.0
    upper_boundary: str = "asymptotic"  # alternative: gamma, as in paper 1

    def __post_init__(self):
        if not (self.strike > 0 and self.maturity > 0 and self.s_max > self.strike
                and self.volatility >= 0):
            raise ValueError("Invalid Black-Scholes parameters/domain")
        if self.upper_boundary not in ("asymptotic", "gamma"):
            raise ValueError("upper_boundary must be asymptotic or gamma")

    @property
    def bounds(self):
        return np.array([[0., self.s_max], [0., self.maturity]])

    def coefficients(self, x):
        n, d = x.shape
        drift = torch.zeros_like(x)
        diffusion = x.new_zeros((n, d, d))
        drift[:, 0] = self.rate * x[:, 0]
        drift[:, 1] = 1.
        diffusion[:, 0, 0] = .5 * self.volatility**2 * x[:, 0]**2
        return -self.rate * x.new_ones(n), drift, diffusion

    def bond(self, x):
        return torch.exp(-self.rate * (self.maturity - x[:, -1]))


@dataclass(frozen=True)
class HestonHullWhite:
    strike: float = 1.0
    maturity: float = 2.0
    kappa_v: float = 2.0
    theta_v: float = 0.14
    sigma_v: float = 0.5
    kappa_r: float = 0.2
    theta_r: float = 0.03
    sigma_r: float = 0.01
    rho_sv: float = -0.6
    rho_sr: float = 0.1
    rho_vr: float = 0.0
    s_max: float = 4.0
    v_max: float = 1.5
    r_min: float = -0.1
    r_max: float = 0.2

    def __post_init__(self):
        if not (self.strike > 0 and self.maturity > 0 and self.s_max > self.strike
                and self.v_max > 0 and self.r_max > self.r_min
                and self.kappa_v > 0 and self.kappa_r > 0
                and self.theta_v >= 0 and self.sigma_v >= 0 and self.sigma_r >= 0):
            raise ValueError("Invalid HHW parameters/domain")
        if np.linalg.eigvalsh(self.correlation).min() < -1e-12:
            raise ValueError("Brownian correlation matrix must be positive semidefinite")

    @property
    def correlation(self):
        return np.array([[1., self.rho_sv, self.rho_sr],
                         [self.rho_sv, 1., self.rho_vr],
                         [self.rho_sr, self.rho_vr, 1.]])

    @property
    def bounds(self):
        return np.array([[0., self.s_max], [0., self.v_max],
                         [self.r_min, self.r_max], [0., self.maturity]])

    def coefficients(self, x):
        s, v, r = x[:, 0], x[:, 1], x[:, 2]
        root_v = torch.sqrt(v.clamp_min(0))
        drift = torch.zeros_like(x)
        drift[:, 0] = r*s
        drift[:, 1] = self.kappa_v*(self.theta_v-v)
        drift[:, 2] = self.kappa_r*(self.theta_r-r)
        drift[:, 3] = 1.
        a = x.new_zeros((len(x), 4, 4))
        a[:, 0, 0] = .5*v*s*s
        a[:, 1, 1] = .5*self.sigma_v**2*v
        a[:, 2, 2] = .5*self.sigma_r**2
        a[:, 0, 1] = a[:, 1, 0] = .5*self.rho_sv*self.sigma_v*v*s
        a[:, 0, 2] = a[:, 2, 0] = .5*self.rho_sr*self.sigma_r*s*root_v
        a[:, 1, 2] = a[:, 2, 1] = .5*self.rho_vr*self.sigma_v*self.sigma_r*root_v
        return -r, drift, a

    def bond(self, x):
        # Exact zero-coupon price for the paper's constant-theta OU short rate.
        tau = self.maturity-x[:, -1]
        b = -torch.expm1(-self.kappa_r*tau)/self.kappa_r
        log_a = ((self.theta_r-self.sigma_r**2/(2*self.kappa_r**2))*(b-tau)
                 - self.sigma_r**2*b*b/(4*self.kappa_r))
        return torch.exp(log_a-b*x[:, 2])


@dataclass(frozen=True)
class SamplingConfig:
    interior: int = 2048
    terminal: int = 512
    boundary: int = 256  # points per boundary face
    pde_weight: float = 1.0
    terminal_weight: float = 8.0
    boundary_weight: float = 2.0
    seed: int = 17

    def __post_init__(self):
        if min(self.interior, self.terminal, self.boundary) < 1:
            raise ValueError("All sample counts must be positive")
        if min(self.pde_weight, self.terminal_weight, self.boundary_weight) <= 0:
            raise ValueError("Constraint weights must be positive")


@dataclass
class Constraints:
    x: torch.Tensor
    kind: torch.Tensor
    target: torch.Tensor  # physical option-price units
    scale: torch.Tensor   # sqrt(group weight / group count)

    def __len__(self):
        return len(self.x)

    def subset(self, idx):
        return Constraints(self.x[idx], self.kind[idx], self.target[idx], self.scale[idx])

    def to(self, device, dtype):
        return Constraints(self.x.to(device=device, dtype=dtype), self.kind.to(device),
                           self.target.to(device=device, dtype=dtype),
                           self.scale.to(device=device, dtype=dtype))


def iter_constraints(problem, config=SamplingConfig(), batch_size=256):
    """Lazy Halton sampling with global group weights, independent of batch size."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    bounds = problem.bounds
    engine = qmc.Halton(len(bounds), scramble=True, seed=config.seed)

    def add(n, kind, weight, face=None, target=None):
        for start in range(0, n, batch_size):
            size = min(n-start, batch_size)
            x = torch.tensor(qmc.scale(engine.random(size), bounds[:, 0], bounds[:, 1]),
                             dtype=torch.float64)
            if face is not None:
                x[:, face[0]] = face[1]
            y = torch.zeros(size, dtype=x.dtype) if target is None else target(x)
            yield Constraints(x, torch.full((size,), kind, dtype=torch.long),
                              y[:, None], torch.full((size, 1), (weight/n)**.5, dtype=x.dtype))

    yield from add(config.interior, PDE, config.pde_weight)
    yield from add(config.terminal, VALUE, config.terminal_weight, (-1, problem.maturity),
        lambda x: (x[:, 0]-problem.strike).clamp_min(0))
    yield from add(config.boundary, VALUE, config.boundary_weight, (0, 0.))
    if isinstance(problem, BlackScholes) and problem.upper_boundary == "gamma":
        yield from add(config.boundary, S_GAMMA, config.boundary_weight, (0, problem.s_max))
    else:
        yield from add(config.boundary, VALUE, config.boundary_weight, (0, problem.s_max),
            lambda x: x[:, 0]-problem.strike*problem.bond(x))
    if isinstance(problem, HestonHullWhite):
        # v=0 is a degenerate PDE boundary, NOT zero future variance.
        yield from add(config.boundary, PDE, config.pde_weight, (1, 0.))
        yield from add(config.boundary, V_DELTA, config.boundary_weight, (1, problem.v_max))
        for rate in (problem.r_min, problem.r_max):
            yield from add(config.boundary, R_GAMMA, config.boundary_weight, (2, rate))


def sample_constraints(problem, config=SamplingConfig()):
    """Materialized training subset. Use iter_constraints for large-data refits."""
    groups = list(iter_constraints(problem, config, batch_size=4096))
    return Constraints(*(torch.cat([getattr(g, key) for g in groups])
                         for key in ("x", "kind", "target", "scale")))
