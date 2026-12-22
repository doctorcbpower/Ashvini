import numpy as np


def linear_ode_step(y0, forcing, decay, dt):
    """
    Closed-form update of dy/dt = forcing - decay*y over a step of size dt,
    assuming forcing/decay are constant across the step. Vectorised and safe
    for decay == 0 (no supernova/mass-loading term active): rather than
    dividing by decay directly, phi(x) = (1 - exp(-x)) / x is evaluated via
    a Taylor series near x = decay*dt = 0, which is well-defined there.
    """
    x = decay * dt
    exp_term = np.exp(-x)
    small = np.abs(x) < 1e-6
    phi = np.where(
        small,
        dt * (1.0 - x / 2.0 + x * x / 6.0),
        (1.0 - exp_term) / np.where(x == 0, 1.0, decay),
    )
    return y0 * exp_term + forcing * phi


_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def exact_substep(M_a, supply, k, dt):
    """
    Exact solution of dM/dt = S - k M over dt for a constant supply rate S = supply / dt. Returns (M_b, formed,
    offset): the final mass, the mass consumed by the loss term k M (= M_a + supply - M_b exactly), and the
    consumption-weighted mean time of that loss measured from the start (16-point Gauss-Legendre quadrature of
    the exact rate).
    """
    x = k * dt
    A = supply / dt / k
    B = M_a - A
    em1 = np.expm1(-x)
    M_b = A + B * (1.0 + em1)
    formed = A * x - B * em1
    nodes = 0.5 * dt * (_GL_X + 1.0)
    rate = k * (A + B * np.exp(-k * nodes))
    num, den = float(np.sum(_GL_W * nodes * rate)), float(np.sum(_GL_W * rate))
    return M_b, formed, (num / den if den > 0.0 else 0.5 * dt)
