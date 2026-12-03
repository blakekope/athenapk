# Utility to convert conservative to primitive variables from phdf output
import numpy as np


def cons_to_prim_euler(cons_density, cons_momentum_density_1, cons_momentum_density_2,
                       cons_momentum_density_3, cons_total_energy_density, gamma):
    """Convert conservative to primitive variables for Euler equations."""
    rho = cons_density
    mom1 = cons_momentum_density_1
    mom2 = cons_momentum_density_2
    mom3 = cons_momentum_density_3
    E_total = cons_total_energy_density

    v1 = mom1 / rho
    v2 = mom2 / rho
    v3 = mom3 / rho

    v_sq = v1**2 + v2**2 + v3**2
    e = E_total / rho - 0.5 * v_sq
    P = (gamma - 1.0) * rho * e

    return rho, v1, v2, v3, P
