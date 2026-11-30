# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2022, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# This file was made in part with generative AI.

# Modules
import numpy as np
import matplotlib

matplotlib.use("agg")
import matplotlib.pylab as plt
import sys
import os
import itertools
import utils.test_case
from scipy.optimize import brentq, curve_fit

""" To prevent littering up imported folders with .pyc files or __pycache_ folder"""
sys.dont_write_bytecode = True

HYDRO_GAMMA = 1.4
SOD_PROFILE_TOL = 0.02

method_cfgs = [
    {"nx1": 1024, "integrator": "vl2", "recon": "plm", "riemann": "hllc"},
    {"nx1": 64, "integrator": "rk1", "recon": "dc", "riemann": "hlle"},
    {"nx1": 64, "integrator": "rk1", "recon": "dc", "riemann": "hllc"},
    {"nx1": 64, "integrator": "vl2", "recon": "plm", "riemann": "hlle"},
    {"nx1": 64, "integrator": "vl2", "recon": "plm", "riemann": "hllc"},
    {"nx1": 64, "integrator": "rk3", "recon": "weno3", "riemann": "hlle"},
    {"nx1": 64, "integrator": "rk3", "recon": "weno3", "riemann": "hllc"},
    {"nx1": 64, "integrator": "rk3", "recon": "limo3", "riemann": "hlle"},
    {"nx1": 64, "integrator": "rk3", "recon": "limo3", "riemann": "hllc"},
    {"nx1": 64, "integrator": "rk3", "recon": "ppm", "riemann": "hlle"},
    {"nx1": 64, "integrator": "rk3", "recon": "ppm", "riemann": "hllc"},
    {"nx1": 64, "integrator": "rk3", "recon": "wenoz", "riemann": "hlle"},
    {"nx1": 64, "integrator": "rk3", "recon": "wenoz", "riemann": "hllc"},
]

# Following Toro Sec. 10.8 these are rho_l, u_l, p_l, rho_r, u_r, p_r, x0, and t_end, title
# Test are num 1, 6 and 7 from Table 10.1
init_cond_cfgs = [
    [
        1.0,
        0.75,
        1.0,
        0.125,
        0.0,
        0.1,
        0.5,
        0.2,
        "Sod with right shock,\nright contact,\nleft sonic rarefaction",
    ],
    [1.4, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 2.0, "Isolated stationary\ncontact"],
    [1.4, 0.1, 1.0, 1.0, 0.1, 1.0, 0.5, 2.0, "Slow moving\nisolated contact"],
]

all_cfgs = list(itertools.product(method_cfgs, init_cond_cfgs))


def exact_riemann_profile(x, time, initial_state, gamma):
    """Return the exact ideal-gas Riemann solution sampled at x.

    Claim: The self-similar solution satisfies the Euler equations for the
    piecewise-constant initial state. Regime: one-dimensional, adiabatic ideal
    gas with positive density and pressure. Verification: solve the exact
    pressure matching condition, then evaluate the shock/rarefaction wave
    relations independently of AthenaPK's finite-volume solver.
    """
    rho_l, u_l, p_l, rho_r, u_r, p_r, x0 = initial_state
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)

    def pressure_wave(pressure, density, p0, sound_speed):
        if pressure > p0:
            a = 2.0 / ((gamma + 1.0) * density)
            b = (gamma - 1.0) / (gamma + 1.0) * p0
            return (pressure - p0) * np.sqrt(a / (pressure + b))
        return (
            2.0
            * sound_speed
            / (gamma - 1.0)
            * ((pressure / p0) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)
        )

    def pressure_residual(pressure):
        return (
            pressure_wave(pressure, rho_l, p_l, a_l)
            + pressure_wave(pressure, rho_r, p_r, a_r)
            + u_r
            - u_l
        )

    p_upper = max(p_l, p_r)
    while pressure_residual(p_upper) <= 0.0:
        p_upper *= 2.0
    p_star = brentq(pressure_residual, 0.0, p_upper)
    u_star = 0.5 * (
        u_l
        + u_r
        + pressure_wave(p_star, rho_r, p_r, a_r)
        - pressure_wave(p_star, rho_l, p_l, a_l)
    )

    def star_density(density, p0):
        pressure_ratio = p_star / p0
        if p_star > p0:
            ratio = (gamma - 1.0) / (gamma + 1.0)
            return density * (pressure_ratio + ratio) / (
                ratio * pressure_ratio + 1.0
            )
        return density * pressure_ratio ** (1.0 / gamma)

    xi = (x - x0) / time
    rho = np.empty_like(xi)
    velocity = np.empty_like(xi)
    pressure = np.empty_like(xi)
    left_domain = xi <= u_star
    right_domain = ~left_domain

    rho_star_l = star_density(rho_l, p_l)
    if p_star > p_l:
        shock_speed = u_l - a_l * np.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_star / p_l
            + (gamma - 1.0) / (2.0 * gamma)
        )
        left_initial = left_domain & (xi < shock_speed)
        rho[left_initial], velocity[left_initial], pressure[left_initial] = (
            rho_l,
            u_l,
            p_l,
        )
        left_star = left_domain & ~left_initial
    else:
        sound_star = np.sqrt(gamma * p_star / rho_star_l)
        fan_head = u_l - a_l
        fan_tail = u_star - sound_star
        left_initial = left_domain & (xi < fan_head)
        left_star = left_domain & (xi > fan_tail)
        left_fan = left_domain & ~(left_initial | left_star)
        rho[left_initial], velocity[left_initial], pressure[left_initial] = (
            rho_l,
            u_l,
            p_l,
        )
        fan_sound = (
            2.0 / (gamma + 1.0)
            * (a_l + 0.5 * (gamma - 1.0) * (u_l - xi[left_fan]))
        )
        velocity[left_fan] = (
            2.0 / (gamma + 1.0)
            * (a_l + 0.5 * (gamma - 1.0) * u_l + xi[left_fan])
        )
        rho[left_fan] = rho_l * (fan_sound / a_l) ** (2.0 / (gamma - 1.0))
        pressure[left_fan] = p_l * (fan_sound / a_l) ** (
            2.0 * gamma / (gamma - 1.0)
        )

    rho[left_star], velocity[left_star], pressure[left_star] = (
        rho_star_l,
        u_star,
        p_star,
    )

    rho_star_r = star_density(rho_r, p_r)
    if p_star > p_r:
        shock_speed = u_r + a_r * np.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_star / p_r
            + (gamma - 1.0) / (2.0 * gamma)
        )
        right_initial = right_domain & (xi > shock_speed)
        rho[right_initial], velocity[right_initial], pressure[right_initial] = (
            rho_r,
            u_r,
            p_r,
        )
        right_star = right_domain & ~right_initial
    else:
        sound_star = np.sqrt(gamma * p_star / rho_star_r)
        fan_tail = u_star + sound_star
        fan_head = u_r + a_r
        right_initial = right_domain & (xi > fan_head)
        right_star = right_domain & (xi < fan_tail)
        right_fan = right_domain & ~(right_initial | right_star)
        rho[right_initial], velocity[right_initial], pressure[right_initial] = (
            rho_r,
            u_r,
            p_r,
        )
        fan_sound = (
            2.0 / (gamma + 1.0)
            * (a_r - 0.5 * (gamma - 1.0) * (u_r - xi[right_fan]))
        )
        velocity[right_fan] = (
            2.0 / (gamma + 1.0)
            * (-a_r + 0.5 * (gamma - 1.0) * u_r + xi[right_fan])
        )
        rho[right_fan] = rho_r * (fan_sound / a_r) ** (2.0 / (gamma - 1.0))
        pressure[right_fan] = p_r * (fan_sound / a_r) ** (
            2.0 * gamma / (gamma - 1.0)
        )

    rho[right_star], velocity[right_star], pressure[right_star] = (
        rho_star_r,
        u_star,
        p_star,
    )
    return rho, velocity, pressure


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        method, init_cond = all_cfgs[step - 1]

        nx1 = method["nx1"]
        integrator = method["integrator"]
        recon = method["recon"]
        riemann = method["riemann"]

        rho_l = init_cond[0]
        u_l = init_cond[1]
        p_l = init_cond[2]
        rho_r = init_cond[3]
        u_r = init_cond[4]
        p_r = init_cond[5]
        x0 = init_cond[6]
        tlim = init_cond[7]

        # ensure that MeshBlock nx1 is <= 128 when using scratch (V100 limit on test system)
        mb_nx1 = nx1 // parameters.num_ranks
        while mb_nx1 > 128:
            mb_nx1 //= 2

        parameters.driver_cmd_line_args = [
            f"parthenon/mesh/nx1={nx1}",
            f"parthenon/meshblock/nx1={mb_nx1}",
            f"parthenon/time/integrator={integrator}",
            f"hydro/reconstruction={recon}",
            "parthenon/mesh/nghost=%d"
            % (3 if (recon == "ppm" or recon == "wenoz") else 2),
            f"hydro/riemann={riemann}",
            f"parthenon/output0/id={step}",
            f"problem/sod/rho_l={rho_l}",
            f"problem/sod/pres_l={p_l}",
            f"problem/sod/u_l={u_l}",
            f"problem/sod/rho_r={rho_r}",
            f"problem/sod/u_r={u_r}",
            f"problem/sod/pres_r={p_r}",
            f"problem/sod/x_discont={x0}",
            f"parthenon/time/tlim={tlim}",
            f"parthenon/output0/dt={tlim}",
        ]

        return parameters

    def Analyse(self, parameters):
        sys.path.insert(
            1,
            parameters.parthenon_path
            + "/scripts/python/packages/parthenon_tools/parthenon_tools",
        )
        try:
            import phdf
        except ModuleNotFoundError:
            print("Couldn't find module to read Parthenon hdf5 files.")
            return False

        test_success = True

        fig, p = plt.subplots(
            3, len(init_cond_cfgs), figsize=(3 * len(init_cond_cfgs), 8.0)
        )

        for step in range(len(all_cfgs)):
            method, init_cond = all_cfgs[step]
            col = init_cond_cfgs.index(init_cond)

            data_filename = f"{parameters.output_path}/parthenon.{step + 1}.final.phdf"
            data_file = phdf.phdf(data_filename)
            # Flatten=true (default) is currently (Sep 24) broken so we manually flatten
            components = data_file.GetComponents(
                data_file.Info["ComponentNames"], flatten=False
            )
            rho = components["prim_density"].ravel()
            vx = components["prim_velocity_1"].ravel()
            pres = components["prim_pressure"].ravel()
            zz, yy, xx = data_file.GetVolumeLocations()
            if step == 1:
                initial = init_cond_cfgs[0]
                exact = exact_riemann_profile(
                    xx.ravel(),
                    data_file.Time,
                    initial[:7],
                    HYDRO_GAMMA,
                )
                for name, actual, expected in zip(
                    ("density", "velocity", "pressure"),
                    (rho, vx, pres),
                    exact,
                ):
                    relative_l1 = np.mean(np.abs(actual - expected)) / np.max(
                        np.abs(expected)
                    )
                    if (
                        not np.all(np.isfinite(actual))
                        or not np.isfinite(relative_l1)
                        or relative_l1 > SOD_PROFILE_TOL
                    ):
                        print(
                            f"Sod {name} relative L1 error {relative_l1:.3e} "
                            f"exceeds {SOD_PROFILE_TOL:.1%}."
                        )
                        test_success = False

            label = (
                f'{method["integrator"].upper()} {method["recon"].upper()} '
                f'{method["riemann"].upper()}'
            )

            lw = 0.75
            p[0, col].plot(xx, rho, label=label, lw=lw)
            p[1, col].plot(xx, vx, label=label, lw=lw)
            p[2, col].plot(xx, pres, label=label, lw=lw)

        p[0, 0].set_ylabel("rho")
        p[1, 0].set_ylabel("vx")
        p[2, 0].set_ylabel("press")

        for i in range(len(init_cond_cfgs)):
            p[-1, i].set_xlabel("x")
            p[0, i].set_title(init_cond_cfgs[i][-1])

        p[0, -1].legend(loc="upper left", bbox_to_anchor=(1, 1))

        fig.savefig(
            os.path.join(parameters.output_path, "shock_tube.png"),
            bbox_inches="tight",
            dpi=300,
        )

        return test_success
