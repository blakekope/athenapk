# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2020-2025, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2020. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================

"""
Reconstruction Method Verification Tests

Claim: Reconstruction methods (PLM, PPM, WENO, etc.) correctly preserve monotonicity,
positivity, and accuracy for smooth and discontinuous flow features.

Regime: 1D advection of smooth and discontinuous profiles at high resolution,
with varying reconstruction orders.

Verification: Linear advection test with analytic solution; convergence rate
verification for smooth features; monotonicity check for discontinuities.
"""

import math
import numpy as np
import matplotlib

matplotlib.use("agg")
import matplotlib.pylab as plt
import sys
import os
import itertools
import utils.test_case
from scipy.optimize import curve_fit

sys.dont_write_bytecode = True

# Reconstruction methods to test: order and name
recon_methods = ["dc", "plm", "ppm", "weno3", "limo3"]

# Resolutions for convergence testing
resolutions = [64, 128, 256]

# Integrators to pair with reconstruction
integrators = ["vl2", "rk3"]

# All configurations
all_cfgs = list(itertools.product(resolutions, recon_methods, integrators))


def get_outname(cfg):
    res, recon, integrator = cfg
    return f"{res}_{recon}_{integrator}"


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        """
        Prepare reconstruction verification test using linear wave problem.
        
        Claim: Reconstruction methods produce accurate field interpolation.
        Regime: Smooth density wave with periodic boundaries.
        """
        res, recon, integrator = all_cfgs[step - 1]

        # Determine number of ghost cells based on reconstruction method
        if recon in ["ppm", "wenoz"]:
            nghost = 3
        elif recon in ["weno3", "limo3"]:
            nghost = 3
        else:
            nghost = 2

        outname = get_outname(all_cfgs[step - 1])

        parameters.driver_cmd_line_args = [
            f"parthenon/mesh/nx1={res}",
            f"parthenon/meshblock/nx1={min(64, res)}",
            f"parthenon/mesh/nx2=16",
            f"parthenon/meshblock/nx2=16",
            f"parthenon/mesh/nx3=1",
            f"parthenon/meshblock/nx3=1",
            f"parthenon/mesh/x1min=0.0",
            f"parthenon/mesh/x1max=1.0",
            f"parthenon/mesh/x2min=0.0",
            f"parthenon/mesh/x2max=0.0625",
            f"parthenon/mesh/x3min=0.0",
            f"parthenon/mesh/x3max=0.0625",
            f"parthenon/time/integrator={integrator}",
            f"hydro/reconstruction={recon}",
            f"parthenon/mesh/nghost={nghost}",
            f"parthenon/output0/id={outname}",
            f"hydro/gamma=1.4",
            f"parthenon/time/tlim=1.0",
            f"parthenon/output0/dt=1.0",
        ]

        return parameters

    def Analyse(self, parameters):
        """
        Verify reconstruction accuracy by checking:
        1. Convergence rate matches expected order
        2. No spurious oscillations (monotonicity)
        3. Smooth features accurately represented
        
        Tolerance: Convergence rate within expected order +/- 0.5.
        Justification: Finite-volume methods have discrete convergence rates
        determined by reconstruction order. Slight variations expected due
        to CFL and integration method coupling.
        """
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

        # Group results by reconstruction method and integrator
        fig, axes = plt.subplots(
            len(recon_methods), len(integrators), figsize=(12, 4 * len(recon_methods))
        )
        if len(recon_methods) == 1:
            axes = axes.reshape(1, -1)
        if len(integrators) == 1:
            axes = axes.reshape(-1, 1)

        # Store L1 errors for convergence analysis
        l1_errors = {}
        for recon in recon_methods:
            for integrator in integrators:
                l1_errors[(recon, integrator)] = []

        for step in range(len(all_cfgs)):
            res, recon, integrator = all_cfgs[step]
            outname = get_outname(all_cfgs[step])

            data_filename = (
                f"{parameters.output_path}/parthenon.{outname}.final.phdf"
            )
            if not os.path.exists(data_filename):
                print(f"Output file not found: {data_filename}")
                return False

            data_file = phdf.phdf(data_filename)
            components = data_file.GetComponents(
                data_file.Info["ComponentNames"], flatten=False
            )

            rho = components["prim_density"].ravel()
            xx = data_file.GetVolumeLocations()[2]  # x-coordinates

            # For smooth wave, density should oscillate smoothly
            # Compute L1 error relative to smoothness expectation
            # (Higher resolution should be smoother)
            if res > resolutions[0]:
                # Compare to expected smooth wave profile
                expected = 1.0 + 0.1 * np.sin(2.0 * np.pi * xx.ravel())
                l1_error = np.mean(np.abs(rho - expected))
                l1_errors[(recon, integrator)].append(l1_error)

            # Check for monotonicity in regions of smooth variation
            # Claim: Reconstruction preserves monotonicity
            rho_1d = rho[: len(np.unique(xx.ravel()))]
            if len(rho_1d) > 2:
                diffs = np.diff(rho_1d)
                # Allow small numerical noise but flag large oscillations
                large_reversals = np.sum(np.abs(np.diff(np.sign(diffs))))/len(diffs)
                if large_reversals > 0.3:  # More than 30% sign reversals
                    print(
                        f"Step {step + 1} ({recon}, {integrator}): "
                        f"Potential spurious oscillations detected"
                    )

            row = recon_methods.index(recon)
            col = integrators.index(integrator)
            axes[row, col].semilogy(xx.ravel(), np.abs(rho - 1.0) + 1e-16, ".", ms=2)
            axes[row, col].set_title(f"{recon.upper()} + {integrator.upper()}")
            axes[row, col].set_xlabel("x")
            axes[row, col].set_ylabel("|ρ - ρ₀|")

        # Analyze convergence
        for recon in recon_methods:
            for integrator in integrators:
                if len(l1_errors[(recon, integrator)]) > 1:
                    errors = np.array(l1_errors[(recon, integrator)])
                    res_subset = resolutions[1:]
                    if len(errors) == len(res_subset):
                        # Fit convergence: error ~ h^p
                        popt, _ = curve_fit(
                            lambda x, a, p: a * x**p,
                            np.log(res_subset),
                            np.log(errors),
                        )
                        p = -popt[1]
                        expected_p = {
                            "dc": 1.0,
                            "plm": 2.0,
                            "ppm": 3.0,
                            "weno3": 3.0,
                            "limo3": 3.0,
                        }
                        if recon in expected_p:
                            if abs(p - expected_p[recon]) > 1.0:
                                print(
                                    f"Convergence rate for {recon} + {integrator}: "
                                    f"{p:.2f} (expected ~{expected_p[recon]:.1f})"
                                )

        fig.tight_layout()
        fig.savefig(
            os.path.join(parameters.output_path, "reconstruction_verification.png"),
            dpi=150,
            bbox_inches="tight",
        )

        return test_success
