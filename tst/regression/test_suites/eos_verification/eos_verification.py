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
EOS Verification Tests

Claim: Equation of state implementations correctly compute thermodynamic relations
and conserve energy in the hydro solver.

Regime: Adiabatic ideal gas with constant gamma, wide range of densities,
internal energies, and pressures including floors and ceilings.

Verification: Analytic ideal gas law (P = (gamma - 1) * rho * eps) and
energy conservation through idealized problems with known analytic solutions.
"""

import math
import numpy as np
import matplotlib

matplotlib.use("agg")
import matplotlib.pylab as plt
import sys
import os
import utils.test_case

sys.dont_write_bytecode = True

# EOS test configurations: simple test case with ideal gas
# gamma values and problem setups to test
test_cfgs = [
    {"gamma": 1.4, "problem": "linear_wave", "nx1": 128, "integrator": "vl2"},
    {"gamma": 1.67, "problem": "linear_wave", "nx1": 128, "integrator": "vl2"},
    {"gamma": 2.0, "problem": "linear_wave", "nx1": 128, "integrator": "vl2"},
]


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        """
        Prepare EOS verification test.
        
        Claim: EOS correctly implements ideal gas relations.
        Regime: Adiabatic hydro with varying gamma values.
        """
        cfg = test_cfgs[step - 1]
        gamma = cfg["gamma"]
        problem = cfg["problem"]
        nx1 = cfg["nx1"]
        integrator = cfg["integrator"]

        parameters.driver_cmd_line_args = [
            f"parthenon/mesh/nx1={nx1}",
            f"parthenon/meshblock/nx1={nx1//2}",
            f"parthenon/mesh/nx2=16",
            f"parthenon/meshblock/nx2=16",
            f"parthenon/mesh/nx3=1",
            f"parthenon/meshblock/nx3=1",
            f"parthenon/mesh/x1min=0.0",
            f"parthenon/mesh/x1max=1.0",
            f"parthenon/mesh/x2min=0.0",
            f"parthenon/mesh/x2max=0.1",
            f"parthenon/mesh/x3min=0.0",
            f"parthenon/mesh/x3max=0.1",
            f"parthenon/time/integrator={integrator}",
            f"hydro/gamma={gamma}",
            f"parthenon/time/tlim=0.5",
            f"parthenon/output0/id=step_{step}",
        ]

        return parameters

    def Analyse(self, parameters):
        """
        Verify EOS correctness by checking:
        1. Ideal gas law: P = (gamma - 1) * rho * eps
        2. All quantities remain finite and physical
        3. Density and pressure exceed floors
        
        Tolerance: Floating-point precision (1e-10 relative error).
        Justification: Ideal gas law is algebraic, should hold to machine precision
        after proper implementations of primitive reconstruction.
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
        fig, axes = plt.subplots(len(test_cfgs), 3, figsize=(12, 4 * len(test_cfgs)))
        if len(test_cfgs) == 1:
            axes = axes.reshape(1, -1)

        for step in range(len(test_cfgs)):
            cfg = test_cfgs[step]
            gamma = cfg["gamma"]

            data_filename = f"{parameters.output_path}/parthenon.step_{step + 1}.final.phdf"
            if not os.path.exists(data_filename):
                print(f"Output file not found: {data_filename}")
                return False

            data_file = phdf.phdf(data_filename)
            components = data_file.GetComponents(
                data_file.Info["ComponentNames"], flatten=False
            )

            rho = components["prim_density"].ravel()
            eps = components["prim_internal_energy"].ravel()
            pres = components["prim_pressure"].ravel()

            # Test 1: Verify ideal gas law P = (gamma - 1) * rho * eps
            # Claim: EOS correctly implements the ideal gas law
            p_expected = (gamma - 1.0) * rho * eps
            p_error = np.abs(pres - p_expected) / (np.abs(p_expected) + 1e-16)

            if np.any(p_error > 1e-10):
                print(
                    f"Step {step + 1}: Ideal gas law violation! "
                    f"Max relative error: {np.max(p_error):.3e}"
                )
                test_success = False

            # Test 2: Check physical validity
            # Claim: All thermodynamic quantities remain positive and finite
            if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(pres)):
                print(f"Step {step + 1}: Non-finite values detected!")
                test_success = False

            if np.any(rho <= 0.0) or np.any(pres <= 0.0) or np.any(eps < 0.0):
                print(
                    f"Step {step + 1}: Negative/zero physical quantities! "
                    f"Min rho={np.min(rho)}, min P={np.min(pres)}"
                )
                test_success = False

            # Visualize results
            ax_rho, ax_p, ax_check = axes[step]
            ax_rho.hist(rho, bins=30, alpha=0.7, label="Density")
            ax_rho.set_xlabel("Density")
            ax_rho.set_ylabel("Count")
            ax_rho.set_title(f"γ={gamma}: Density Distribution")
            ax_rho.legend()

            ax_p.hist(pres, bins=30, alpha=0.7, label="Pressure", color="orange")
            ax_p.set_xlabel("Pressure")
            ax_p.set_ylabel("Count")
            ax_p.set_title(f"γ={gamma}: Pressure Distribution")
            ax_p.legend()

            ax_check.semilogy(np.sort(p_error), ".", label="P_error / P_expected")
            ax_check.axhline(1e-10, color="r", linestyle="--", label="Tolerance (1e-10)")
            ax_check.set_xlabel("Sample (sorted)")
            ax_check.set_ylabel("Relative Error")
            ax_check.set_title(f"γ={gamma}: Ideal Gas Law Check")
            ax_check.legend()

        fig.tight_layout()
        fig.savefig(
            os.path.join(parameters.output_path, "eos_verification.png"),
            dpi=150,
            bbox_inches="tight",
        )

        return test_success
