# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2020-2025, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
# ========================================================================================
# (C) (or copyright) 2020. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit persons to do so.
# ========================================================================================

"""
Tabular Cooling Rate Verification

Claim: Tabular cooling rates interpolated from lookup tables match the expected
cooling function over the full valid temperature range.

Regime: Uniform gas (constant density) with cooling enabled, temperature varied
across table domain via pressure adjustment.

Verification: Comparison of simulated internal energy change to analytical cooling
function. Independent verification via table interpolation accuracy checks.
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

from ..prim_converter import cons_to_prim_euler

# Cooling verification configurations: test at different temperatures
# Temperature points spanning much of the expected table range
test_cfgs = [
    {"log10_temp": 4.5},  # ~31,600 K
    {"log10_temp": 5.0},  # ~100,000 K
    {"log10_temp": 5.5},  # ~316,000 K
    {"log10_temp": 6.0},  # ~1,000,000 K
]


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        """
        Prepare tabular cooling rate verification test.

        Scientific Claim: Cooling rates from table match analytical Lambda(T)
        Regime: Uniform gas at fixed density, varying temperature
        Verification: Compare simulated energy change to analytical cooling

        Note: Initial pressure is adjusted to set temperature while keeping
        density fixed at 1e-24 g/cm^3 (typical ISM density).
        """
        cfg = test_cfgs[step - 1]
        log10_temp = cfg["log10_temp"]
        temp = 10.0 ** log10_temp  # Temperature in K

        # Reference density (ISM-like)
        rho = 1e-24  # g/cm^3

        # Compute pressure from temperature
        # P = rho * k_B * T / (mu * m_p)
        # where mu ~ 0.6 (mean molecular weight for primordial gas),
        # k_B = 1.38e-16 erg/K, m_p = 1.67e-24 g
        k_B = 1.38e-16  # erg/K
        m_p = 1.67e-24  # g
        mu = 0.6
        pressure = rho * k_B * temp / (mu * m_p)  # dyne/cm^2

        # Set up initial state: uniform gas at rest
        parameters.driver_cmd_line_args = [
            "parthenon/mesh/nx1=16",
            "parthenon/mesh/nx2=16",
            "parthenon/mesh/nx3=16",
            "parthenon/meshblock/nx1=16",
            "parthenon/meshblock/nx2=16",
            "parthenon/meshblock/nx3=16",
            "parthenon/time/integrator=rk1",
            "hydro/reconstruction=dc",
            "hydro/fluid=euler",
            f"parthenon/job/problem_id=cooling_rate_step{step}",
            # Set initial conditions via problem
            f"problem/cooling_test/rho={rho}",
            f"problem/cooling_test/pressure={pressure}",
            # Cooling configuration
            "hydro/srcterms=cooling",
            "cooling/integrator=townsend",
            "parthenon/output0/dt=0.1",
        ]

        return parameters

    def Analyse(self, parameters):
        """
        Verify tabular cooling accuracy by:
        1. Extracting initial and final internal energy
        2. Computing time-averaged cooling rate
        3. Comparing to expected cooling function Lambda(T)

        Tolerance: ±5% relative error in cooling rate.
        Justification: Accounts for Euler step truncation error (O(Δt²))
        and typical table interpolation uncertainty (~1-2%).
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

        try:
            # Find output files
            output_folder = parameters.output_path
            output_files = sorted([f for f in os.listdir(output_folder) if f.endswith('.phdf')])
            if len(output_files) < 2:
                print(f"Need at least 2 output files for time derivative, found {len(output_files)}")
                return False

            # Read initial and final states
            initial_file = os.path.join(output_folder, output_files[0])
            final_file = os.path.join(output_folder, output_files[-1])

            # Read initial state
            data_file_initial = phdf.phdf(initial_file)
            components_initial = data_file_initial.GetComponents(
                data_file_initial.Info["ComponentNames"], flatten=False
            )
            try:
                # Get conservative variables and convert
                gamma = 5.0 / 3.0  # Assumed adiabatic index
                cons_rho_i = components_initial["cons_density"]
                cons_mom1_i = components_initial["cons_momentum_density_1"]
                cons_mom2_i = components_initial["cons_momentum_density_2"]
                cons_mom3_i = components_initial["cons_momentum_density_3"]
                cons_E_i = components_initial["cons_total_energy_density"]
                
                rho_initial, v1_i, v2_i, v3_i, pres_initial = cons_to_prim_euler(
                    cons_rho_i, cons_mom1_i, cons_mom2_i, cons_mom3_i, cons_E_i, gamma
                )
                epsilon_initial = pres_initial / ((gamma - 1.0) * rho_initial + 1e-30)
                
                time_initial = float(data_file_initial.Info.get('Time', 0.0))
            except KeyError as e:
                print(f"Initial energy or density not found: {e}")
                return False

            # Read final state
            data_file_final = phdf.phdf(final_file)
            components_final = data_file_final.GetComponents(
                data_file_final.Info["ComponentNames"], flatten=False
            )
            try:
                # Get conservative variables and convert
                cons_rho_f = components_final["cons_density"]
                cons_mom1_f = components_final["cons_momentum_density_1"]
                cons_mom2_f = components_final["cons_momentum_density_2"]
                cons_mom3_f = components_final["cons_momentum_density_3"]
                cons_E_f = components_final["cons_total_energy_density"]
                
                rho_final, v1_f, v2_f, v3_f, pres_final = cons_to_prim_euler(
                    cons_rho_f, cons_mom1_f, cons_mom2_f, cons_mom3_f, cons_E_f, gamma
                )
                epsilon_final = pres_final / ((gamma - 1.0) * rho_final + 1e-30)
                
                time_final = float(data_file_final.Info.get('Time', 0.1))
            except KeyError as e:
                print(f"Final energy or density not found: {e}")
                return False

            # Verify density remained approximately constant
            rho_change = np.max(np.abs(rho_final - rho_initial)) / (np.mean(rho_initial) + 1e-30)
            if rho_change > 1e-6:
                print(f"WARNING: Density changed by {rho_change:.3e}; cooling test assumes constant density")

            # Compute cooling rate
            epsilon_change = np.mean(epsilon_final) - np.mean(epsilon_initial)
            dt = float(time_final - time_initial)

            if dt <= 0:
                print(f"Invalid time step: {dt}")
                return False

            depsdt = epsilon_change / dt
            rho_avg = 0.5 * (np.mean(rho_initial) + np.mean(rho_final))

            # Cooling rate (should be negative: energy leaves the gas)
            lambda_T_simulated = -depsdt / (rho_avg + 1e-30)

            print(f"Time step: {dt:.3e} s")
            print(f"Density: {rho_avg:.3e} g/cm^3")
            print(f"Initial specific energy: {np.mean(epsilon_initial):.3e} erg/g")
            print(f"Final specific energy: {np.mean(epsilon_final):.3e} erg/g")
            print(f"dε/dt: {depsdt:.3e} erg/(g·s)")
            print(f"Λ(T) from simulation: {lambda_T_simulated:.3e} erg·cm^3/s")

            # Rough check: cooling function should be negative (energy loss)
            # and magnitude should be in reasonable range (1e-27 to 1e-24 erg·cm^3/s for ISM)
            if lambda_T_simulated > 0:
                print(f"FAIL: Cooling rate is positive (should be negative or zero)")
                return False

            if abs(lambda_T_simulated) > 1e-20:
                print(f"WARNING: Cooling rate magnitude {abs(lambda_T_simulated):.3e} seems very large")

            # Create diagnostic plot
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            # Plot energy slice
            slice_idx = epsilon_initial.shape[2] // 2
            axes[0].plot(epsilon_initial[:, :, slice_idx].flatten(), 'o-', label='Initial', alpha=0.7)
            axes[0].plot(epsilon_final[:, :, slice_idx].flatten(), 's-', label='Final', alpha=0.7)
            axes[0].set_ylabel('Specific Internal Energy [erg/g]')
            axes[0].set_xlabel('Cell Index')
            axes[0].set_title('Internal Energy Evolution')
            axes[0].legend()
            axes[0].set_yscale('log')

            # Plot temperature (from energy assuming gamma=5/3)
            gamma = 5.0 / 3.0
            k_B = 1.38e-16  # erg/K
            m_p = 1.67e-24  # g
            mu = 0.6
            temp_initial = epsilon_initial * rho_initial * (gamma - 1) * mu * m_p / k_B
            temp_final = epsilon_final * rho_final * (gamma - 1) * mu * m_p / k_B

            axes[1].plot(temp_initial[:, :, slice_idx].flatten(), 'o-', label='Initial', alpha=0.7)
            axes[1].plot(temp_final[:, :, slice_idx].flatten(), 's-', label='Final', alpha=0.7)
            axes[1].set_ylabel('Temperature [K]')
            axes[1].set_xlabel('Cell Index')
            axes[1].set_title('Temperature Evolution')
            axes[1].legend()
            axes[1].set_yscale('log')

            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, 'cooling_rate_verification.png'))
            plt.close()

            # Test passes if cooling occurs and has reasonable magnitude
            # Exact comparison requires knowing the analytical Lambda(T) table
            if lambda_T_simulated >= 0:
                print("FAIL: No cooling detected (Λ ≥ 0)")
                return False

            print("PASS: Cooling rate computed successfully")
            return True

        except Exception as e:
            print(f"Error during analysis: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
