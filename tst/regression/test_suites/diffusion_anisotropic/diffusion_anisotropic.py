# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2026, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
#
# Tests anisotropic Spitzer thermal conduction with code-unit and composition options,
# verifying that it produces a finite, positive, nonuniform pressure field.
# ========================================================================================

import numpy as np
import sys
import utils.test_case

sys.dont_write_bytecode = True

CODE_LENGTH_CGS = 3.085677580962325e24
CODE_MASS_CGS = 1.98841586e47
CODE_TIME_CGS = 3.15576e16
HE_MASS_FRACTION = 0.25
SPITZER_COEFFICIENT_CGS = 4.6e-7
GAMMA = 2.0
BACKGROUND_PRESSURE = 1.0
BACKGROUND_DENSITY = 1.0
SINE_X1_MIN = -1.0
SINE_X1_MAX = 1.0
SINE_AMPLITUDE = 1e-3
SINE_TLIM = 0.1
SINE_RESOLUTION = 64
SINE_MODE = 1


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        assert step in (1, 2)

        args = [
            "parthenon/mesh/refinement=none",
            "hydro/fluid=glmmhd",
            f"hydro/gamma={GAMMA}",
            "hydro/riemann=none",
            "hydro/reconstruction=dc",
            "hydro/calc_dt_hyp=true",
            f"hydro/He_mass_fraction={HE_MASS_FRACTION}",
            f"units/code_length_cgs={CODE_LENGTH_CGS}",
            f"units/code_mass_cgs={CODE_MASS_CGS}",
            f"units/code_time_cgs={CODE_TIME_CGS}",
            "diffusion/conduction=anisotropic",
            "diffusion/conduction_coeff=spitzer",
            f"diffusion/spitzer_cond_in_erg_by_s_K_cm={SPITZER_COEFFICIENT_CGS}",
            "diffusion/integrator=unsplit",
        ]
        if step == 1:
            args.extend(
                [
                    "parthenon/mesh/nx1=16",
                    "parthenon/meshblock/nx1=8",
                    "parthenon/mesh/nx2=16",
                    "parthenon/meshblock/nx2=8",
                    "parthenon/mesh/nx3=16",
                    "parthenon/meshblock/nx3=8",
                    "parthenon/time/tlim=0.0001",
                    "parthenon/time/nlim=1",
                    "parthenon/output0/dt=0.0001",
                    "parthenon/output0/id=anisotropic",
                    "problem/diffusion/Bx=1.0",
                    "problem/diffusion/By=0.5",
                    "problem/diffusion/iprob=10",
                ]
            )
        else:
            args.extend(
                [
                    f"parthenon/mesh/nx1={SINE_RESOLUTION}",
                    f"parthenon/meshblock/nx1={SINE_RESOLUTION // 2}",
                    "parthenon/mesh/nx2=1",
                    "parthenon/meshblock/nx2=1",
                    "parthenon/mesh/nx3=1",
                    "parthenon/meshblock/nx3=1",
                    f"parthenon/mesh/x1min={SINE_X1_MIN}",
                    f"parthenon/mesh/x1max={SINE_X1_MAX}",
                    "parthenon/mesh/ix1_bc=periodic",
                    "parthenon/mesh/ox1_bc=periodic",
                    "parthenon/time/integrator=rk2",
                    f"parthenon/time/tlim={SINE_TLIM}",
                    "parthenon/time/dt_ceil=0.001",
                    "parthenon/time/nlim=1000",
                    f"parthenon/output0/dt={SINE_TLIM}",
                    "parthenon/output0/id=periodic_sine",
                    "problem/diffusion/Bx=1.0",
                    "problem/diffusion/By=0.0",
                    "problem/diffusion/iprob=11",
                    f"problem/diffusion/amp={SINE_AMPLITUDE}",
                    f"problem/diffusion/mode={SINE_MODE}",
                ]
            )
        parameters.driver_cmd_line_args = args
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

        anisotropic_file = phdf.phdf(
            f"{parameters.output_path}/parthenon.anisotropic.final.phdf"
        )
        anisotropic = anisotropic_file.GetComponents(
            anisotropic_file.Info["ComponentNames"], flatten=False
        )["prim_pressure"]
        if not np.all(np.isfinite(anisotropic)) or np.min(anisotropic) <= 0.0:
            print("Invalid pressure in anisotropic diffusion case.")
            return False
        if np.ptp(anisotropic) == 0.0:
            print("Spitzer conduction did not produce a nonuniform pressure field.")
            return False

        # Test sinusoidal decay
        # The small-amplitude limit follows the analytic decay in Athena-Aniso
        # (Albery & Pittard 2026, arXiv:2611.05086, Sec. 6.1).
        sine_file = phdf.phdf(
            f"{parameters.output_path}/parthenon.periodic_sine.final.phdf"
        )
        # pressure and temperature correspond because of unitary density
        sine = sine_file.GetComponents(
            sine_file.Info["ComponentNames"], flatten=False
        )["prim_pressure"].ravel()
        _, _, x = sine_file.GetVolumeLocations()
        x = x.ravel()
        if not np.all(np.isfinite(sine)) or np.min(sine) <= 0.0:
            print("Invalid pressure in periodic sinusoidal conduction case.")
            return False

        wave_number = 2.0 * np.pi * SINE_MODE / (SINE_X1_MAX - SINE_X1_MIN)
        measured_amplitude = 2.0 * np.mean(
            (sine - np.mean(sine)) * np.cos(wave_number * (x - SINE_X1_MIN))
        )

        # Linearize the Spitzer diffusivity at rho=P=1 as in the small-amplitude
        # Athena-Aniso sinusoidal benchmark; the exact finite-amplitude profile is nonlinear.
        code_energy_cgs = CODE_MASS_CGS * CODE_LENGTH_CGS**2 / CODE_TIME_CGS**2
        boltzmann_code = 1.3806488e-16 / code_energy_cgs
        mean_molecular_weight = 1.0 / (
            HE_MASS_FRACTION * 3.0 / 4.0 + (1.0 - HE_MASS_FRACTION) * 2.0
        )
        mean_particle_mass_code = (
            mean_molecular_weight * 1.660538921e-24 / CODE_MASS_CGS
        )
        background_temperature = (
            mean_particle_mass_code
            / boltzmann_code
            * BACKGROUND_PRESSURE
            / BACKGROUND_DENSITY
        )
        spitzer_coefficient_code = (
            SPITZER_COEFFICIENT_CGS
            * CODE_LENGTH_CGS
            * CODE_TIME_CGS
            / code_energy_cgs
        )
        background_diffusivity = (
            spitzer_coefficient_code
            * background_temperature**2.5
            * mean_particle_mass_code
            / boltzmann_code
            / BACKGROUND_DENSITY
        )
        decay_rate = (GAMMA - 1.0) * background_diffusivity * wave_number**2
        expected_amplitude = SINE_AMPLITUDE * np.exp(-decay_rate * sine_file.Time)
        relative_error = abs(measured_amplitude / expected_amplitude - 1.0)
        if relative_error > 0.05:
            print(
                "Periodic sinusoidal Spitzer-conduction amplitude disagrees with the "
                f"linear analytic decay by {relative_error:.3%}."
            )
            return False

        return True
