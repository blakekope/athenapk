# ========================================================================================
# AthenaPK - a performance portable block structured AMR MHD code
# Copyright (c) 2026, Athena Parthenon Collaboration. All rights reserved.
# Licensed under the 3-clause BSD License, see LICENSE file for details
#
# Tests diffusion problem-generator setup for the x1, x2, and x3 pressure steps,
# checking the corresponding magnetic-field orientation with diffusion disabled.
# ========================================================================================

import numpy as np
import sys
import utils.test_case

sys.dont_write_bytecode = True


class TestCase(utils.test_case.TestCaseAbs):
    def Prepare(self, parameters, step):
        assert step in (1, 2, 3)

        parameters.driver_cmd_line_args = [
            "parthenon/mesh/nx1=16",
            "parthenon/meshblock/nx1=8",
            "parthenon/mesh/nx2=16",
            "parthenon/meshblock/nx2=8",
            "parthenon/mesh/nx3=16",
            "parthenon/meshblock/nx3=8",
            "parthenon/mesh/refinement=none",
            "parthenon/time/tlim=0.0001",
            "parthenon/time/nlim=1",
            "parthenon/output0/dt=0.0001",
            f"parthenon/output0/id=setup_{step}",
            "hydro/fluid=glmmhd",
            "hydro/gamma=2.0",
            "hydro/riemann=none",
            "hydro/reconstruction=dc",
            "hydro/calc_dt_hyp=true",
            "problem/diffusion/Bx=1.0",
            "problem/diffusion/By=0.5",
            f"problem/diffusion/iprob={step - 1}",
            "diffusion/conduction=none",
            "diffusion/viscosity=none",
            "diffusion/resistivity=none",
            "diffusion/integrator=none",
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

        expected_fields = {
            1: (1.0, 0.5, 0.0),
            2: (0.0, 1.0, 0.5),
            3: (0.5, 0.0, 1.0),
        }
        success = True
        for step in (1, 2, 3):
            data_file = phdf.phdf(
                f"{parameters.output_path}/parthenon.setup_{step}.final.phdf"
            )
            components = data_file.GetComponents(
                data_file.Info["ComponentNames"], flatten=False
            )
            pressure = components["prim_pressure"]
            if not np.all(np.isfinite(pressure)) or np.min(pressure) <= 0.0:
                print(f"Invalid pressure in diffusion setup case {step}.")
                success = False

            for component, expected in zip(
                (
                    "prim_magnetic_field_1",
                    "prim_magnetic_field_2",
                    "prim_magnetic_field_3",
                ),
                expected_fields[step],
            ):
                if not np.allclose(components[component], expected):
                    print(f"Unexpected {component} for diffusion iprob={step - 1}.")
                    success = False
            if not np.all(np.isin(np.unique(pressure), (10.0, 12.0))):
                print(f"Unexpected pressure states for diffusion iprob={step - 1}.")
                success = False

        return success
