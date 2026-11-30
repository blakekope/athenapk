# AthenaPK Agent Instructions

## Scope and Priorities

- Repository: AthenaPK MHD simulation code derived from Athena++ and built on the Parthenon AMR framework and Kokkos performance portability library.
- Audience: astrophycisits with graduate-level software-engineering skills and postdoctoral-level physics context.
- Prioritize scientific correctness, reproducibility, test health, and then maintainability.
- Make minimal, scoped changes. Do not make unrelated refactors while completing a task.

# Development Guidelines

- Contribution guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)
- It is on the user to configure a build environment as there are many CMake flags they must choose. Double check that `build` is the correct name when starting a workflow.
- Scientific software should fail loudly. An incompatible parameter choice or invalid field value should result in an error.

# Test Suite

- Regression tests are located in the `tst/regression/test_suites` directory.
- Tests are run via `ctest` and use Python scripts to launch AthenaPK and verify output.
- Write tests that are narrow, deterministic, and assert the requested behavior.
- Ask the user for permission to run the full test suite to validate changes.

## Agent Execution and Handoff

- Before editing, read the applicable documentation and inspect nearby code and
  tests. Preserve all pre-existing user changes in a dirty worktree.
- Do not change regression data, dependencies, CI, release files, or scientific
  assumptions unless the request clearly includes that authority.
- In every handoff, report files changed, scientific or behavioral rationale,
  commands run with outcomes, and every omitted check with its reason.