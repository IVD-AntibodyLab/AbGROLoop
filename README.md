# AbGROLoop

*A Modular In Silico Framework for Antibody Generation, Ranking, and Iterative Optimization*

This repository is a **private research alpha** for `IVD-AntibodyLab`. It
provides five modes: `generate`, `generate_rank`, `full_loop`, `rank_existing`,
and `optimize_existing`. Runtime/model locations are supplied only through
environment variables; no machine path or credential is committed.

The three-model weighted `full_loop` has passed a private technical integration
run. This is not biological validation, measured affinity, clinical evidence,
or authorization for public release. Read `docs/PRIVATE_RELEASE_STATUS.md` and
`docs/PARAMETERS.md` before use.

After installing the package in the reviewed environment, use
`abgroloop-private --runner scripts/run_abgroloop_private_wsl.sh --mode ...`.
The runner supports sequence input for generation modes and the canonical
records CSV for user-data modes.
