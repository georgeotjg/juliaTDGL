# Terminal menu and run monitor

`TDGLTUI` is the terminal interface for juliaTDGL 2.2.0. It launches and monitors
calculations made by the `TDGL` package in [`gtdgl/`](../../gtdgl/README.md).
Opening the menu does not load the numerical solver. Closing it does not stop
running calculations.

From the repository root:

```sh
julia utilidades/scripts/tdgl_tui.jl
julia utilidades/scripts/tdgl_tui.jl --once --all
julia utilidades/scripts/tdgl_tui.jl --add-dir runs
julia utilidades/scripts/tdgl_tui.jl --results
```

Press `l` to launch an example or a run TOML, then select the backend. Launch
errors and device information appear in the run's `TUI_launch.log`; `launch.txt`
records the chosen route. Preserve the run TOML, shape, output history and
`restart/` directory when stopping or resuming a calculation.

## Backend selection

The menu uses the same policy as `gtdgl/scripts/run.jl` and the `backend` key in
`[run]`:

| Choice | Execution |
|---|---|
| `cpu` | Native Julia solver. The default when no backend was recorded. |
| `ka-cpu` | KernelAbstractions CPU backend for accelerator-kernel checks. |
| `cuda` | Requires an available NVIDIA device and a supported accelerated stepper. |
| `auto` | Native CPU below 48×24×12 sample cells; above that threshold, CUDA if available, otherwise CPU. |

`auto` is a launch heuristic, not a performance guarantee. The common CLI also
accepts `--require-gpu` as an alias for `--backend cuda` and rejects conflicting
options. Prepare the optional CUDA application environment using the
[GPU guide](../../gpu/TDGLGPU/README.md#installation). Check the execution receipt
for positive device-step counts and zero fallback when CUDA is required.
Measurements, checkpoint writes and direct CPU `step!` calls remain host work;
strict accelerator selection concerns the accelerated ladder cycles.

## Geometry editor

```sh
julia utilidades/editor/server.jl
# Equivalent entry through the terminal interface:
julia utilidades/scripts/tdgl_tui.jl --editor
```

The editor serves only on `127.0.0.1`. It supports independent `dx`, `dy` and
`dz`, physical aspect ratios and voxel reimport. Old shapes without `dy` use
`dy = dx`. Shape editing does not change the solver's supported combinations:
heat with carved vacuum and drag with regional materials remain excluded.
See the [editor guide](../editor/README.md) and the
[operating guide](../../docs/operations.pdf).

## Tests

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 \
  julia --project=utilidades/tui -e 'using Pkg; Pkg.test()'
```

These tests cover launch policy, restart command construction, run discovery and
read-only menu startup. Numerical trajectories are tested by TDGL and TDGLGPU.
