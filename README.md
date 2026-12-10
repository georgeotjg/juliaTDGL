# juliaTDGL

**Three-dimensional multiband superconducting dynamics · 2.2.0**

![Two-band superconducting diode with selective vortex motion, condensate maps and voltage–current curves](docs/assets/tdgl_diode_hero.webp)

A geometric superconducting diode in a three-dimensional `WEDGE` sample of
$40\times24\times6$ cells. In the displayed positive-drive window, fractional
vortices nucleate in the $\sigma$ band while $\pi$ remains coherent. The signed
voltage curves $V(|J|)$ give a threshold rectification efficiency
$\eta=-21.7\%$, with bracket $[-26.1,-17.4]\%$ in the injection convention.
These simulation data were generated with juliaTDGL 2.0; the illustration accompanies
the 2.2 distribution. The animated states use $|J|=0.46J_0$, $\kappa=25$ and
$H=0.03H_{c2}$, with cell spacing $0.5\xi_\sigma$.

## Model and capabilities

juliaTDGL evolves coupled multiband time-dependent Ginzburg–Landau equations and
the self-consistent three-dimensional Maxwell field using gauge-covariant link
variables. A TOML file specifies materials, geometry, contacts and drive.

- Rectangular Cartesian cells with independent `dx`, `dy` and `dz`.
- Josephson coupling, interband gradient drag, anisotropic band masses and regional materials.
- Slaved quasiparticle conversion and interband exchange through `qp_exchange`.
- Kramer–Watts–Tobin relaxation, rotating-frame band stages (`rotframe`) and thermal noise.
- Heat diffusion, a thermal bath and condensate and normal-current heating.
- Transport self-fields and free-space magnetic boundaries (`selffield_bc = "open"`, implemented in `openbc.jl`).
- Current ladders, onset refinement, hysteresis, magnetization, finite-aperture magnetic flux and JLD2 restart states.

The allowed combinations and numerical limits are described in the
[physics guide](docs/physics.pdf), [operations guide](docs/operations.pdf) and
[package reference](gtdgl/README.md). Interband drag uses active links on sculpted vacuum surfaces. Regional materials
with drag and sculpted vacuum with heat remain unsupported. The solver, terminal launcher and graphical geometry editor accept independent
x, y and z cell spacings.

## Architecture

| Location | Purpose |
|---|---|
| [`gtdgl/`](gtdgl/README.md) | Julia package **`TDGL`**, loaded with `using TDGL`. Equations, integrators, observables, checkpoints and run protocols. |
| [`utilidades/tui/`](utilidades/tui/README.md) | Interactive terminal launcher and run monitor. |
| [`utilidades/editor/`](utilidades/editor/README.md) | Browser-based geometry editor and its Julia server. |
| [`gpu/TDGLGPU/`](gpu/TDGLGPU/README.md) | KernelAbstractions accelerator for the same solver. The optional `TDGLGPUCUDAExt` extension supplies NVIDIA-specific matrix transforms and the resident CUFFT open-boundary convolution. |
| [`examples/`](examples/) and [`gtdgl/examples/`](gtdgl/examples/) | Executable run files, restart checks and material/mechanism examples. |
| [`docs/`](docs/index.html) | Physical and numerical guides, methods, tools, examples and validation. |

## Measured performance

A historical Tesla T4 benchmark used a two-band $120\times60\times30$ sample
(216,000 cells), Julia 1.13.4 and one CPU/BLAS thread. Timings are warmed,
device-resident batched steps. Whole-run time also includes transfers,
measurements and checkpoints.

| Field solver | CPU ms/step | T4 ms/step | Speedup | Maximum relative CPU–GPU difference | Device memory reported |
|---|---:|---:|---:|---:|---:|
| Separable (`SepSolver`) | 79.83 | 6.71 | 11.90× | 8.88e-16 | 285 MiB |
| Insulating PCG (`GPCG`, nine iterations) | 439.95 | 15.35 | 28.67× | 1.03e-09 | 381 MiB |

Memory is the process usage reported by `nvidia-smi`. The benchmark predates
the resident open-boundary update and excludes that boundary cost. Its setup, tolerances and the separately
measured transfer costs are documented in the
[technical notes](docs/development.md) and [GPU guide](gpu/TDGLGPU/README.md).

<!-- open-ladder-profile:start -->
### A complete current-ladder execution

A Tesla T4 executed six prescribed current rungs on a 120×60×30 two-band WEDGE sample with Float64 PCG, J = ±0.15, ±0.45, ±0.75, and 6,144 GPU steps per pass. Open-boundary updates occur every 1 time unit; JLD2 states are written for both polarities. Both columns use GPU time stepping; only the open-boundary path changes. The legacy FFTW route is measured on the same sources as CUFFT. A separate pass without stage timers gives a whole-ladder speedup of 1.147×. The largest normalized difference in scalar state diagnostics and fixed samples is 5.05e-13; the largest voltage difference is 1.29e-14.

| Measured wall time (s) | FFTW on CPU | CUFFT in VRAM |
|---|---:|---:|
| GPU steps, excluding open refresh | 192.173 | 195.347 |
| Open-boundary calculation | 40.966 | 1.959 |
| Transfers inside open refresh | 0.746 | 0.000 |
| Cycle-level transfers | 17.675 | 19.137 |
| Checkpoint and log writes | 16.503 | 14.740 |
| Device setup | 0.147 | 0.820 |
| Other host work and overhead | 15.480 | 16.921 |
| Instrumented total | 283.689 | 248.925 |
| Total without stage instrumentation | 284.881 | 248.352 |

Only scalar state diagnostics and fixed samples were downloaded for CUFFT; this ladder comparison does not bound the full pointwise field error. The separate 114-control boundary test provides that earlier field-parity evidence. These are single matched passes after warm-up, not a statistical speedup estimate. The FFTW and CUFFT passes used separate Tesla T4 allocations after the first session expired; host and allocation variability also affect the wall-time comparison. The six rungs reach the configured cycle cap; they measure complete protocol execution, not converged critical currents. Timings include measurement and checkpoint costs, but exclude installation, warm-up and the verified downloads between passes. The instrumented rows are disjoint; their sum gives the instrumented total. The second total is a separate execution and need not exceed the first. CUFFT removes the full-field transfers inside a boundary refresh; cycle-level transfers, host observables and checkpoint writes remain.
<!-- open-ladder-profile:end -->

## Install and run

Use Julia 1.13.x and run these commands from the repository root.

```sh
julia --project=gtdgl -e 'using Pkg; Pkg.instantiate()'
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact --backend auto
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact --resume --backend auto
```

The backend choices are `auto`, `cpu`, `ka-cpu` and `cuda`.
`auto` selects native CPU for small meshes and checks CUDA availability for
larger meshes. Explicit `cuda` requires functional NVIDIA hardware and rejects
fallback. `--require-gpu` is its strict alias.

```sh
# Native CPU
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact-cpu --backend cpu
# KernelAbstractions on CPU, for backend validation
julia --project=gpu/TDGLGPU -e 'using Pkg; Pkg.instantiate()'
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact-ka --backend ka-cpu
# NVIDIA, after preparing the CUDA application environment described in the GPU guide
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact-cuda --require-gpu
```

Follow the [CUDA environment instructions](gpu/TDGLGPU/README.md#installation)
to install the optional dependencies and set `TDGL_CUDA_PROJECT`.
The CLI and TUI use the same selection policy. Resume with the backend and
physical configuration recorded for the run.

```sh
julia utilidades/scripts/tdgl_tui.jl
julia utilidades/editor/server.jl
julia --project=gtdgl gtdgl/scripts/figures.jl runs/contact
```

Figures require Python with NumPy and Matplotlib. Measured voltages appear in
`runs/contact/output/rungs_J+.csv` and `rungs_J-.csv`; JLD2 checkpoints are in
`runs/contact/restart/`. The short example exercises launching and restarting.
A physical critical current requires checking mesh and observation-window convergence.

## Verification and citation

```sh
sha256sum --strict -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 julia -t1 --project=gtdgl gtdgl/test/run.jl
OPENBLAS_NUM_THREADS=1 julia -t1 --project=gpu/TDGLGPU gpu/TDGLGPU/test/runtests.jl
OPENBLAS_NUM_THREADS=1 julia -t1 --project=utilidades/tui -e 'using Pkg; Pkg.test()'
python3 gtdgl/test/test_postprocessing.py
```

Consult the [validation scope](docs/validation.html) and
[CHANGELOG](CHANGELOG.md) when comparing trajectories across versions.
Cite the software revision used in your calculation using [CITATION.cff](CITATION.cff).
Historical two-band studies retain their published tags and
[documented recovery paths](docs/migration.html).
