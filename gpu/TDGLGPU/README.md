# TDGLGPU

Optional accelerator for the N-band TDGL 2 solver. It advances the same state and equations as the CPU implementation
with KernelAbstractions kernels and device matrix products. State arrays remain Float64/ComplexF64; the fast insulating
PCG may use a Float32 preconditioner, as on the CPU.

## Installation

From the repository root, with Julia 1.13:

```bash
julia --project=gpu/TDGLGPU -e 'using Pkg; Pkg.instantiate()'
```

For NVIDIA, create an application environment alongside the distribution. The following commands resolve both local packages and the optional CUDA backend. Run them from the distribution root with a compatible registry and driver.

```bash
export TDGL_CUDA_PROJECT="$(realpath -m ../juliaTDGL-cuda-env)"
julia --project="$TDGL_CUDA_PROJECT" -e 'using Pkg; Pkg.develop([PackageSpec(path=abspath(p)) for p in ("gtdgl","gpu/TDGLGPU")]); Pkg.add(["CUDA","KernelAbstractions","LinearAlgebra","Printf","Dates","SHA","TOML"]); using CUDA; @assert CUDA.functional()'
julia --project=gtdgl gtdgl/scripts/run.jl examples/contact/run.toml --dir runs/contact-cuda --require-gpu
```

The menu reads this environment variable when launching or resuming with CUDA. It uses the launcher from this distribution, which verifies both package roots. Keep the external Project and Manifest alongside the execution receipts.

CUDA is not required to use or test the CPU backend. No GPU access is provided by installing this package.

## Run a ladder

```julia
using TDGL, TDGLGPU, CUDA
TDGLGPU.enable!(CUDABackend(); fallback=:error)
try
    run_config("run.toml"; out_dir="out/example")
finally
    TDGLGPU.disable!()
end
```

Or use the command-line wrapper:

```bash
julia --project="$TDGL_CUDA_PROJECT" gpu/TDGLGPU/scripts/run_gpu.jl run.toml --dir out/example --require-gpu
julia --project=gpu/TDGLGPU gpu/TDGLGPU/scripts/run_gpu.jl run.toml --dir out/cpu-check --cpu-backend
julia --project="$TDGL_CUDA_PROJECT" gpu/TDGLGPU/scripts/with_gpu.jl --require-gpu gtdgl/scripts/run.jl run.toml --dir out/example
```

The wrappers accept `--help` and `--require-gpu`; `run_gpu.jl` also accepts `--resume` and `--polarity +|-`. Strict mode
requires functional CUDA and errors on unsupported steppers. It cannot be combined with `--cpu-backend`. It does not
move host responsibilities onto the device. Both wrappers report the backend and accelerated/fallback step counts;
`execution_stats()` exposes these counts in Julia. KA-CPU is named explicitly. There is no `gpu=true` run-file key.
The low-level interface is `GPUStepper`, `device_state`, `gpu_steps!` and `host_state!`.

When wrapping `gtdgl/scripts/run.jl`, the wrapper uses the same accelerator launcher and execution receipt as `run_gpu.jl`. Each completed invocation records its backend counters, accelerator source identity, application manifest identity and the output checkpoint of each requested polarity in `output/executions/`.

## Scope

Implemented paths include N bands, KWT/rotating frame, Euler/RKL/RKC stages, explicit or implicit field, insulating PCG,
sculpted vacuum, regional materials, heat, drag, thermal noise (including KWT and regional materials), two/N normal fluids,
and bar/slab/open boundaries. The CPU's combination restrictions still apply: for example N normal fluids with regional
materials and drag with regional materials are rejected by the CPU configuration too.

`supported(st)` reports implementation coverage, not a proof that every backend or combination has been validated.
An unsupported Stepper falls back to CPU with a warning by default; `enable!(backend; fallback=:error)` forbids that fallback.
Re-enabling clears the device cache and counters, including when changing backend. The hook is process-global: concurrent
ladders need separate Julia processes. Only CUDA and the KernelAbstractions CPU backend have validation
evidence; other device backends are not certified by this package.

`enable!` replaces **ladder cycles**. It transfers the state at each cycle and leaves measurements, verdicts and checkpoints
on the host. Direct `TDGL.step!` calls, delay confirmation, `crossing_times`, and tools using such calls remain on CPU. The
open boundary computes its FFT on the host; the seeded random stream is generated there too. This is not an entirely
device-resident application.

`--resume` reads the normal JLD2 checkpoints, including PCG history, the open-boundary ramp, temperature and seeded RNG.
KA-CPU reconstructs both link time levels using its stepping kernel. The targeted restart checks gave zero final field differences in five tested configurations. On the T4 the two resumed final checkpoints matched their uninterrupted counterparts byte for byte. These short checks do not establish invariance of every critical-current bracket.

## Validation

```bash
# Standard CPU-only entry point: analytic checks, 37 step comparisons, short ladders with/without PCG.
OPENBLAS_NUM_THREADS=1 julia --project=gpu/TDGLGPU -e 'using Pkg; Pkg.test()'

# On an actual CUDA device: the same checks plus four larger step cases (41 step cases in total).
OPENBLAS_NUM_THREADS=1 julia --project="$TDGL_CUDA_PROJECT" gpu/TDGLGPU/test/validate.jl cuda 20
```

When running the KA-CPU launcher directly with a read-only home, set `POCL_CACHE_DIR` to a writable directory before starting Julia. The test runner creates its own cache.

The runner writes environment versions, source SHA-256 values, per-case tolerances/errors and timings to
`out/gpu_validation/`. Set `TDGLGPU_TEST_WORKDIR` to choose another destination. KA-CPU keeps its PoCL cache
in the `pocl-cache/` subdirectory unless `POCL_CACHE_DIR` is set. The step comparison uses each vector field's
whole magnitude for normalization; the fast PCG cases use a looser, explicitly recorded tolerance (usually 1e-7 versus
1e-10). A passing short ladder tests protocol/checkpoint plumbing, not a resolved critical-current measurement.

The insulating field PCG treats a zero source explicitly, including a warm or extrapolated initial guess. A shared CPU/device regression checks decoupled links, history and checkpoint continuation in four PCG modes.

Temporal-link interpolation uses its short series only when `real(V*conj(U)) > 0` and the sine is small. Other rotations
use `angle`/`cis`, including those near ±π. The regression exercises 93 manufactured inputs around both cutoffs,
fractional rotations, roots and link rates, through fused and unfused kernels. This guard preserves the existing
small-angle arithmetic; it does not normalize the main links or change the integrator.

Analytic checks cover a uniform equilibrium, radial GL/KWT relaxation and a stationary pure lattice gauge. Numerical
CPU/device agreement alone is not an independent validation of the physical model or its continuum limit.

Published baseline (0d65bd6, 12 November 2026): 37 CPU-backend cases and 41 Tesla T4 cases passed, plus eight analytic assertions
and two short ladders on each backend. The zero-source PCG and checkpoint regression passed 217 assertions on CPU, KA-CPU and CUDA. The largest T4 step error was 7.136e-8 at its explicit 1e-7 tolerance; PCG ladder
voltages differed by at most 9.587e-11 relatively, with identical verdicts/cycles. Five CUDA checkpoint continuations passed
38 assertions; the strict CLI and the wrapped CPU CLI both executed CUDA without fallback. A completed strict-CLI resume
preserved all eleven numerical output files. CUDA run: Julia 1.13.2, CUDA.jl 6.5.1,
KernelAbstractions 0.10.7 and Adapt 4.8.0. This records the tested suite and environment, not every possible combination.

The repository CI runs the CPU backend. CUDA validation requires a separate GPU run; a CPU CI badge does not certify CUDA.
The subsequent temporal-link guard passed 56 additional assertions on both KA-CPU and Tesla T4, with 93 manufactured
inputs and maximum CPU/backend difference 6.939e-18. Its source fingerprints and results are recorded separately in
`validation/temporal_rotations.json`; the older baseline files retain their original source hashes and timings.
Small meshes may run slower on GPU because of launch and transfer overhead. Performance claims must name the device,
mesh, scheme, host CPU and measured workload. No A100 performance is inferred from a T4 run.

The [recorded validation and timing data](validation/README.md) distinguish CUDA measurements from CPU-backend tests and
single timing batches from repeated measurements. A benchmark of one configuration can be run with
`scripts/benchmark.jl RUN.toml --out out/benchmark` (or `--cpu-backend`); see its `--help` for repetitions and batch size.

## Source organization and device boundary

All files in `src/` extend the single `TDGLGPU` module. The entry file loads them
in definition order.

| File | Responsibility |
|---|---|
| `state.jl` | Supported configurations, device state and host/device copies. |
| `implicit.jl` | Separable transforms, two-stage reductions and insulating PCG. |
| `materials_heat_noise.jl` | Regional coefficients, heat stencils and seeded thermal-noise transfer. |
| `exchange_open.jl` | QP exchange solvers and the host/device open-boundary interface. |
| `step.jl` | Stepper buffers, band and field kernels, rotating stages and the ladder hook. |

On CUDA, band stages, link updates, field stencils, heat stencils, QP operators
and implicit-solver arrays reside in VRAM. Matrix transforms use device products,
including the optional `TDGLGPUCUDAExt` specialization. PCG convergence reductions
return scalars to the host, and kernel launches and control flow are host-driven.

At each open-boundary refresh, the magnetic field is copied to the host.
`openbc.jl` constructs its exterior correction with the CPU FFT, and the old/new
face arrays return to the device for the ramp. Moving this convolution to CUFFT
is future work. Seeded random draws, ladder measurements and verdicts, checkpoints,
and the existing `figures.jl` and `film.jl` postprocessing also run on CPU.
Cycle-level state transfers remain part of the end-to-end cost.
