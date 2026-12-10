# Changelog

## 2.2.0

- Interband drag on sculpted monomaterial samples uses the same cut-link masks in its gradient force, free energy and current. CPU and device paths share the masked band operator. Heat with sculpted vacuum and drag with regional materials remain unsupported.
- QP construction rejects conducting components lacking a reservoir or exchange reference. A conservative relative-phase step check rejects unresolved homogeneous two-fluid Josephson/QP modes; the message reports a smaller permitted `dt_scale`. Temporal convergence remains necessary.
- CUDA open-boundary updates use preallocated CUFFT plans and device buffers. KA-CPU retains FFTW. Host-side measurements, checkpoints and cycle-level transfers remain; the open-boundary clock and both ramp levels are synchronized for restart.

- The root page presents a light-background scientific animation, architecture, measured timings and runnable commands. TDGLGPU source is organized into five included files with the original definition order and arithmetic. The technical guide documents the device/host boundary.

- Rectangular cells are supported in the implicit Maxwell update and free-space magnetic boundary. New checkpoints record the spacings.
- Sculpted samples use their active links in the free energy. Current plots use the field operator’s link currents. For drag, each band receives half the mixed contribution in section-current reports.
- Coupled drag can change the automatic step or stage damping. Band substeps with drag express frozen interband sources in the advancing band’s rotating frame.
- The launcher and terminal menu accept four backend policies. Refinement and hysteresis retain the thermal and electromagnetic state and solver history. Rungs ending at the cycle limit report the number executed.
- Voxel shape files preserve distinct x, y and z spacings. Older files default to `dy = dx`. The graphical editor creates, renders, exports and reimports rectangular x–y layers with physical aspect ratios.
- The main launcher accepts `--require-gpu` as an alias for `--backend cuda` and reports conflicting hardware options.
- Accelerated PCG combines direction-wise dot products. The optional NVIDIA extension batches sufficiently wide middle-axis Float32 transforms. [Development notes](docs/development.md)

## 2.1.0 — Generalized distribution

### Migration from the 2.0 distribution

The active simulation engine is now the multiband Julia package in `gtdgl/`. Launch the monitor with `julia utilidades/scripts/tdgl_tui.jl` and open the geometry editor with `julia utilidades/editor/server.jl`. Scripts that launched the classic package through `tdgl/` need their original release. Existing published tags carry that package, its commands, older manuals and benchmarks. Keep the original release and environment for reproducing a published trajectory.

Checkpoints use JLD2 exclusively. The preceding release remains available to read older text states.

### Physics and measurements

- The constructor checks the gradient stiffness of a material with drag along each spatial axis. A common Euler step without KWT includes a coupled stability limit when drag is active. Fast steps in this regime may decrease. Run files requesting unequal cell spacings report an input error.
- Mixed-gradient energy and QP conversion use the central drag contribution. Intrinsic condensate heating is evaluated before QP rotation. Uniform infinite QP exchange uses the one-fluid limit.
- Thermal diffusion uses a simultaneous update. Regional normal heating partitions link power between the half-links and uses the local exchange conductance. Earlier trajectories with these mechanisms can differ. Electric Joule power still uses the preceding field interval at fixed step size.
- The library measures signed magnetic flux through a finite rectangular aperture, including partial plaquettes. This measures the simulated field at the specified plane.

### Execution and reproducibility

- Both native CPU and strict CUDA use the same physical run file. The optional accelerator environment can live alongside the extraction. File-driven runs record source and environment identities, backend counters where applicable, and checkpoint hashes at restart and completion.
- The distribution includes a contact example, a restart check, a geometry editor, a run monitor, two current guides and a documentation site. Verify an extraction with `sha256sum -c SHA256SUMS`. The validation page gives the scope of CPU, KernelAbstractions and historical NVIDIA tests.

## Earlier public history

The following entries are preserved from the [preceding public edition](https://github.com/georgeotjg/juliaTDGL/tree/e39ad62581dcb718e472de49eac0a5f540590f15).

### Maintenance on the previous public main

The classic solver is in `tdgl/` and the generalised solver is in `gtdgl/`.
Use these paths in project activation, scripts and examples on `main`.
Delay confirmation can retain the PCG history and random stream of each buffered rung with `confirm_replay`.
`slip_band_mode = "any_band"` enables a per-band flow verdict and records the triggering band.

## 2.0.0 (2026-10-20; updated 2026-11-12)

Release 2.0 includes the optional TDGLGPU accelerator for ladder cycles, with CUDA installed separately and CPU-backend
tests in CI. Direct `step!` calls and host measurements remain on CPU. The tag `v2.0.0` preserves the reference snapshot 0d65bd6; subsequent maintenance is committed on `main`.

**12-Nov, maintenance on main.** Temporal-link interpolation now uses its small-sine series only in the positive real half-plane. Rotations near ±pi take the existing angle/cis path, in both solvers and the optional accelerator. Added cutoff regressions and separate CUDA source fingerprints. The time step, integration stages and solver tolerances are unchanged.

**12-Nov.** Optional GPU package with CLI wrappers, analytic checks and CPU/device comparisons. Fixed the insulating field PCG with a zero right-hand side after a nonzero warm start: the increment is now zero, and extrapolation history remains consistent. CPU and device paths share the correction and checkpoint regression. The equations, integration stages and solver tolerances are unchanged.

Also fixed resuming before a checkpoint or before one polarity started: the configured initial seed is retained. The
terminal menu can stop/resume its runs in a chosen output folder while keeping archives read-only. Incomplete ladders
produce reports with an unresolved onset instead of a formatting error. GPU wrappers add strict CUDA mode and backend
step counts; re-enabling clears the device cache. Recorded CUDA checks and a repeated benchmark are distributed with the
optional package. GPU restart comparisons allow CPU/device rounding when reconstructing link exponentials.

**30-oct.** A documentation site (`docs/`, on GitHub Pages): the two formalisms, the numerics, the measuring protocol,
examples, tools, validation, performance, every key of a run file and the citations. Release 2.0 (`gtdgl/`): a material of the
catalogue in `[materials.<name>]` (`file = "<name>.toml"`); the down branch of a run (`scripts/hysteresis.jl`: from the state
its ladder ended in, the currents walked back down; the retrapping bracket and the width Ic − Ir) and the magnetisation loop
(`scripts/mh.jl`: M(H) at a fixed current, 0 → H → 0, with the vortex count of each band). The shape editor suggests the
material catalogue and drafts the run file of a shape. Later that day: both scripts stop and resume to the bit, and the terminal
menu launches them; one-band Nb, NbN and a-MoGe in the catalogue, then a three-band model that breaks time reversal and an iron-based s± model; fixed: a passive band (condensed by the coupling) made the step
of the clean MgB₂ file negative (the other models keep their bits); the site has a light/dark switch. In the evening, fixed: with KWT the heat source counted the dissipation of a
turning phase √(1 + γ̃²|Ψ|²) times over (the TDGL form Γ|Ψ̇|²); it is now the dissipation of the functional with KWT (runs with heat
and KWT heated too fast; without KWT nothing changes). Details in
[`gtdgl/CHANGELOG.md`](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/gtdgl/CHANGELOG.md).

**26-oct.** Release 2.0 (`gtdgl/`): a material per region (`material = "name"` on a shape region, `[materials.<name>]` tables
in the run file, a barrier transparency; `gtdgl/examples/bicapa_tunel.toml`, a tunnel-coupled bilayer). Damped
Runge–Kutta–Chebyshev stages and a field-solver tolerance of 1e-8 are the defaults (−6 % and −10 % per step with KWT at γ̃ = 10
and 30; −41 % per step with the insulating padding; the same brackets); a run folder keeps the defaults it started with, and
`rkl = true`, `pcg_tol = 1e-11` give the runs made before. The shape editor writes, draws and checks materials (a colour per
material in its three views, its 3D model and its legend; a material region breaks a symmetry as an f does), and the 3D films
tint each material. Later that day: σ_n per region, `qp_exchange` with materials, a one-band metal next to a two-band
superconductor (`absent`), noise, anisotropic bands and heat per material; the insulating solve starts from the extrapolation of
the last two steps with a single-precision preconditioner (−55 % per step on the nanowire; the defaults). Thermal noise with KWT fixed: it
diverged on the two-band box at κ = 2, and when finite its equilibrium was wrong; a KWT band with noise now steps in log-polar form
with the phase kick inside the stages (SK-ROCK), its equilibrium within 1.2 % of the one without KWT at T̃ = 1e-3 (the stiff π band
+5–10 % at T̃ = 1e-2 at the production step). Details in [`gtdgl/CHANGELOG.md`](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/gtdgl/CHANGELOG.md).

**23-oct.** Release 2.0 (`gtdgl/`): two normal fluids with a finite interband quasiparticle exchange (`qp_exchange`; the
slaved branch imbalance of each band, with KWT, and its exchange), anisotropic bands (a mass per axis), thermal (Langevin)
noise; all off by default, and off they keep the bits. Fixed: the two polarities launched together could race for the run
file; resuming left duplicate rows in the menu history; in `tdgl/`, a run with the scalar potential reset a `dt_scale` the
run had set. Later the same day: normal fluids per band with any number of bands (`qp_exchange` as a matrix of rates with
detailed balance; with two bands it gives the two-band result to rounding), and thermal noise with KWT (the kick scaled by the
Ψ-dependent mobility, with its Itô drift). The launch wizard of the terminal menu recommends release 2.0. In the evening: a
sculpted sample (a shape with `vacuum = true`: a free surface, the insulating padding and the leads follow the sample's
section; `gtdgl/examples/cable_k2.toml`), shape figures on any face (`axis`) and kept figures (`outside`), and the shape editor
draws figures on its three views (before, only on the top one), with the work face starting through the sample. Details in
[`gtdgl/CHANGELOG.md`](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/gtdgl/CHANGELOG.md).

**21-oct.** The two-band package (`tdgl/`, metadata 1.3.0) runs the production scheme and the Fast mode by default: `Config(...)`
is what `Config(:prod; ...)` was, and `run_case` takes `mode=Fast()`. `Config(:legacy; ...)` with `mode=Strict()` is the
explicit scheme of 1.0.0 to the digit (the tests and the scripts of the published runs ask for it). A run with the scalar
potential switches to the explicit scheme by itself, with a note, instead of an error. Suite 56 387/56 387.

Release 2.0 (`gtdgl/`): the onset by the delay works with the heat model; `sigma_vac` for the insulating buffer in a run
file; run files for every option in `gtdgl/examples/`; its README says what each release has and what each option costs.
The launch wizard of the terminal menu launches the same run with release 2.0 (key `l`, then `2`); `dt_scale = 1` is
validated with KWT for onsets. Details in [`gtdgl/CHANGELOG.md`](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/gtdgl/CHANGELOG.md).

**20-oct.** A new release of the package, in `gtdgl/`, next to release 1.2.0 (`tdgl/`), which stays to reproduce the
published work. Its changes are in [`gtdgl/CHANGELOG.md`](https://github.com/georgeotjg/juliaTDGL/blob/e39ad62581dcb718e472de49eac0a5f540590f15/gtdgl/CHANGELOG.md) and its guide is
`docs/solver_guide_2.pdf`. In short: N bands with a Josephson matrix; Kramer–Watts-Tobin relaxation per
band; Runge–Kutta–Legendre stages and a rotating frame for the stiff bands; self-field boundaries `:bar`
(default) and `:open`; an insulating buffer; the onset by the delay of the first phase slip and a verdict
for a sample gone normal; runs from TOML files with a JSON summary, stopped and resumed to the bit, with the two
polarities in one process or in two. With the new terms off and the boundary
of 1.x it reproduces 1.2.0 (to the bit on OpenBLAS's Haswell kernels, to 1e-10 elsewhere). Julia 1.13 or
later.

Around it: the terminal menu launches, lists, stops and resumes runs of 2.0 (keys `n`, `s`, `u`), no longer fails on a letter with an
accent erased by Backspace, reads dragged `file://` paths with accents, and redraws itself when the terminal changes size (a
window maximized right after it opens stayed narrow, or black until a key on some Wayland terminals); the guide of 1.2 carries the
release, not a date; GitHub Actions runs the suite of 2.0 on every push.

## 1.2.0 (2026-10-13)

Same solver and the same results as 1.1.0: the test suite reproduces its reference states to the
bit. What changed is around it.

- **Checkpoints are compressed JLD2** (`restart/state_J*.jld2`): about a quarter of the size of the
  text `.mat`, 5–10 times faster to write and read, exact, stamped with the code version.
  `checkpoint_format = "octave"` keeps the text `.mat` of the earlier releases. `read_state` and
  `load_checkpoint` read both, and every earlier run resumes. A new test resumes a stopped ladder for
  every kind of state (heat with Joule, Φ with τ_Q, drag, bath temperature, shape files, `:prod`) in
  both formats and checks it against the same ladder run without a stop, to the bit. Scripts that
  build the name `state_*.mat` by hand should use `checkpoint_path(dir, label)`.
- **A resumed run with Φ keeps the V_Φ of the points before the stop** (it was NaN).
- **MAT.jl is no longer a dependency** (54 packages instead of 83): it is a package extension, loaded
  only to read binary MATLAB files.
- **The terminal menu and the shape editor server are Julia** (`tdgl/tui/`, a small package with the
  standard library only, Julia 1.11 or later): same screens and results as the Python versions, which
  are retired. Python is needed only for the optional matplotlib figures. It is also a Pkg app (Julia
  1.12 or later): `Pkg.Apps.develop(path="tdgl/tui")` installs the command `tdgl-tui`
  (`--editor` opens the editor).
- **Terminal menu:** live runs first, then the most recently active (it was alphabetical); folders
  added with `--add-dir` are searched whole; the `runs/` folder at the root, where the examples write,
  is listed; a long name is cut in the folder first, so the run name stays readable.
- **Cluster:** `examples/slurm_array.sh`, a job array (one task per field); `slurm_job.sh` fixed (one
  BLAS thread, a folder that does not change between submissions, so `RESUME=1` resumes).
- Tested with Julia 1.12 and 1.13.

## 1.1.0 (2026-10-10)

- `maxwell_implicit` (off by default): the curl-curl term of the field equation at the new time
  level. It removes the Maxwell bound on dt; the step is then set by the π-band diffusion. Separable
  solver for dx = dy = dz, sparse LU otherwise. Validated at κ = 25 against the explicit scheme:
  onset brackets, flowing voltages to 0.3 %, fixed points to 10⁻⁸; about 20 times faster per unit
  time at κ = 25, no gain at κ = 2.
- `dt_scale` (default 1): multiplies the time step, for convergence tests in dt.
- `cfl_legacy` (default true): the historical step keeps two bounds inherited from a generalised
  TDGL that this code does not integrate (the factor 1/√(1+γ²) on the diffusion bound and a fixed
  0.03 dl). With `cfl_legacy=false` the step is set only by the stability of the equations integrated
  here: explicit Euler on diffusion plus reaction, Maxwell when explicit, heat or the residual when
  on. Measured on a flowing state: twice the step and V within 0.01 % in the explicit scheme, eight
  times the step and V within 0.25 % with `maxwell_implicit`; the error is first order in dt.
- `pi_substeps` (default 1, off; 0 = automatic): the π band, whose diffusion bound is the smallest
  at ξπ/ξσ = 4, advances with n substeps per step, σ frozen in the coupling and the links rotated at
  the previous step's rate. With `maxwell_implicit`, `cfl_legacy=false` and `dt_scale=0.5` the
  step is set by σ. Validated at ξπ/ξσ = 4 against one substep: onset brackets identical at κ = 2 and
  κ = 25, flowing V to 0.12 %, π current share at the contacts to 0.02 %, η = 0 by symmetry to
  10⁻¹². Against 1.0.0, 3 times faster per unit time at κ = 2 and about 100 times at κ = 25. Not
  available with heat, `T_physical`, Φ or drag.
- The share of the current that crosses the sample (`Isam_arr`, and `Itot_arr`) is the mean over
  the second half of each point, not its last instant: in flow it fluctuates by one to five per
  cent as vortices cross. Dynamics unchanged.
- `Config(:prod)`: the production scheme in one word (implicit curl-curl, stability-only bounds,
  π substeps, half the σ bound, `conv_by_time`, one BLAS thread, `eps_conv_legacy`). Validated
  against the explicit scheme: onset brackets identical at κ = 2 and κ = 25, flowing voltages within
  0.16 %. Recommended for new work; `Config(:legacy)` names the 1.0.0 scheme, which stays the
  library default so that existing scripts reproduce the published numbers.
- `eps_conv_legacy` (off by default; on in `:prod`): `eps_conv` is read per cycle of the 1.0.0
  step and turned into a rate, so a larger step keeps the fixed-point criterion of the explicit
  scheme in physical time.
- `run_preset.jl --scheme prod|legacy` and a `scheme` row in the menu's launch wizard: prod by
  default; runs with Φ or Q fall back to legacy, and runs with heat, drag or a bath temperature use
  prod only where its step is at least twice the explicit one (large κ); a resumed run keeps
  the scheme it started with (legacy for runs that predate the option), and `--restart` with a
  different `--scheme` is refused.
- `Config(:prod)` with heat, a bath temperature or drag: the π band takes one substep (automatic
  substeps fall back to one; n > 1 is still an error) and the curl-curl term stays implicit. Against
  the explicit runs at κ = 25, J = 0.72: a heated flowing state (γ = 0.08) and a collapsed one
  (γ = 0.04) within 0.24 % and 0.01 % in V, with the same maximum temperature and the π band
  extinct in the collapse; drag (ν = 0.05) within 0.24 % in both polarities; a bath temperature
  T = 0.3 (small box, J = ±0.45) within 0.05 %; 20–40 times faster. At κ = 2 with contact heat the
  deciding reverse rung gives the same crossings (3.43 per line) and voltage to four digits, but
  there the explicit scheme is faster.
- `blas_threads` is applied when the implicit solver is built, so scripts that step with `substep!`
  get it too, and `pin_cpu.sh` sets one OpenBLAS thread. On a box with thick padding six OpenBLAS
  threads took six cores and ran slower than one.
- The terminal menu watches only the project's run folders and the ones the user adds
  (`TDGL_TUI_EXTRA`, the `c` key, `--add-dir`); `--help` lists its options and an unknown option is
  an error.
- Printed labels in English (the step limiter, the `v13_diag` line).
- The README and the guide state that a thick buffer carries normal current in parallel with a
  silent sample (no common electrodes), so it is not a closer model of a film in vacuum.
- `conv_by_time` (off by default; on in `:prod`): a resistive point closes once it carries ten
  phase crossings per line after `t_min_GL_res` (the verdict rule), the resistive test is active from
  the first point of a sweep, and a fixed point is not accepted while the second half carries
  crossings. The per-cycle tests depended on the length of a cycle in time.
- Checkpoints carry the link phases of the previous step: a resumed run with substeps is
  bit-identical to the uninterrupted one. Older checkpoints still load.
- `sigma_substeps` (default 1, off): the same substeps for σ, for accuracy studies of larger steps.
  They showed that the production step cannot grow much: in strong flow at κ = 25 the voltage is
  0.16 % off at dt = 0.03 and 3 % off at dt = 0.04, with σ and π each at half their bound. The
  error comes from the field and the links being updated once per step during a phase slip; Strang
  splitting does not reduce it.
- With `cfl_legacy=false`, a warning when σ runs above half its stability bound: there explicit
  Euler is stable but its stiffest mode changes sign every step, and in strong flow at κ = 25 the
  voltage came out 7 % low at the full step.
- `maxwell_implicit` is first order in dt: in a slowly evolving driven state the error at the full
  step is a few per cent in M and halves with `dt_scale=0.5`.
- Checkpoints store the temperature field and the charge residual when they are in use, and a resumed
  run continues with them.
- A sweep warns when `mMax` reserves more than 1 GB for the per-cycle series.
- The geometry preview also draws the cut cells in 3D (`figures/geometry3d.png`).

## 1.0.0 (2026-10-09)

First public release.

**Model.** Two order parameters Ψσ, Ψπ with Josephson coupling, a self-consistent vector potential
and a normal-metal buffer, on a three-dimensional box with a condensation mask f(r).
- The transport current enters through its own Ampère field.
- Γr divides the three terms of the π equation, so it is a ratio of relaxation times and does not
  move the static state.
- Optional, all off by default:
  - a scalar potential by Coulomb projection, with a Thomas–Fermi length and a relaxing residual;
  - interband drag;
  - a temperature field with Joule heating;
  - a bath temperature.

**Numerics.** Link variables on a staggered mesh, gauge Φ = 0 unless the scalar potential is on,
explicit time stepping.
- The kernel is threaded over z planes, with the same result for any thread count.
- `Strict` fixes the order of floating-point operations; `Fast` is about 1.3 times faster.

**Measurement.**
- **Josephson voltmeter:** the gauge-invariant phase along complete transverse lines, unwrapped line
  by line.
- **Convergence:** each point closes as a fixed point or as a stationary limit cycle after a floor
  in physical time.
- **Brackets:** the critical currents come from the crossing-count verdict rule of the methods paper.
- **`Vh_arr`, `Vh2_arr`:** the slopes of the σ and π phases over the second half of each point.
- **`eps_conv_rate`:** a tolerance per unit time instead of per cycle.
- **`Config(:paper)`:** the protocol of the methods paper.
- **The run summary** records the commit, the threads and every `Config` field.

**Tools.**
- Shapes from TOML files and a browser editor.
- A terminal menu that launches and follows runs.
- A shape scout.
- VTK output, and figures of every run.
- Checkpoints after every current point.
