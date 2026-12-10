# Numerical methods and validation in 2.2.0

## Running on a selected backend

Set `backend = "cpu"` in the `[run]` table or pass `--backend cpu` to `gtdgl/scripts/run.jl`. The other choices are `cuda`, `ka-cpu` and `auto`. The CLI option `--require-gpu` selects strict CUDA, including when the input file selects CPU. An explicitly conflicting CLI backend is an error. The CLI override takes precedence over the TOML setting. A saved scheme default supplies the policy when the run file omits it. Existing inputs default to native Julia on CPU. The terminal menu accepts the same four names.

Explicit CUDA and KA-CPU launches require the selected backend to execute every accelerated cycle. Check `output/executions/*.toml` for the actual device, positive backend steps, fallback count, package identity and application manifest. A completed restart with zero work can legitimately record zero steps. For NVIDIA, point `TDGL_CUDA_PROJECT` at an application environment containing CUDA.jl and both local packages. In auto mode the launcher probes CUDA on meshes with at least 13,824 sample cells. This threshold is a policy, and the crossover time depends on the solver, driver and measurement cadence.

## Magnetic field on rectangular cells

The mesh accepts positive `dx`, `dy` and `dz`. Unspecified spacings take the value of `dx`. The link angle in direction α is the vector-potential component multiplied by the spacing hα. Dividing each link angle by hα before applying the transverse projector gives the physical-component equation. In angle coordinates the equivalent inner product has weights 1/hα², up to a common cell volume. Both PCG and its preconditioner use this metric. Checkpoints written by this edition retain all three spacings. For older states the mesh must be recovered from the original run file.

Voxel shapes use the source layer spacings to map physical positions to indices. The exported condensation-factor mask records `dy` when it differs from `dx`. A scalar condensation factor alone cannot distinguish metal from vacuum or identify materials. Preserve the original shape and palette for such runs. The browser editor authors independent x–y–z spacings and preserves physical aspect ratios in its views. The TUI can launch a TOML with all three spacings distinct.

The free-space convolution for an orthorhombic cell uses the time integral of three one-dimensional lattice heat kernels. A local dipole or localized circulating source therefore sees the same seven-point Laplacian as the interior field. The cubic case retains its existing Green table and far-field approximation. The Green-function setup runs on the host. CUDA keeps the subsequent source, padded transforms and boundary curl in VRAM; KA-CPU keeps FFTW. Both ramp levels return to the host at cycle boundaries for checkpointing.

`gtdgl/test/test_orthorhombic.jl` constructs the curl independently by summing oriented plaquettes. It checks the solved equation, its energy identity and the free-space flux for spacings (0.5, 0.4, 0.125). `gpu/TDGLGPU/test/test_ortho_drag.jl` checks rectangular odd grids, repeated reductions and both transpose modes around the middle-axis Float32 dispatch threshold.

## Cut links and QP references

The masked drag operator sums the same forward/backward active bonds used by the diagonal gradient. A cut bond contributes neither mixed energy nor supercurrent. The discrete current and conversion source are derivatives of that energy. The masked graph's per-axis incident degree supplies a conservative Laplacian bound to the sampled drag stability check. This does not turn a uniform linear diagnostic into a nonlinear stability theorem.

A disconnected conducting component without an electric reference has a constant relative-potential null mode. Its source need not be orthogonal to that mode. Construction now checks components and rejects a missing reservoir/exchange reference explicitly. For homogeneous two-fluid boxes, an additional conservative phase-rate bound includes the inverse QP operator acting on the Josephson torque. The rejected-step diagnostic gives an admissible smaller `dt_scale`. Its domain excludes sculpted or regional conductivity; convergence studies remain necessary there and in noisy/nonlinear regimes.

## Dissipation, drag and measured current

A sculpted vacuum cuts condensation and gradient energy at inactive nodes and links. A normal-metal contact can still conduct. On a section, the sum of the reported band supercurrents includes the mixed-gradient contribution. Dividing the mixed current equally between its two bands is a reporting convention. At a cut link, the homogeneous current reconstruction multiplies by the directional mask. Regional stiffness already includes the mask. Film replay uses native CPU steps, scans plaquettes on each sampled plane and retains volumetric frames. Streamlines and film vectors use the port convention. Positive drive corresponds to physical current toward decreasing x.

A rotating band stage uses a smoothed estimate of angular velocity when drag is active. The other bands are held at the start of the field step in laboratory coordinates. At stage time τ each frozen source is represented as exp(−iΩμτ) times its initial value in band μ’s frame, also at the neighbouring nodes. Applying an additional exp(iΩντ) would predict an evolution of a band that the split scheme currently freezes. The sampled coupled spectral radius is a linear stability diagnostic about a uniform state. It can reduce the step or increase RKC damping. It gives no general error bound for a moving vortex or a nonlinear hot spot.

Run `julia --project=gtdgl gtdgl/validation/drag_transport.jl` to compare drive ladders with unequal electrochemical potentials and matched observation windows. At J=2.2 the finite-window mean voltages were 3.6110 (rotating, dt=0.01978) and 3.6067 (laboratory, dt=0.002473). The corresponding net turn rates were 0.58336 and 0.58334 per unit time. The common observed onset bracket was (1.6, 2.2]. Resolving a smaller difference in critical current requires finer current spacing and a longer observation window.

## Accelerated reductions

The device PCG reduces the three weighted Cartesian contributions together. Each workgroup writes a distinct partial sum. The next kernel combines these partial sums before the scalar is read on the host. Tests include incomplete workgroups and repeated dot products. The Float32 middle-axis transform uses strided batched cuBLAS for an inner dimension of at least 40 on supported NVIDIA arrays. The CPU backend keeps its BLAS path. Separate transfer timings from device-resident stepping when estimating the cost of a production run.

## Measurements on a Tesla T4

An earlier benchmark of the two-band 120×60×30 WEDGE sample on a Tesla T4 measured 6.708 ms per batched separable step and 15.348 ms per batched insulating PCG step (nine iterations). The corresponding single-thread CPU times were 79.83 and 439.95 ms. The ratios 11.90 and 28.67 apply to warmed solver steps in that implementation. A full ladder also spends time on transfers, measurements and checkpoints.

Julia 1.13.4, CUDA.jl 6.5.1 and KernelAbstractions 0.10.4 ran the device regressions with fallback disabled. Both grids used spacings (0.5, 0.4, 0.125), drag, QP exchange and unequal conductivity. After five steps the maximum absolute state differences against native CPU were 1.11×10⁻¹⁵ for the 7×5×3 open box and 1.89×10⁻¹⁵ for the 63×31×15 bar. Repeated dot products and both orientations of the middle-axis transforms passed at widths 39 and 41. The regional Joule and two- and three-band drag/QP regressions also passed on this device.

For a 96×48×24 sample with two bands, a copy of the main state transferred 34,244,976 bytes in each direction. Across eleven synchronized warm measurements, median host-to-device and device-to-host times were 8.66 and 8.98 ms respectively. Eight device-resident steps took 29.87 ms per batch. These measurements exclude the transfer of auxiliary solver histories, setup and output. Their relative cost depends on how often the protocol needs the state on the host.

The strict CUDA launcher completed 96 steps. Restarting at the first saved rung of each polarity took 48 additional steps across both ladders, with zero fallback in both runs. The final JLD2 files matched the uninterrupted run byte for byte. This comparison covers the tested input, runtime and device.

The native Julia suite passed 1,088 tests on the Haswell target, including bitwise reference comparisons. The TUI passed 49 checks, Python postprocessing passed seven, the dedicated drag/QP file passed 28, and the browser editor passed ten. Refining a saved rung with heat, open boundaries and insulating PCG reproduced 26 state entries from the uninterrupted trajectory and retained the scheme defaults.

The KA-CPU backend uses POCL. When binding a state it reconstructs both time levels of the complex links from their angles with the stepping kernel. In a notched box four link values reconstructed by host trigonometry differed by up to 6.94×10⁻¹⁸, enough to change the subsequent PCG trajectory. The checkpoint format continues to store angles.

The KA-CPU run initially passed 393 of 402 assertions. All nine failures came from exact checkpoint comparisons. After correcting link reconstruction, the original checkpoint file passed 47 of 47, including the previously failing assertions. Each of the five boundary/physics combinations had zero final state difference. The native suite and the NVIDIA results above were obtained before this KA-CPU-only change.
