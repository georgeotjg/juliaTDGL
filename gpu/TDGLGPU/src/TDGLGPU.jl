# ============================================================================
#  TDGLGPU — TDGL 2.0 kernels for KernelAbstractions (validated on CUDA and CPU)
#
#  This module follows the CPU solver's equations and integration stages. Dense
#  products use device matrices (cuBLAS on CUDA). Backend arithmetic, reductions
#  and the fast PCG can differ in rounding; test/validate.jl records each case's
#  tolerance and error. Float64 state and the optional Float32 preconditioner
#  match the CPU precision choices. The zero-source PCG update is shared.
#
#      gs = GPUStepper(st, backend)          # st: a TDGL.Stepper of a supported configuration (`supported(st)`)
#      g  = device_state(backend, s)         # s: a TDGL.State
#      gpu_steps!(g, gs, n; H, HJ)           # n steps on the device
#      host_state!(s, g)                     # back into s, for the observables and the protocol of the CPU code
#
#  Implemented: N bands, Euler/RKL/RKC, KWT, rotating frame, implicit/explicit field, insulating PCG (including its fast
#  and Float32 preconditioner paths), sculpted vacuum, regional materials, heat, drag, thermal noise (also KWT/SK-ROCK
#  and regional materials), and two or N normal fluids. CPU configuration restrictions still apply (for example N normal
#  fluids with materials and drag with materials). CUDA evaluates the open-boundary FFT on device; KA-CPU uses FFTW.
#  The open-boundary clock and ramp levels are synchronized at cycle boundaries for checkpoint continuation.
#  The ladder hook accelerates cycles; direct calls to TDGL.step! (including delay confirmation) remain on the CPU.
#  Implementation coverage is distinct from device validation: test/validate.jl records cases, backend and tolerances.
# ============================================================================
module TDGLGPU

using KernelAbstractions, LinearAlgebra
using TDGL
using TDGL: State, Stepper, BandCoef, Grid, SepSolver, PCGSolver
const KA = KernelAbstractions

export GPUStepper, GState, device_state, device_state!, host_state!, gpu_step!, gpu_steps!, supported, enable!, disable!, execution_stats

include("state.jl")
include("implicit.jl")
include("materials_heat_noise.jl")
include("exchange_open.jl")
include("step.jl")

end # module
