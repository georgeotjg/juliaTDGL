# ---------------------------------------------------------------------------
#  what this version runs
# ---------------------------------------------------------------------------
"""
    supported(st) -> (ok::Bool, why::String)

Whether `TDGLGPU` runs the step of this Stepper, and if not the first option it does not have yet.
"""
function supported(st::Stepper)
    st.heat !== nothing && st.heat.h.historical_sweep && return (false, "historical CPU heat sweep")
    if st.qpx !== nothing
        st.qpx isa TDGL.QPExchangeN && st.mt !== nothing && return (false, "N normal fluids with materials")
    end
    (true, "")
end

# ---------------------------------------------------------------------------
#  the state on the device: the fields of TDGL.State, as device arrays
# ---------------------------------------------------------------------------
mutable struct GState{N,C<:AbstractArray{ComplexF64,3},R<:AbstractArray{Float64,3}}
    G::NTuple{N,C}; F::NTuple{N,C}
    θx::R; θy::R; θz::R
    φx::R; φy::R; φz::R
    Ux::C; Uy::C; Uz::C
    Vx::C; Vy::C; Vz::C
    Jx::R; Jy::R; Jz::R
    hx::R; hy::R; hz::R
    bc::Vector{Float64}          # (H, HJ) the outer faces of h hold (NaN: not written on the device yet)
end
const _FIELDS = (:θx, :θy, :θz, :φx, :φy, :φz, :Ux, :Uy, :Uz, :Vx, :Vy, :Vz, :Jx, :Jy, :Jz, :hx, :hy, :hz)

_dev(backend, A::AbstractArray) = (B = KA.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)

"""The state `s` copied to the device of `backend`."""
device_state(backend, s::State{N}) where N =
    GState(ntuple(µ -> _dev(backend, s.G[µ]), N), ntuple(µ -> _dev(backend, s.F[µ]), N),
           (_dev(backend, getfield(s, f)) for f in _FIELDS)..., [NaN, NaN])

"""The state `s` copied into the device state `g` (same sizes)."""
function device_state!(g::GState{N}, s::State{N}) where N
    for µ in 1:N; copyto!(g.G[µ], s.G[µ]); copyto!(g.F[µ], s.F[µ]); end
    for f in _FIELDS; copyto!(getfield(g, f), getfield(s, f)); end
    g.bc .= NaN
    g
end

"""The device state `g` copied back into `s` (every field: the observables and the checkpoints of the CPU code read it)."""
function host_state!(s::State{N}, g::GState{N}) where N
    KA.synchronize(KA.get_backend(g.G[1]))
    for µ in 1:N; copyto!(s.G[µ], g.G[µ]); copyto!(s.F[µ], g.F[µ]); end
    for f in _FIELDS; copyto!(getfield(s, f), getfield(g, f)); end
    s
end

