# ---------------------------------------------------------------------------
#  the stepper: the CPU Stepper (its coefficients) and the device arrays of the step
# ---------------------------------------------------------------------------
struct GPUStepper{N,B,C,R,S,DD,BF,VA,MA,TH,NZ,QP,OB}
    st::Stepper{N}
    backend::B
    f::R                                   # masks.f
    τx::R; τy::R; τz::R                    # link masks of the supercurrent
    W::C; W2::C                            # stage buffers (W2 empty without RKL)
    L::NTuple{6,C}                         # substep links and their rotation
    Ω::R                                   # rotating frame: the rate of the band being stepped
    cross::Vector{C}
    Ωs::R                                  # with noise: the copy for its low-pass
    Rl::NTuple{3,R}                        # rotating frame: the phase rate of each link over a step
    sep::S                                 # GSep, GPCG (insulating padding) or nothing (explicit field step)
    D::DD                                  # σ_l/σ_n per link for the explicit step with a padding (nothing otherwise)
    bar::BF                                # the bar field on the outer faces, or nothing (slab)
    vac::VA                                # a sculpted sample: its vacuum nodes (Bool), or nothing
    mat::MA                                # materials per region (GMat), or nothing
    θ::TH                                  # the heat model: the temperature field on the device, or nothing
    previous_temperature::TH               # stencil input, allocated once with heat
    nz::NZ                                 # thermal noise: host and device buffers of the draws, or nothing
    qp::QP                                 # two normal fluids (GQP), or nothing
    open::OB                               # the open boundary (GOpen), or nothing
end

"""
    GPUStepper(st, backend) -> GPUStepper

The device arrays of the step of `st` on `backend` (`CUDABackend()`, `CPU()`, …).  Errors when `st` has an option this
version does not run (`supported`). `open_on_device=false` retains the host FFT path
for controlled comparisons; the default selects CUFFT when CUDA is available.
"""
function GPUStepper(st::Stepper{N}, backend; open_on_device::Bool=true) where N
    ok, why = supported(st)
    ok || error("TDGLGPU does not run $why yet (the CPU step does: TDGL.step!)")
    mk = st.masks; ws = st.ws
    sep = st.imp === nothing ? nothing : st.imp isa PCGSolver ? GPCG(backend, st.imp) : GSep(backend, st.imp)
    D = st.imp === nothing && st.D !== nothing ? _d3(backend, st.D) : nothing
    bar = st.bar === nothing ? nothing : map(x -> _dev(backend, x), st.bar)
    vac = mk.vac === nothing ? nothing : _dev(backend, Array{Bool}(mk.vac))
    mat = st.mt === nothing ? nothing : GMat(backend, st.mt)
    θ = st.heat === nothing ? nothing : _dev(backend, st.heat.θ)
    nz = st.noise === nothing ? nothing : GNoise(backend, st)
    qp = st.qpx === nothing ? nothing : st.qpx isa TDGL.QPExchange ? GQP(backend, st.qpx, st.mt) : GQPN(backend, st.qpx)
    ob = st.open === nothing ? nothing : open_on_device ? _make_open(backend, st.open) : GOpen(backend, st.open)
    GPUStepper{N,typeof(backend),typeof(_dev(backend, ws.W)),typeof(_dev(backend, mk.f)),typeof(sep),typeof(D),typeof(bar),typeof(vac),typeof(mat),typeof(θ),typeof(nz),typeof(qp),typeof(ob)}(
        st, backend, _dev(backend, mk.f), _dev(backend, mk.τx), _dev(backend, mk.τy), _dev(backend, mk.τz),
        _dev(backend, ws.W), _dev(backend, ws.W2), ntuple(q -> _dev(backend, ws.L[q]), 6),
        _dev(backend, ws.Ω), map(a -> _dev(backend, a), ws.cross), _dev(backend, ws.Ωs), ntuple(q -> _dev(backend, ws.R[q]), 3), sep, D, bar, vac, mat, θ, isnothing(θ) ? nothing : similar(θ), nz, qp, ob)
end

# a kernel over ndrange on the backend of gs; the CPU backend runs its kernels in order, the host operations (BLAS,
# broadcasts on CPU arrays) wait for them (_hsync); a GPU orders them on its stream
_wg(nd::NTuple{1,Int}) = (256,)
_wg(nd::NTuple{2,Int}) = (32, 8)
_wg(nd::NTuple{3,Int}) = (32, 4, 2)
function _launch(gs, kern, nd, args...)
    all(>(0), nd) || return nothing
    kern(gs.backend, _wg(nd))(args...; ndrange=nd)
    nothing
end
_hsync(gs) = gs.backend isa KA.CPU ? KA.synchronize(gs.backend) : nothing

# ---------------------------------------------------------------------------
#  the bands (bands.jl)
# ---------------------------------------------------------------------------
# _band_row! with one material, no heat field, no drag, no noise: its body
# _drag of bands.jl (the arrays as AbstractArray: on a device they are not Array)
@inline _dragk(::Nothing, G, µ, Vx, Vy, Vz, vxm, vym, vzm, i, j, k, acc) = acc
@inline function _dragk(dr::NTuple{N,NTuple{3,Float64}}, G, µ, Vx, Vy, Vz, vxm, vym, vzm, i, j, k, acc) where N
    @inbounds for ν in 1:N
        ν == µ && continue
        cx, cy, cz = dr[ν]
        P = G[ν]; p = P[i,j,k]
        ex = cx*((Vx[i,j,k]*P[i+1,j,k] - 2*p) + vxm*P[i-1,j,k])
        ey = cy*((Vy[i,j,k]*P[i,j+1,k] - 2*p) + vym*P[i,j-1,k])
        ez = cz*((Vz[i,j,k]*P[i,j,k+1] - 2*p) + vzm*P[i,j,k-1])
        acc += (ex + ey) + ez
    end
    acc
end
@inline _epsk(ε, a, ::Nothing, i, j, k) = ε
@inline _epsk(ε, a, θ, i, j, k) = @inbounds a - θ[i,j,k]
@kernel function _band_kernel!(D, @Const(S), G, µ::Int, @Const(Vx), @Const(Vy), @Const(Vz), cf::BandCoef{N},
                               @Const(f), hard::Bool, x1::Int, y1::Int, z1::Int, a::Float64, θ, dr, rk::Bool) where N
    I = @index(Global, NTuple)
    i = x1 + I[1]; j = y1 + I[2]; k = z1 + I[3]
    kx, ky, kz, c, ε, β, cpl, γ2 = cf.kx, cf.ky, cf.kz, cf.c, cf.ε, cf.β, cf.cpl, cf.γ2
    @inbounds begin
        g = S[i,j,k]; fm = f[i,j,k]
        if hard && fm == 0.0
            D[i,j,k] = 0.0 + 0.0im
        else
            vxm = conj(Vx[i-1,j,k]); vym = conj(Vy[i,j-1,k]); vzm = conj(Vz[i,j,k-1])
            tx = kx*((Vx[i,j,k]*S[i+1,j,k] - 2*g) + vxm*S[i-1,j,k])
            ty = ky*((Vy[i,j,k]*S[i,j+1,k] - 2*g) + vym*S[i,j-1,k])
            tz = kz*((Vz[i,j,k]*S[i,j,k+1] - 2*g) + vzm*S[i,j,k-1])
            nl = (c*g)*(fm*_epsk(ε, a, θ, i, j, k) - β*abs2(g))
            acc = (((g + tx) + ty) + tz) + nl
            for ν in 1:N
                ν == µ || (acc += cpl[ν]*G[ν][i,j,k])
            end
            acc = _dragk(dr, G, µ, Vx, Vy, Vz, vxm, vym, vzm, i, j, k, acc)
            D[i,j,k] = γ2 > 0 ? (rk ? TDGL.kwt_update_rot(g, acc - g, γ2) : TDGL.kwt_update(g, acc - g, γ2)) : acc
        end
    end
end
# _band_row_vac!: a sculpted sample; a vacuum node stays at Ψ = 0 and each neighbour enters with the mask of its link
@kernel function _band_vac_kernel!(D, @Const(S), G, µ::Int, @Const(Vx), @Const(Vy), @Const(Vz), cf::BandCoef{N},
                                   @Const(f), hard::Bool, @Const(vac), @Const(τx), @Const(τy), @Const(τz),
                                   x1::Int, y1::Int, z1::Int, rk::Bool, dr) where N
    I = @index(Global, NTuple)
    i = x1 + I[1]; j = y1 + I[2]; k = z1 + I[3]
    kx, ky, kz, c, ε, β, cpl, γ2 = cf.kx, cf.ky, cf.kz, cf.c, cf.ε, cf.β, cf.cpl, cf.γ2
    @inbounds begin
        g = S[i,j,k]; fm = f[i,j,k]
        if vac[i,j,k] || (hard && fm == 0.0)
            D[i,j,k] = 0.0 + 0.0im
        else
            tx = kx*(τx[i,j,k]*(Vx[i,j,k]*S[i+1,j,k] - g) + τx[i-1,j,k]*(conj(Vx[i-1,j,k])*S[i-1,j,k] - g))
            ty = ky*(τy[i,j,k]*(Vy[i,j,k]*S[i,j+1,k] - g) + τy[i,j-1,k]*(conj(Vy[i,j-1,k])*S[i,j-1,k] - g))
            tz = kz*(τz[i,j,k]*(Vz[i,j,k]*S[i,j,k+1] - g) + τz[i,j,k-1]*(conj(Vz[i,j,k-1])*S[i,j,k-1] - g))
            acc = (((g + tx) + ty) + tz) + (c*g)*(fm*ε - β*abs2(g))
            for ν in 1:N
                ν == µ || (acc += cpl[ν]*G[ν][i,j,k])
            end
            acc = TDGL._drag_masked(dr,G,µ,Vx,Vy,Vz,τx,τy,τz,i,j,k,acc)
            D[i,j,k] = γ2 > 0 ? (rk ? TDGL.kwt_update_rot(g, acc - g, γ2) : TDGL.kwt_update(g, acc - g, γ2)) : acc
        end
    end
end
function _band_pass!(D, S, g::GState{N}, µ::Int, Vx, Vy, Vz, cf::BandCoef, gs, dr=nothing, G=g.G) where N
    gr = gs.st.grid
    nd = (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1)
    if gs.mat !== nothing
        M = gs.mat
        T = cf === gs.st.bcs[µ] ? M.stage[µ] : M.full[µ]      # the divided tables with the stage coefficients, as _band_pass!
        ρx, ρy, ρz = M.ρ[µ]
        if gs.vac === nothing
            _launch(gs, _band_mat_kernel!, nd, D, S, G, µ, Vx, Vy, Vz, M.idx, T, ρx, ρy, ρz, gs.f, gs.st.hard,
                    gr.x1, gr.y1, gr.z1, Val(N), M.a[µ], gs.θ, gs.st.noise !== nothing)
        else
            _launch(gs, _band_matvac_kernel!, nd, D, S, G, µ, Vx, Vy, Vz, M.idx, T, ρx, ρy, ρz, gs.f, gs.st.hard, gs.vac,
                    gr.x1, gr.y1, gr.z1, Val(N), M.a[µ], gs.θ, gs.st.noise !== nothing)
        end
        _launch(gs, _zero_at_k!, (length(M.abs[µ]),), D, M.abs[µ])
    elseif gs.vac === nothing
        _launch(gs, _band_kernel!, nd, D, S, G, µ, Vx, Vy, Vz, cf, gs.f, gs.st.hard, gr.x1, gr.y1, gr.z1,
                gs.st.model.bands[µ].a, gs.θ, dr, gs.st.noise !== nothing)
    else
        _launch(gs, _band_vac_kernel!, nd, D, S, G, µ, Vx, Vy, Vz, cf, gs.f, gs.st.hard, gs.vac, gs.τx, gs.τy, gs.τz,
                gr.x1, gr.y1, gr.z1, gs.st.noise !== nothing, dr)
    end
    D
end

# ghosts!: the covariant Neumann ghosts of one band on the six faces, x, then y, then z (the precedence of the loops)
@kernel function _ghx!(X, @Const(Vx), x1::Int, x2::Int, y1::Int, z1::Int)
    a, b = @index(Global, NTuple); j = y1 - 1 + a; k = z1 - 1 + b
    @inbounds begin
        X[x1,j,k]   = Vx[x1,j,k] * X[x1+1,j,k]
        X[x2+1,j,k] = conj(Vx[x2,j,k]) * X[x2,j,k]
    end
end
@kernel function _ghy!(X, @Const(Vy), x1::Int, y1::Int, y2::Int, z1::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; k = z1 - 1 + b
    @inbounds begin
        X[i,y1,k]   = Vy[i,y1,k] * X[i,y1+1,k]
        X[i,y2+1,k] = conj(Vy[i,y2,k]) * X[i,y2,k]
    end
end
@kernel function _ghz!(X, @Const(Vz), x1::Int, y1::Int, z1::Int, z2::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b
    @inbounds begin
        X[i,j,z1]   = Vz[i,j,z1] * X[i,j,z1+1]
        X[i,j,z2+1] = conj(Vz[i,j,z2]) * X[i,j,z2]
    end
end
function _ghosts!(X, Vx, Vy, Vz, gs)
    (; x1, x2, y1, y2, z1, z2) = gs.st.grid
    _launch(gs, _ghx!, (y2 - y1 + 2, z2 - z1 + 2), X, Vx, x1, x2, y1, z1)
    _launch(gs, _ghy!, (x2 - x1 + 2, z2 - z1 + 2), X, Vy, x1, y1, y2, z1)
    _launch(gs, _ghz!, (x2 - x1 + 2, y2 - y1 + 2), X, Vz, x1, y1, z1, z2)
    X
end

# the link ranges of bands.jl (_rx, _ry, _rz): (origin − 1, lengths)
_rx(gr) = ((gr.x1 - 1, gr.y1 - 1, gr.z1 - 1), (gr.x2 - gr.x1 + 1, gr.y2 - gr.y1 + 2, gr.z2 - gr.z1 + 2))
_ry(gr) = ((gr.x1 - 1, gr.y1 - 1, gr.z1 - 1), (gr.x2 - gr.x1 + 2, gr.y2 - gr.y1 + 1, gr.z2 - gr.z1 + 2))
_rz(gr) = ((gr.x1 - 1, gr.y1 - 1, gr.z1 - 1), (gr.x2 - gr.x1 + 2, gr.y2 - gr.y1 + 2, gr.z2 - gr.z1 + 1))

@kernel function _rotfrac_k!(L, @Const(V), @Const(U), c::Float64, o::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds begin
        v = V[i,j,k]
        q = v * conj(U[i,j,k])
        sf = -imag(q)
        if real(q) > 0 && abs(sf) <= 0.05
            t = (sf + sf*sf*sf/6) * c
            t2 = t*t
            L[i,j,k] = v * complex(1 - t2/2, -t*(1 - t2/6))
        else
            L[i,j,k] = v * cis(angle(q) * c)
        end
    end
end
@kernel function _rot_k!(L, R, @Const(V), @Const(U), n::Int, o::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds begin
        v = V[i,j,k]; L[i,j,k] = v
        q = v * conj(U[i,j,k])
        sf = -imag(q)
        if real(q) > 0 && abs(sf) <= 0.05
            t = (sf + sf*sf*sf/6) / n
            t2 = t*t
            R[i,j,k] = complex(1 - t2/2, -t*(1 - t2/6))
        else
            R[i,j,k] = cis(angle(q) / n)
        end
    end
end
@kernel function _mulby_k!(L, @Const(R), o::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds L[i,j,k] *= R[i,j,k]
end
# _combine_log! (noise with KWT): Y = A exp(μ log(C/A)), the linear combination where |A|² or |C|² is under _ROT_MIN2
@kernel function _combine_log_k!(C, @Const(A), μ::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        p = A[i,j,k]; c = C[i,j,k]
        C[i,j,k] = abs2(p) > TDGL._ROT_MIN2 && abs2(c) > TDGL._ROT_MIN2 ? p * exp(μ * log(c / p)) : μ * c + (1 - μ) * p
    end
end
# _sk_turn!: D ← X e^{i c δθ}
@kernel function _skturn_k!(D, @Const(X), @Const(Q), c::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        q = Q[i,j,k]
        D[i,j,k] = q == 0.0 ? X[i,j,k] : X[i,j,k] * cis(c * q)
    end
end
@kernel function _combine_k!(C, @Const(A), μ::Float64, ν::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds C[i,j,k] = μ * C[i,j,k] + ν * A[i,j,k]
end

_rotfrac3!(Lx, Ly, Lz, g::GState, c, gs) = (gr = gs.st.grid;
    _launch(gs, _rotfrac3_k!, _lnd(gr), Lx, Ly, Lz, g.Vx, g.Vy, g.Vz, g.Ux, g.Uy, g.Uz, c, _lb(gr)...))

# ---------------------------------------------------------------------------
#  the rotating frame (bands.jl, rotframe without noise: no low-pass, the frame term linear)
# ---------------------------------------------------------------------------
const _ROT_MIN2 = TDGL._ROT_MIN2
const _ROT_MAXDT = TDGL._ROT_MAXDT
@kernel function _frate_k!(Ω, C, @Const(Y), h::Float64, wmax::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        y = Y[i,j,k]; a2 = abs2(y)
        w = a2 > _ROT_MIN2 ? clamp(imag(conj(y) * (C[i,j,k] - y)) / (a2 * h), -wmax, wmax) : 0.0
        Ω[i,j,k] = w
        C[i,j,k] -= im * (w * h) * y
    end
end
@kernel function _fx_k!(Ω, x1::Int, x2::Int, y1::Int, z1::Int)
    a, b = @index(Global, NTuple); j = y1 + a; k = z1 + b
    @inbounds begin; Ω[x1,j,k] = Ω[x1+1,j,k]; Ω[x2+1,j,k] = Ω[x2,j,k]; end
end
@kernel function _fy_k!(Ω, x1::Int, y1::Int, y2::Int, z1::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; k = z1 + b
    @inbounds begin; Ω[i,y1,k] = Ω[i,y1+1,k]; Ω[i,y2+1,k] = Ω[i,y2,k]; end
end
@kernel function _fz_k!(Ω, x1::Int, y1::Int, z1::Int, z2::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b
    @inbounds begin; Ω[i,j,z1] = Ω[i,j,z1+1]; Ω[i,j,z2+1] = Ω[i,j,z2]; end
end
@kernel function _frate_only_k!(Ω, @Const(C), @Const(Y), h::Float64, wmax::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        y = Y[i,j,k]; a2 = abs2(y)
        Ω[i,j,k] = a2 > _ROT_MIN2 ? clamp(imag(conj(y) * (C[i,j,k] - y)) / (a2 * h), -wmax, wmax) : 0.0
    end
end
@kernel function _fsmooth_k!(Ω, @Const(T), x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        nb = (T[i+1,j,k] + T[i-1,j,k]) + (T[i,j+1,k] + T[i,j-1,k]) + (T[i,j,k+1] + T[i,j,k-1])
        Ω[i,j,k] = 0.5 * T[i,j,k] + nb / 12
    end
end
@kernel function _fturnback_k!(C, @Const(Ω), h::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds C[i,j,k] *= cis(-(Ω[i,j,k] * h))
end
_ffaces!(Ω, gs) = ((; x1, x2, y1, y2, z1, z2) = gs.st.grid;
    _launch(gs, _fx_k!, (y2 - y1, z2 - z1), Ω, x1, x2, y1, z1);
    _launch(gs, _fy_k!, (x2 - x1 + 2, z2 - z1), Ω, x1, y1, y2, z1);
    _launch(gs, _fz_k!, (x2 - x1 + 2, y2 - y1 + 2), Ω, x1, y1, z1, z2))
# _frame_rate_smooth! (with noise): the rate low-passed by 2 sweeps, the frame term as a rotation
function _frame_rate_smooth!(Ω, C, Y, h::Float64, dt::Float64, gs, passes::Int)
    (; x1, x2, y1, y2, z1, z2) = gs.st.grid
    nd = (x2 - x1, y2 - y1, z2 - z1)
    _launch(gs, _frate_only_k!, nd, Ω, C, Y, h, _ROT_MAXDT / dt, x1, y1, z1)
    _ffaces!(Ω, gs)
    for _ in 1:passes
        _hsync(gs); copyto!(gs.Ωs, Ω)
        _launch(gs, _fsmooth_k!, nd, Ω, gs.Ωs, x1, y1, z1)
        _ffaces!(Ω, gs)
    end
    _launch(gs, _fturnback_k!, nd, C, Ω, h, x1, y1, z1)
    Ω
end
function _frame_rate!(Ω, C, Y, h::Float64, dt::Float64, gs)
    p = TDGL._frame_passes(gs.st)
    p > 0 && return _frame_rate_smooth!(Ω, C, Y, h, dt, gs, p)
    (; x1, x2, y1, y2, z1, z2) = gs.st.grid
    _launch(gs, _frate_k!, (x2 - x1, y2 - y1, z2 - z1), Ω, C, Y, h, _ROT_MAXDT / dt, x1, y1, z1)
    _launch(gs, _fx_k!, (y2 - y1, z2 - z1), Ω, x1, x2, y1, z1)
    _launch(gs, _fy_k!, (x2 - x1 + 2, z2 - z1), Ω, x1, y1, y2, z1)
    _launch(gs, _fz_k!, (x2 - x1 + 2, y2 - y1 + 2), Ω, x1, y1, z1, z2)
    Ω
end
@kernel function _fterm_k!(C, @Const(S), @Const(Ω), h::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds C[i,j,k] -= im * (Ω[i,j,k] * h) * S[i,j,k]
end
_frame_term!(C, S, Ω, h, gs) = (gr = gs.st.grid; nd = (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1);
    gs.st.noise === nothing ? _launch(gs, _fterm_k!, nd, C, S, Ω, h, gr.x1, gr.y1, gr.z1) :
                              _launch(gs, _fturnback_k!, nd, C, Ω, h, gr.x1, gr.y1, gr.z1); C)    # with noise: a rotation
@kernel function _fturn_k!(F, @Const(Ω), dt::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds F[i,j,k] *= cis(Ω[i,j,k] * dt)
end
_frame_turn!(F, Ω, dt, gs) = (gr = gs.st.grid;
    _launch(gs, _fturn_k!, (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1), F, Ω, dt, gr.x1, gr.y1, gr.z1); F)

# Same short series as CPU: complex error <= 2.605e-7 for |a|<=0.05.
@inline _cis(a::Float64) = abs(a) <= 0.05 ? (a2 = a*a; complex(1 - a2/2, a*(1 - a2/6))) : cis(a)
# _frame_links!: L ← L e^{i(ω̂ᵢ₊₁ − ω̂ᵢ)τ}, over the range of the link with the offset d of its far node
@kernel function _flinks_k!(L, @Const(Ω), τ::Float64, o::NTuple{3,Int}, d::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds L[i,j,k] *= _cis((Ω[i+d[1],j+d[2],k+d[3]] - Ω[i,j,k]) * τ)
end
_frame_links!(Lx, Ly, Lz, Ω, τ, gs) = (gr = gs.st.grid; _launch(gs, _flinks3_k!, _lnd(gr), Lx, Ly, Lz, Ω, τ, _lb(gr)...))
@kernel function _lrate_k!(R, @Const(V), @Const(U), @Const(Ω), dt::Float64, o::NTuple{3,Int}, d::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds begin
        q = V[i,j,k] * conj(U[i,j,k]); sf = -imag(q)
        t = real(q) > 0 && abs(sf) <= 0.05 ? -(sf + sf*sf*sf/6) : angle(q)
        R[i,j,k] = t + (Ω[i+d[1],j+d[2],k+d[3]] - Ω[i,j,k]) * dt
    end
end
@kernel function _rotlinks_k!(L, @Const(V), @Const(R), c::Float64, o::NTuple{3,Int})
    a, b, e = @index(Global, NTuple); i = o[1] + a; j = o[2] + b; k = o[3] + e
    @inbounds L[i,j,k] = V[i,j,k] * _cis(R[i,j,k] * c)
end

# ---- the link passes of the three axes in one launch: over x1:x2+1, y1:y2+1, z1:z2+1, the link along x where i ≤ x2,
#      along y where j ≤ y2, along z where k ≤ z2 (the ranges _rx, _ry, _rz); each entry the expression of its pass
@inline function _rotfrac1(V, U, c, i, j, k)
    @inbounds begin
        v = V[i,j,k]; q = v * conj(U[i,j,k]); sf = -imag(q)
        if real(q) > 0 && abs(sf) <= 0.05
            t = (sf + sf*sf*sf/6) * c; t2 = t*t
            v * complex(1 - t2/2, -t*(1 - t2/6))
        else
            v * cis(angle(q) * c)
        end
    end
end
@kernel function _rotfrac3_k!(Lx, Ly, Lz, @Const(Vx), @Const(Vy), @Const(Vz), @Const(Ux), @Const(Uy), @Const(Uz), c::Float64,
                              x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && (Lx[i,j,k] = _rotfrac1(Vx, Ux, c, i, j, k))
        j <= y2 && (Ly[i,j,k] = _rotfrac1(Vy, Uy, c, i, j, k))
        k <= z2 && (Lz[i,j,k] = _rotfrac1(Vz, Uz, c, i, j, k))
    end
end
@inline function _rot1(V, U, n, i, j, k)
    @inbounds begin
        v = V[i,j,k]; q = v * conj(U[i,j,k]); sf = -imag(q)
        if real(q) > 0 && abs(sf) <= 0.05
            t = (sf + sf*sf*sf/6) / n; t2 = t*t
            (v, complex(1 - t2/2, -t*(1 - t2/6)))
        else
            (v, cis(angle(q) / n))
        end
    end
end
@kernel function _rot3_k!(Lx, Ly, Lz, Rx, Ry, Rz, @Const(Vx), @Const(Vy), @Const(Vz), @Const(Ux), @Const(Uy), @Const(Uz), n::Int,
                          x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && ((Lx[i,j,k], Rx[i,j,k]) = _rot1(Vx, Ux, n, i, j, k))
        j <= y2 && ((Ly[i,j,k], Ry[i,j,k]) = _rot1(Vy, Uy, n, i, j, k))
        k <= z2 && ((Lz[i,j,k], Rz[i,j,k]) = _rot1(Vz, Uz, n, i, j, k))
    end
end
@kernel function _mulby3_k!(Lx, Ly, Lz, @Const(Rx), @Const(Ry), @Const(Rz), x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && (Lx[i,j,k] *= Rx[i,j,k])
        j <= y2 && (Ly[i,j,k] *= Ry[i,j,k])
        k <= z2 && (Lz[i,j,k] *= Rz[i,j,k])
    end
end
@kernel function _flinks3_k!(Lx, Ly, Lz, @Const(Ω), τ::Float64, x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && (Lx[i,j,k] *= _cis((Ω[i+1,j,k] - Ω[i,j,k]) * τ))
        j <= y2 && (Ly[i,j,k] *= _cis((Ω[i,j+1,k] - Ω[i,j,k]) * τ))
        k <= z2 && (Lz[i,j,k] *= _cis((Ω[i,j,k+1] - Ω[i,j,k]) * τ))
    end
end
@inline function _lrate1(V, U, Ω, dt, i, j, k, i2, j2, k2)
    @inbounds begin
        q = V[i,j,k] * conj(U[i,j,k]); sf = -imag(q)
        t = real(q) > 0 && abs(sf) <= 0.05 ? -(sf + sf*sf*sf/6) : angle(q)
        t + (Ω[i2,j2,k2] - Ω[i,j,k]) * dt
    end
end
@kernel function _lrate3_k!(Rx, Ry, Rz, @Const(Vx), @Const(Vy), @Const(Vz), @Const(Ux), @Const(Uy), @Const(Uz), @Const(Ω),
                            dt::Float64, x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && (Rx[i,j,k] = _lrate1(Vx, Ux, Ω, dt, i, j, k, i+1, j, k))
        j <= y2 && (Ry[i,j,k] = _lrate1(Vy, Uy, Ω, dt, i, j, k, i, j+1, k))
        k <= z2 && (Rz[i,j,k] = _lrate1(Vz, Uz, Ω, dt, i, j, k, i, j, k+1))
    end
end
@kernel function _rotlinks3_k!(Lx, Ly, Lz, @Const(Vx), @Const(Vy), @Const(Vz), @Const(Rx), @Const(Ry), @Const(Rz), c::Float64,
                               x1::Int, x2::Int, y1::Int, y2::Int, z1::Int, z2::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        i <= x2 && (Lx[i,j,k] = Vx[i,j,k] * _cis(Rx[i,j,k] * c))
        j <= y2 && (Ly[i,j,k] = Vy[i,j,k] * _cis(Ry[i,j,k] * c))
        k <= z2 && (Lz[i,j,k] = Vz[i,j,k] * _cis(Rz[i,j,k] * c))
    end
end
_lnd(gr) = (gr.x2 - gr.x1 + 2, gr.y2 - gr.y1 + 2, gr.z2 - gr.z1 + 2)
_lb(gr) = (gr.x1, gr.x2, gr.y1, gr.y2, gr.z1, gr.z2)

# _band_rkl!: RKL1 or damped RKC1 stages (without the rotating frame, SK-ROCK or the log-polar combination)
function _band_rkl!(g::GState{N}, gs::GPUStepper{N}, µ::Int, ns::Int) where N
    st = gs.st; gr = st.grid
    cf = st.bcs[µ]
    kc = st.rkc === nothing ? nothing : st.rkc[µ]
    if st.extrap
        Lx, Ly, Lz = gs.L[1], gs.L[2], gs.L[3]
        copyto!(Lx, g.Vx); copyto!(Ly, g.Vy); copyto!(Lz, g.Vz)
    else
        Lx, Ly, Lz = g.Vx, g.Vy, g.Vz
    end
    buf = (gs.W, gs.W2, g.F[µ])
    q = kc === nothing ? Float64(ns * (ns + 1) ÷ 2) : kc.q
    dr = TDGL._dragof(st, µ, q)
    rot = st.rotframe; Ω = gs.Ω; h = st.dt / q
    lg = TDGL._logcomb(st, µ); skq = TDGL._skrock(st, µ)
    nd = (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1)
    A = g.G[µ]; B = g.G[µ]; C = buf[1]
    for j in 1:ns
        C = buf[mod1(j, 3)]
        if j == 1 && skq                     # SK-ROCK for the phase (noise.jl): K₁ = E(Ψⁿ e^{iν₁δθ}) e^{i(κ₁−ν₁)δθ}
            Sp = gs.W2; Qθ = gs.nz.dθ[µ]; ν1, κ1 = kc.sk
            _launch(gs, _skturn_k!, nd, Sp, B, Qθ, ν1, gr.x1, gr.y1, gr.z1); _ghosts!(Sp, Lx, Ly, Lz, gs)
            _band_pass!(C, Sp, g, µ, Lx, Ly, Lz, cf, gs, dr)
            rot && _frame_rate!(Ω, C, Sp, h, st.dt, gs)
            _launch(gs, _skturn_k!, nd, C, C, Qθ, κ1 - ν1, gr.x1, gr.y1, gr.z1)
        else
            τ = j == 1 ? 0.0 : st.dt * (kc === nothing ? (j-1)*j/(ns*(ns+1)) : kc.c[j-1])
            G = TDGL._frame_sources!(gs.cross, g.G, µ, Ω, τ)
            _band_pass!(C, B, g, µ, Lx, Ly, Lz, cf, gs, dr, G)
            rot && (j == 1 ? _frame_rate!(Ω, C, B, h, st.dt, gs) : _frame_term!(C, B, Ω, h, gs))
        end
        if rot && j == 1 && st.extrap && ns > 1
            Rx, Ry, Rz = gs.Rl
            _launch(gs, _lrate3_k!, _lnd(gr), Rx, Ry, Rz, g.Vx, g.Vy, g.Vz, g.Ux, g.Uy, g.Uz, Ω, st.dt, _lb(gr)...)
        end
        if j >= 2
            μj, νj = kc === nothing ? ((2j - 1) / j, (1 - j) / j) : (kc.μ[j], kc.ν[j])
            lg ? _launch(gs, _combine_log_k!, nd, C, A, μj, gr.x1, gr.y1, gr.z1) :
                 _launch(gs, _combine_k!, nd, C, A, μj, νj, gr.x1, gr.y1, gr.z1)
        end
        if j < ns
            if st.extrap
                c = kc === nothing ? j * (j + 1) / (ns * (ns + 1)) : kc.c[j]
                if rot
                    Rx, Ry, Rz = gs.Rl
                    _launch(gs, _rotlinks3_k!, _lnd(gr), Lx, Ly, Lz, g.Vx, g.Vy, g.Vz, Rx, Ry, Rz, c, _lb(gr)...)
                else
                    _rotfrac3!(Lx, Ly, Lz, g, c, gs)
                end
            end
            _ghosts!(C, Lx, Ly, Lz, gs)
        end
        A = B; B = C
    end
    C === g.F[µ] || copyto!(g.F[µ], C)
    rot && _frame_turn!(g.F[µ], Ω, st.dt, gs)
    g.F[µ]
end

# _band_substeps!: n Euler substeps (without the rotating frame)
function _band_substeps!(g::GState{N}, gs::GPUStepper{N}, µ::Int, n::Int) where N
    st = gs.st; gr = st.grid
    cf = st.bcs[µ]
    F = g.F[µ]; W = gs.W
    if st.extrap
        Lx, Ly, Lz, Rx, Ry, Rz = gs.L
        _launch(gs, _rot3_k!, _lnd(gr), Lx, Ly, Lz, Rx, Ry, Rz, g.Vx, g.Vy, g.Vz, g.Ux, g.Uy, g.Uz, n, _lb(gr)...)
    else
        Lx, Ly, Lz = g.Vx, g.Vy, g.Vz
    end
    src = g.G[µ]
    dr = TDGL._dragof(st, µ, n)
    rot = st.rotframe; Ω = gs.Ω; h = st.dt / n
    for m in 1:n
        dst = iseven(n - m) ? F : W
        G = TDGL._frame_sources!(gs.cross, g.G, µ, Ω, (m-1)*h)
        _band_pass!(dst, src, g, µ, Lx, Ly, Lz, cf, gs, dr, G)
        rot && (m == 1 ? _frame_rate!(Ω, dst, src, h, st.dt, gs) : _frame_term!(dst, src, Ω, h, gs))
        if m < n
            if st.extrap
                _launch(gs, _mulby3_k!, _lnd(gr), Lx, Ly, Lz, Rx, Ry, Rz, _lb(gr)...)
            end
            rot && _frame_links!(Lx, Ly, Lz, Ω, h, gs)
            _ghosts!(dst, Lx, Ly, Lz, gs)
        end
        src = dst
    end
    rot && _frame_turn!(F, Ω, st.dt, gs)
    F
end

function _update_bands!(g::GState{N}, gs::GPUStepper{N}) where N
    st = gs.st
    for µ in 1:N
        n = st.nsub[µ]
        if st.rkl[µ] > 0
            _band_rkl!(g, gs, µ, st.rkl[µ])
        elseif n == 1
            _band_pass!(g.F[µ], g.G[µ], g, µ, g.Vx, g.Vy, g.Vz, st.bc[µ], gs, TDGL._dragof(st, µ, 1))
            if st.rotframe
                _frame_rate!(gs.Ω, g.F[µ], g.G[µ], st.dt, st.dt, gs)
                _frame_turn!(g.F[µ], gs.Ω, st.dt, gs)
            end
        else
            _band_substeps!(g, gs, µ, n)
        end
    end
    g
end

# ---------------------------------------------------------------------------
#  the field (field.jl)
# ---------------------------------------------------------------------------
@inline _jdragk(::Nothing, G, v, i, j, k, i2, j2, k2, acc) = acc
@inline function _jdragk(ν::NTuple{N,NTuple{N,Float64}}, G, v, i, j, k, i2, j2, k2, acc) where N
    @inbounds for µ in 1:N, η in µ+1:N
        c = ν[µ][η]
        c == 0.0 && continue
        acc += c*(imag((conj(G[µ][i,j,k])*v)*G[η][i2,j2,k2]) + imag((conj(G[η][i,j,k])*v)*G[µ][i2,j2,k2]))
    end
    acc
end
@inline function _jlink(G::NTuple{N}, w, v, i, j, k, i2, j2, k2, ν=nothing) where N
    @inbounds begin
        acc = w[1]*imag((conj(G[1][i,j,k])*v)*G[1][i2,j2,k2])
        for µ in 2:N
            acc += w[µ]*imag((conj(G[µ][i,j,k])*v)*G[µ][i2,j2,k2])
        end
        _jdragk(ν, G, v, i, j, k, i2, j2, k2, acc)
    end
end
@kernel function _jx_k!(Jx, G, @Const(Vx), w)
    i, a, b = @index(Global, NTuple); j = a + 1; k = b + 1
    @inbounds Jx[i,j,k] = _jlink(G, w, Vx[i,j,k], i, j, k, i+1, j, k)
end
@kernel function _jy_k!(Jy, G, @Const(Vy), w)
    a, j, b = @index(Global, NTuple); i = a + 1; k = b + 1
    @inbounds Jy[i,j,k] = _jlink(G, w, Vy[i,j,k], i, j, k, i, j+1, k)
end
@kernel function _jz_k!(Jz, G, @Const(Vz), w)
    a, b, k = @index(Global, NTuple); i = a + 1; j = b + 1
    @inbounds Jz[i,j,k] = _jlink(G, w, Vz[i,j,k], i, j, k, i, j, k+1)
end
# the three components in one launch over the union of their ranges (each entry the same expression)
@kernel function _j3_k!(Jx, Jy, Jz, G, @Const(Vx), @Const(Vy), @Const(Vz), wx, wy, wz, ν)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        j >= 2 && k >= 2 && (Jx[i,j,k] = _jlink(G, wx, Vx[i,j,k], i, j, k, i+1, j, k, ν))
        i >= 2 && k >= 2 && (Jy[i,j,k] = _jlink(G, wy, Vy[i,j,k], i, j, k, i, j+1, k, ν))
        i >= 2 && j >= 2 && (Jz[i,j,k] = _jlink(G, wz, Vz[i,j,k], i, j, k, i, j, k+1, ν))
    end
end
function _supercurrent!(g::GState, gs)
    (; Nx, Ny, Nz) = gs.st.grid; wx, wy, wz = gs.st.wa
    if gs.mat === nothing
        _launch(gs, _j3_k!, (Nx, Ny, Nz), g.Jx, g.Jy, g.Jz, g.G, g.Vx, g.Vy, g.Vz, wx, wy, wz, gs.st.dragν)
    else
        _launch(gs, _j3mat_k!, (Nx, Ny, Nz), g.Jx, g.Jy, g.Jz, g.G, g.Vx, g.Vy, g.Vz, wx, wy, wz, gs.mat.ρ)
    end
    g
end

@kernel function _phx_k!(φx, @Const(θx), @Const(Jx), @Const(τx), @Const(hy), @Const(hz), d1::Float64, sxy::Float64, sxz::Float64)
    i, a, b = @index(Global, NTuple); j = a + 1; k = b + 1
    @inbounds φx[i,j,k] = ((θx[i,j,k] + (d1*τx[i,j,k])*Jx[i,j,k]) - sxy*(hz[i,j,k] - hz[i,j-1,k])) + sxz*(hy[i,j,k] - hy[i,j,k-1])
end
@kernel function _phy_k!(φy, @Const(θy), @Const(Jy), @Const(τy), @Const(hx), @Const(hz), d1::Float64, syz::Float64, syx::Float64)
    a, j, b = @index(Global, NTuple); i = a + 1; k = b + 1
    @inbounds φy[i,j,k] = ((θy[i,j,k] + (d1*τy[i,j,k])*Jy[i,j,k]) - syz*(hx[i,j,k] - hx[i,j,k-1])) + syx*(hz[i,j,k] - hz[i-1,j,k])
end
@kernel function _phz_k!(φz, @Const(θz), @Const(Jz), @Const(τz), @Const(hx), @Const(hy), d1::Float64, szx::Float64, szy::Float64)
    a, b, k = @index(Global, NTuple); i = a + 1; j = b + 1
    @inbounds φz[i,j,k] = ((θz[i,j,k] + (d1*τz[i,j,k])*Jz[i,j,k]) - szx*(hy[i,j,k] - hy[i-1,j,k])) + szy*(hx[i,j,k] - hx[i,j-1,k])
end
@kernel function _ph3_k!(φx, φy, φz, @Const(θx), @Const(θy), @Const(θz), @Const(Jx), @Const(Jy), @Const(Jz),
                         @Const(τx), @Const(τy), @Const(τz), @Const(hx), @Const(hy), @Const(hz), fc)
    i, j, k = @index(Global, NTuple)
    d1, sxy, sxz, syx, syz, szx, szy = fc.d1, fc.sxy, fc.sxz, fc.syx, fc.syz, fc.szx, fc.szy
    @inbounds begin
        j >= 2 && k >= 2 &&
            (φx[i,j,k] = ((θx[i,j,k] + (d1*τx[i,j,k])*Jx[i,j,k]) - sxy*(hz[i,j,k] - hz[i,j-1,k])) + sxz*(hy[i,j,k] - hy[i,j,k-1]))
        i >= 2 && k >= 2 &&
            (φy[i,j,k] = ((θy[i,j,k] + (d1*τy[i,j,k])*Jy[i,j,k]) - syz*(hx[i,j,k] - hx[i,j,k-1])) + syx*(hz[i,j,k] - hz[i-1,j,k]))
        i >= 2 && j >= 2 &&
            (φz[i,j,k] = ((θz[i,j,k] + (d1*τz[i,j,k])*Jz[i,j,k]) - szx*(hy[i,j,k] - hy[i-1,j,k])) + szy*(hx[i,j,k] - hx[i,j-1,k]))
    end
end
function _field_increment!(g::GState, gs)
    (; Nx, Ny, Nz) = gs.st.grid
    _launch(gs, _ph3_k!, (Nx, Ny, Nz), g.φx, g.φy, g.φz, g.θx, g.θy, g.θz, g.Jx, g.Jy, g.Jz, gs.τx, gs.τy, gs.τz,
            g.hx, g.hy, g.hz, gs.st.fc)
    g
end

@kernel function _ux_k!(Ux, @Const(φx))
    i, a, b = @index(Global, NTuple); j = a + 1; k = b + 1
    @inbounds Ux[i,j,k] = cis(-φx[i,j,k])
end
@kernel function _uy_k!(Uy, @Const(φy))
    a, j, b = @index(Global, NTuple); i = a + 1; k = b + 1
    @inbounds Uy[i,j,k] = cis(-φy[i,j,k])
end
@kernel function _uz_k!(Uz, @Const(φz))
    a, b, k = @index(Global, NTuple); i = a + 1; j = b + 1
    @inbounds Uz[i,j,k] = cis(-φz[i,j,k])
end
@kernel function _u3_k!(Ux, Uy, Uz, @Const(φx), @Const(φy), @Const(φz))
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        j >= 2 && k >= 2 && (Ux[i,j,k] = cis(-φx[i,j,k]))
        i >= 2 && k >= 2 && (Uy[i,j,k] = cis(-φy[i,j,k]))
        i >= 2 && j >= 2 && (Uz[i,j,k] = cis(-φz[i,j,k]))
    end
end
function _links!(g::GState, gs)
    (; Nx, Ny, Nz) = gs.st.grid
    _launch(gs, _u3_k!, (Nx, Ny, Nz), g.Ux, g.Uy, g.Uz, g.φx, g.φy, g.φz)
    g
end

@kernel function _hx_k!(hx, @Const(φy), @Const(φz), dydz::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hx[i,j,k] = ((φz[i,j+1,k] - φz[i,j,k]) - φy[i,j,k+1] + φy[i,j,k]) / dydz
end
@kernel function _hy_k!(hy, @Const(φx), @Const(φz), dzdx::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hy[i,j,k] = ((φx[i,j,k+1] - φx[i,j,k]) - φz[i+1,j,k] + φz[i,j,k]) / dzdx
end
@kernel function _hz_k!(hz, @Const(φx), @Const(φy), dxdy::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hz[i,j,k] = ((φy[i+1,j,k] - φy[i,j,k]) - φx[i,j+1,k] + φx[i,j,k]) / dxdy
end
# hx on i 2:Nx, j 2:Ny-1, k 2:Nz-1; hy on i 2:Nx-1, j 2:Ny, k 2:Nz-1; hz on i 2:Nx-1, j 2:Ny-1, k 2:Nz: one launch over
# i, j, k in 2:Nx, 2:Ny, 2:Nz with the guards (the same as the CPU's three loops; also _apply_A! of the PCG)
@kernel function _h3_k!(hx, hy, hz, @Const(φx), @Const(φy), @Const(φz), Nx::Int, Ny::Int, Nz::Int,
                        dydz::Float64, dzdx::Float64, dxdy::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds begin
        j <= Ny - 1 && k <= Nz - 1 && (hx[i,j,k] = ((φz[i,j+1,k] - φz[i,j,k]) - φy[i,j,k+1] + φy[i,j,k]) / dydz)
        i <= Nx - 1 && k <= Nz - 1 && (hy[i,j,k] = ((φx[i,j,k+1] - φx[i,j,k]) - φz[i+1,j,k] + φz[i,j,k]) / dzdx)
        i <= Nx - 1 && j <= Ny - 1 && (hz[i,j,k] = ((φy[i+1,j,k] - φy[i,j,k]) - φx[i,j+1,k] + φx[i,j,k]) / dxdy)
    end
end
function _curl_h!(g::GState, gs)
    (; Nx, Ny, Nz, dx, dy, dz) = gs.st.grid
    _launch(gs, _h3_k!, (Nx - 1, Ny - 1, Nz - 1), g.hx, g.hy, g.hz, g.φx, g.φy, g.φz, Nx, Ny, Nz, dy*dz, dz*dx, dx*dy)
    g
end

# field_bc! as the broadcasts of field.jl, in its order; the loops over the bar's profile as one broadcast each (the same
# set of entries, the same arithmetic)
# The faces it writes are never written by the rest of the step (curl_h! writes the interior of h only), and what it writes
# depends on H and HJ only: when they are those of the last step the faces already hold it, and it is skipped (exact).
function _field_bc!(g::GState, gs, H::Float64, HJ::Float64)
    gs.open === nothing && g.bc[1] == H && g.bc[2] == HJ && return g      # (the open boundary ramps its faces every step)
    g.bc[1] = H; g.bc[2] = HJ
    (; Nx, Ny, Nz) = gs.st.grid
    hx, hy, hz = g.hx, g.hy, g.hz
    _hsync(gs)
    @views begin
        hz[:, :, 1] .= H; hz[:, :, Nz+1] .= H
        hz[1, :, :] .= H; hz[Nx, :, :] .= H
        hz[:, 1, :] .= H; hz[:, Ny, :] .= H
        hx[1, :, :] .= 0.0; hx[Nx+1, :, :] .= 0.0
        hx[:, 1, :] .= 0.0; hx[:, Ny, :] .= 0.0
        hy[:, 1, :] .= 0.0; hy[:, Ny+1, :] .= 0.0
        b = gs.bar
        if b === nothing
            hy[:, :, 1] .= -HJ; hy[:, :, Nz] .= +HJ
        else
            for (c, k) in enumerate((1, Nz))
                hy[:, :, k] .= HJ .* reshape(b.hy_z[:, c], 1, Ny + 1)
            end
            for (c, j) in enumerate((1, Ny+1))
                hy[:, j, 1:Nz] .= HJ .* reshape(b.hy_y[c, :], 1, Nz)
            end
            for (c, k) in enumerate((1, Nz+1))
                hz[:, 1:Ny, k] .= H .+ HJ .* reshape(b.hz_z[:, c], 1, Ny)
            end
            for (c, j) in enumerate((1, Ny))
                hz[:, j, :] .= H .+ HJ .* reshape(b.hz_y[c, :], 1, Nz + 1)
            end
            for i in (1, Nx)
                hz[i, 1:Ny, :] .= H .+ HJ .* b.hz_x
            end
            for i in (1, Nx)
                hy[i, 1:Ny+1, 1:Nz] .= HJ .* b.hy_x
            end
            gs.open === nothing || _open_add!(g, gs)
        end
    end
    g
end

@kernel function _zero_vac_k!(F, @Const(vac))
    i = @index(Global, Linear)
    @inbounds vac[i] && (F[i] = 0.0 + 0.0im)
end
function _neumann!(g::GState{N}, gs) where N
    for µ in 1:N
        _ghosts!(g.F[µ], g.Ux, g.Uy, g.Uz, gs)
    end
    if gs.vac !== nothing          # a sculpted sample: the ghosts of its vacuum on the faces are vacuum too
        for µ in 1:N
            _launch(gs, _zero_vac_k!, (length(g.F[µ]),), g.F[µ], gs.vac)
        end
    end
    g
end

function _advance!(g::GState{N}, gs) where N
    (; x1, x2, y1, y2, z1, z2) = gs.st.grid
    _hsync(gs)
    for µ in 1:N
        @views g.G[µ][x1:x2+1, y1:y2+1, z1:z2+1] .= g.F[µ][x1:x2+1, y1:y2+1, z1:z2+1]
    end
    g.θx, g.φx = g.φx, g.θx
    g.θy, g.φy = g.φy, g.θy
    g.θz, g.φz = g.φz, g.θz
    g.Vx, g.Ux = g.Ux, g.Vx
    g.Vy, g.Uy = g.Uy, g.Vy
    g.Vz, g.Uz = g.Uz, g.Vz
    g
end

# ---------------------------------------------------------------------------
#  the step (step.jl)
# ---------------------------------------------------------------------------
"""
    gpu_step!(g, gs; H, HJ) -> g

One step of `TDGL.step!` on the device: bands, supercurrent, field increment, implicit solve, links, curl, field
boundary, Neumann ghosts, advance.
"""
function gpu_step!(g::GState{N}, gs::GPUStepper{N}; H::Float64, HJ::Float64) where N
    gs.open === nothing || _open_update!(g, gs, HJ)
    gs.qp === nothing || (gs.qp isa GQP ? _qp_potential!(g, gs) : _qpN_potential!(g, gs))
    sk = gs.nz !== nothing && !isempty(gs.st.ws.Qξ)        # noise on a KWT band with RKC stages: the draws before the bands
    sk && _noise_draw!(g, gs)
    _update_bands!(g, gs)
    # Same intrinsic F − G and previously computed potentials as the CPU step.
    gs.θ === nothing || _heat_step!(g, gs)
    gs.qp === nothing || (gs.qp isa GQP ? _qp_turn!(g, gs) : _qpN_turn!(g, gs))
    gs.nz === nothing || (sk ? _noise_apply!(g, gs) : _noise_kick!(g, gs))
    _supercurrent!(g, gs)
    _field_increment!(g, gs)
    gs.nz !== nothing && gs.st.noise.field && _field_kick!(g, gs)
    if gs.sep !== nothing
        _implicit_curl!(g, gs.sep, gs)
    elseif gs.D !== nothing
        _scale_increment!(g, gs.D, gs)
    end
    _links!(g, gs)
    _curl_h!(g, gs)
    _field_bc!(g, gs, H, HJ)
    _neumann!(g, gs)
    _advance!(g, gs)
    g
end

"""`n` steps on the device, then a synchronisation."""
function gpu_steps!(g::GState, gs::GPUStepper, n::Integer; H::Float64, HJ::Float64)
    for _ in 1:n
        gpu_step!(g, gs; H=H, HJ=HJ)
    end
    gs.open === nothing || _open_down!(gs)
    KA.synchronize(gs.backend)
    g
end

# ---------------------------------------------------------------------------
#  a whole run on the device: the cycles of TDGL's ladders (TDGL.STEPS)
# ---------------------------------------------------------------------------
const _LAST = Ref{Any}(nothing)      # (stepper, its GPUStepper or nothing) of the last cycle
const _DEV = Ref{Any}(nothing)       # (host state, its device state)
const _FALLBACK = Ref(:cpu)
const _BACKEND_NAME = Ref("")
const _BACKEND_CYCLES = Ref(0)
const _BACKEND_STEPS = Ref(0)
const _CPU_CYCLES = Ref(0)
const _CPU_STEPS = Ref(0)

"""Counts for the last enabled backend; KA-CPU is named explicitly. Kept after disable!."""
execution_stats() = (backend=_BACKEND_NAME[], backend_cycles=_BACKEND_CYCLES[], backend_steps=_BACKEND_STEPS[],
                     cpu_fallback_cycles=_CPU_CYCLES[], cpu_fallback_steps=_CPU_STEPS[])

function _unsupported(why)
    _FALLBACK[] === :error && throw(ArgumentError("TDGLGPU: $why is unsupported; CPU fallback is disabled"))
    @warn "TDGLGPU: $why is unsupported; this stepper runs on the CPU"
end

"""
    enable!(backend; fallback=:cpu)

Every ladder of TDGL (`ladder`, `run_config`, `scripts/run.jl`, the refinements) steps its cycles on `backend`: the state is
copied to the device, stepped `lMax` times there, and copied back for the measurements, the verdicts and the checkpoints,
which stay those of the CPU code. An unsupported Stepper uses CPU with a warning, or throws with `fallback=:error`.
Enabling a backend starts a fresh device cache and execution counter. The hook is process-global: use separate processes
for concurrent ladders. `disable!()` restores the CPU loop; `execution_stats()` retains the counters.
"""
function enable!(backend; fallback::Symbol=:cpu)
    fallback in (:cpu, :error) || throw(ArgumentError("fallback must be :cpu or :error"))
    _LAST[] = nothing; _DEV[] = nothing
    _FALLBACK[] = fallback
    _BACKEND_NAME[] = backend isa KA.CPU ? "KA-CPU" : string(typeof(backend))
    _BACKEND_CYCLES[] = 0; _BACKEND_STEPS[] = 0; _CPU_CYCLES[] = 0; _CPU_STEPS[] = 0
    TDGL.STEPS[] = (s, st, n; H, HJ) -> _gpu_cycle!(backend, s, st, n; H=H, HJ=HJ)
    nothing
end
disable!() = (TDGL.STEPS[] = nothing; _LAST[] = nothing; _DEV[] = nothing; nothing)

function _gpu_cycle!(backend, s::State, st::Stepper, n::Int; H::Float64, HJ::Float64)
    if _LAST[] === nothing || _LAST[][1] !== st
        ok, why = supported(st)
        ok || _unsupported(why)
        _LAST[] = (st, ok ? GPUStepper(st, backend) : nothing)
        _DEV[] = nothing
    end
    gs = _LAST[][2]
    if gs === nothing
        for _ in 1:n; step!(s, st; H=H, HJ=HJ); end
        _CPU_CYCLES[] += 1; _CPU_STEPS[] += n
        return s
    end
    if _DEV[] === nothing || _DEV[][1] !== s || size(_DEV[][2].G[1]) != size(s.G[1])
        g = device_state(backend, s)
        if backend isa KA.CPU
            # JLD2 stores link angles. POCL and host cis can differ by an ulp.
            # Seed both time levels with the same kernel used by subsequent steps.
            (; Nx, Ny, Nz) = st.grid
            _launch(gs, _u3_k!, (Nx, Ny, Nz), g.Vx, g.Vy, g.Vz, g.θx, g.θy, g.θz)
            _links!(g, gs)
            _hsync(gs)
        end
        _DEV[] = (s, g)
    else
        device_state!(_DEV[][2], s)
    end
    g = _DEV[][2]
    gs.sep isa GPCG && _pcg_up!(gs.sep, st.imp)
    gs.θ === nothing || copyto!(gs.θ, st.heat.θ)          # the protocol reads θ (the cut 'T') and the checkpoints hold it
    gs.open === nothing || _open_up!(gs)                  # the ramp of the open boundary (the checkpoints hold it on the host)
    gpu_steps!(g, gs, n; H=H, HJ=HJ)
    gs.sep isa GPCG && _pcg_down!(st.imp, gs.sep)
    gs.θ === nothing || copyto!(st.heat.θ, gs.θ)
    if gs.qp isa GQP                                      # the potentials of the last step, for what reads them on the host
        copyto!(st.qpx.δ, gs.qp.δ)
    elseif gs.qp !== nothing
        for µ in eachindex(st.qpx.μ); copyto!(st.qpx.μ[µ], gs.qp.μ[µ]); end
    end
    host_state!(s, g)
    _BACKEND_CYCLES[] += 1; _BACKEND_STEPS[] += n
    s
end

