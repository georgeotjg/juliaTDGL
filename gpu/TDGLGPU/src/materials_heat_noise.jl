# ---------------------------------------------------------------------------
#  materials per region (materials.jl): the material of each node, its coefficient tables, the link weights per band
# ---------------------------------------------------------------------------
struct GMat{N,I,T,R,A,V}
    idx::I                                  # material of each node (UInt8)
    full::NTuple{N,T}; stage::NTuple{N,T}   # per band, (kx, ky, kz, c, ε, β, γ2, cpl) of every material
    ρ::NTuple{N,NTuple{3,R}}                # per band and axis, the link weights (τ included)
    abs::NTuple{N,A}                        # per band, the linear indices of the interior nodes where it is absent
    a::NTuple{N,V}                          # per band, the a of each material (ε = a − θ with the heat model)
    Γ::NTuple{N,V}; γk::NTuple{N,V}         # per band, Γ and γ̃ of each material (the heat source)
    σn::V; DT::V                            # per material, σn and D_T (the heat model; DT empty without it)
end
_tables(backend, t) = (kx=_dev(backend, t.kx), ky=_dev(backend, t.ky), kz=_dev(backend, t.kz), c=_dev(backend, t.c),
                       ε=_dev(backend, t.ε), β=_dev(backend, t.β), γ2=_dev(backend, t.γ2), cpl=_dev(backend, t.cpl))
function GMat(backend, mt)
    N = length(mt.full)
    L = LinearIndices(mt.idx)
    GMat(_dev(backend, mt.idx), ntuple(µ -> _tables(backend, mt.full[µ]), N), ntuple(µ -> _tables(backend, mt.stage[µ]), N),
         ntuple(µ -> ntuple(a -> _dev(backend, mt.ρ[µ][a]), 3), N),
         ntuple(µ -> _dev(backend, Int[L[c] for c in mt.absnodes[µ]]), N),
         ntuple(µ -> _dev(backend, mt.a[µ]), N),
         ntuple(µ -> _dev(backend, [m.bands[µ].Γ for m in mt.models]), N),
         ntuple(µ -> _dev(backend, [m.bands[µ].γkwt for m in mt.models]), N),
         _dev(backend, [m.σn for m in mt.models]), _dev(backend, isempty(mt.DT) ? [0.0] : mt.DT))
end

# _band_row! with materials (one row's body, per node): the node's coefficients, and the link weights ρ in the diffusion
# the node's ε, or a − θ of its material with the heat model (_epsn and _anode of bands.jl)
@inline _epsm(ε, A, m, ::Nothing, i, j, k) = ε
@inline _epsm(ε, A, m, θ, i, j, k) = @inbounds A[m] - θ[i,j,k]
@kernel function _band_mat_kernel!(D, @Const(S), G, µ::Int, @Const(Vx), @Const(Vy), @Const(Vz), @Const(idx), T,
                                   @Const(ρx), @Const(ρy), @Const(ρz), @Const(f), hard::Bool, x1::Int, y1::Int, z1::Int, ::Val{N}, A, θ,
                                   rk::Bool) where N
    I = @index(Global, NTuple)
    i = x1 + I[1]; j = y1 + I[2]; k = z1 + I[3]
    @inbounds begin
        g = S[i,j,k]; fm = f[i,j,k]
        if hard && fm == 0.0
            D[i,j,k] = 0.0 + 0.0im
        else
            m = idx[i,j,k]
            kx, ky, kz, c, ε, β, cpl, γ2 = T.kx[m], T.ky[m], T.kz[m], T.c[m], T.ε[m], T.β[m], T.cpl[m], T.γ2[m]
            vxm = conj(Vx[i-1,j,k]); vym = conj(Vy[i,j-1,k]); vzm = conj(Vz[i,j,k-1])
            vp = Vx[i,j,k]; sp = S[i+1,j,k]; sm = S[i-1,j,k]
            tx = kx*((vp*sp - 2*g) + vxm*sm) + kx*((ρx[i,j,k] - 1)*(vp*sp - g) + (ρx[i-1,j,k] - 1)*(vxm*sm - g))
            vp = Vy[i,j,k]; sp = S[i,j+1,k]; sm = S[i,j-1,k]
            ty = ky*((vp*sp - 2*g) + vym*sm) + ky*((ρy[i,j,k] - 1)*(vp*sp - g) + (ρy[i,j-1,k] - 1)*(vym*sm - g))
            vp = Vz[i,j,k]; sp = S[i,j,k+1]; sm = S[i,j,k-1]
            tz = kz*((vp*sp - 2*g) + vzm*sm) + kz*((ρz[i,j,k] - 1)*(vp*sp - g) + (ρz[i,j,k-1] - 1)*(vzm*sm - g))
            nl = (c*g)*(fm*_epsm(ε, A, m, θ, i, j, k) - β*abs2(g))
            acc = (((g + tx) + ty) + tz) + nl
            for ν in 1:N
                ν == µ || (acc += cpl[ν]*G[ν][i,j,k])
            end
            D[i,j,k] = γ2 > 0 ? (rk ? TDGL.kwt_update_rot(g, acc - g, γ2) : TDGL.kwt_update(g, acc - g, γ2)) : acc
        end
    end
end
# _band_row_vac! with materials: ρ in place of τ, the node's coefficients
@kernel function _band_matvac_kernel!(D, @Const(S), G, µ::Int, @Const(Vx), @Const(Vy), @Const(Vz), @Const(idx), T,
                                      @Const(ρx), @Const(ρy), @Const(ρz), @Const(f), hard::Bool, @Const(vac),
                                      x1::Int, y1::Int, z1::Int, ::Val{N}, A, θ, rk::Bool) where N
    I = @index(Global, NTuple)
    i = x1 + I[1]; j = y1 + I[2]; k = z1 + I[3]
    @inbounds begin
        g = S[i,j,k]; fm = f[i,j,k]
        if vac[i,j,k] || (hard && fm == 0.0)
            D[i,j,k] = 0.0 + 0.0im
        else
            m = idx[i,j,k]
            kx, ky, kz, c, ε, β, cpl, γ2 = T.kx[m], T.ky[m], T.kz[m], T.c[m], T.ε[m], T.β[m], T.cpl[m], T.γ2[m]
            tx = kx*(ρx[i,j,k]*(Vx[i,j,k]*S[i+1,j,k] - g) + ρx[i-1,j,k]*(conj(Vx[i-1,j,k])*S[i-1,j,k] - g))
            ty = ky*(ρy[i,j,k]*(Vy[i,j,k]*S[i,j+1,k] - g) + ρy[i,j-1,k]*(conj(Vy[i,j-1,k])*S[i,j-1,k] - g))
            tz = kz*(ρz[i,j,k]*(Vz[i,j,k]*S[i,j,k+1] - g) + ρz[i,j,k-1]*(conj(Vz[i,j,k-1])*S[i,j,k-1] - g))
            acc = (((g + tx) + ty) + tz) + (c*g)*(fm*_epsm(ε, A, m, θ, i, j, k) - β*abs2(g))
            for ν in 1:N
                ν == µ || (acc += cpl[ν]*G[ν][i,j,k])
            end
            D[i,j,k] = γ2 > 0 ? (rk ? TDGL.kwt_update_rot(g, acc - g, γ2) : TDGL.kwt_update(g, acc - g, γ2)) : acc
        end
    end
end
@kernel function _zero_at_k!(D, @Const(L))
    q = @index(Global, Linear)
    @inbounds D[L[q]] = 0.0 + 0.0im
end
# the supercurrent with materials (_supercurrent_mat!): each band's link weighted by its ρ
@inline function _jlink_mat(G::NTuple{N}, w, ρ, ax, v, i, j, k, i2, j2, k2) where N
    @inbounds begin
        acc = (w[1]*ρ[1][ax][i,j,k])*imag((conj(G[1][i,j,k])*v)*G[1][i2,j2,k2])
        for µ in 2:N
            acc += (w[µ]*ρ[µ][ax][i,j,k])*imag((conj(G[µ][i,j,k])*v)*G[µ][i2,j2,k2])
        end
        acc
    end
end
@kernel function _j3mat_k!(Jx, Jy, Jz, G, @Const(Vx), @Const(Vy), @Const(Vz), wx, wy, wz, ρ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        j >= 2 && k >= 2 && (Jx[i,j,k] = _jlink_mat(G, wx, ρ, 1, Vx[i,j,k], i, j, k, i+1, j, k))
        i >= 2 && k >= 2 && (Jy[i,j,k] = _jlink_mat(G, wy, ρ, 2, Vy[i,j,k], i, j, k, i, j+1, k))
        i >= 2 && j >= 2 && (Jz[i,j,k] = _jlink_mat(G, wz, ρ, 3, Vz[i,j,k], i, j, k, i, j, k+1))
    end
end

# ---------------------------------------------------------------------------
#  Conservative explicit diffusion reads the previous temperature on every link.
#  hf.diag (means of the sources; read by nothing) is not computed on the device.
# ---------------------------------------------------------------------------
@kernel function _tfx_k!(T, x1::Int, x2::Int, y1::Int, z1::Int)
    a, b = @index(Global, NTuple); j = y1 - 1 + a; k = z1 - 1 + b
    @inbounds begin; T[x1, j, k] = T[x1+1, j, k]; T[x2+1, j, k] = T[x2, j, k]; end
end
@kernel function _tfy_k!(T, x1::Int, y1::Int, y2::Int, z1::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; k = z1 - 1 + b
    @inbounds begin; T[i, y1, k] = T[i, y1+1, k]; T[i, y2+1, k] = T[i, y2, k]; end
end
@kernel function _tfz_k!(T, x1::Int, y1::Int, z1::Int, z2::Int)
    a, b = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b
    @inbounds begin; T[i, j, z1] = T[i, j, z1+1]; T[i, j, z2+1] = T[i, j, z2]; end
end
@kernel function _heat_k!(T, @Const(R), G, F, Γ, γk, @Const(f), @Const(θx), @Const(θy), @Const(θz), @Const(φx), @Const(φy), @Const(φz),
                                x1::Int, y1::Int, z1::Int, z2::Int, lo::Int, hi::Int, dx2::Float64, dy2::Float64,
                                dz2::Float64, dt::Float64, invdt2::Float64, cx::Float64, cy::Float64, cz::Float64, DT::Float64,
                                η::Float64, σn::Float64, γb::Float64, θb::Float64, den::Float64, cap::Float64, joule::Bool,
                                ::Val{N}, qj) where N
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        q = R[i,j,k]
        lap = (R[i+1,j,k] - 2q + R[i-1,j,k]) / dx2 + (R[i,j+1,k] - 2q + R[i,j-1,k]) / dy2 +
              (R[i,j,k+1] - 2q + R[i,j,k-1]) / dz2
        dentro = lo < i < hi
        src = 0.0
        if dentro
            src = TDGL._band_heat(Γ[1], γk[1], G[1][i,j,k], F[1][i,j,k], invdt2)
            for µ in 2:N
                src += TDGL._band_heat(Γ[µ], γk[µ], G[µ][i,j,k], F[µ][i,j,k], invdt2)
            end
        end
        if joule
            e2 = 0.0
            if dentro && f[i,j,k] > 0
                ex = 0.5 * (abs2(θx[i-1,j,k] - φx[i-1,j,k]) + abs2(θx[i,j,k] - φx[i,j,k])) * cx
                ey = 0.5 * (abs2(θy[i,j-1,k] - φy[i,j-1,k]) + abs2(θy[i,j,k] - φy[i,j,k])) * cy
                ez = 0.5 * (abs2(θz[i,j,k-1] - φz[i,j,k-1]) + abs2(θz[i,j,k] - φz[i,j,k])) * cz
                e2 = ex + ey + ez
            end
            qq = (qj !== nothing && dentro && f[i,j,k] > 0) ? _qpjoule(qj, i, j, k, dx2, dy2, dz2) : 0.0
            acc = q + dt * (DT * lap + η * ((src + σn * e2) + qq))
        else
            acc = q + dt * (DT * lap + η * src)
        end
        θn = (acc + dt * γb * θb) / den
        θn = θn < 0 ? 0.0 : θn > cap ? cap : θn
        T[i,j,k] = θn
    end
end
# qp_joule of exchange.jl (the heat of the fluids beyond σn|E|²), two fluids and N fluids; dx2 = dx² as the CPU divides
@inline function _qpjoule(qj::NamedTuple{(:δ, :c, :G)}, i, j, k, dx2, dy2, dz2)
    δ = qj.δ
    @inbounds q = 0.5 * ((δ[i+1,j,k] - δ[i,j,k])^2 + (δ[i,j,k] - δ[i-1,j,k])^2) / dx2 +
                  0.5 * ((δ[i,j+1,k] - δ[i,j,k])^2 + (δ[i,j,k] - δ[i,j-1,k])^2) / dy2 +
                  0.5 * ((δ[i,j,k+1] - δ[i,j,k])^2 + (δ[i,j,k] - δ[i,j,k-1])^2) / dz2
    @inbounds qj.c * q + qj.G * δ[i,j,k]^2
end
@inline function _qpjoule(qj::NamedTuple{(:pot, :s, :σn, :Gm)}, i, j, k, dx2, dy2, dz2)
    q = 0.0; pot = qj.pot; N = length(pot)
    @inbounds for b in 1:N
        m = pot[b]
        q += qj.s[b] * (0.5 * ((m[i+1,j,k] - m[i,j,k])^2 + (m[i,j,k] - m[i-1,j,k])^2) / dx2 +
                        0.5 * ((m[i,j+1,k] - m[i,j,k])^2 + (m[i,j,k] - m[i,j-1,k])^2) / dy2 +
                        0.5 * ((m[i,j,k+1] - m[i,j,k])^2 + (m[i,j,k] - m[i,j,k-1])^2) / dz2)
    end
    q *= qj.σn
    @inbounds for b in 1:N, c in b+1:N
        q += qj.Gm[b][c] * (pot[b][i,j,k] - pot[c][i,j,k])^2
    end
    q
end
@inline function _qpjoule(q::NamedTuple{(:δ,:cx,:cy,:cz,:λ,:σ,:splitprod,:j0,:k0)}, i,j,k,dx2,dy2,dz2)
    TDGL._regional_qp_power(q.δ,q.cx,q.cy,q.cz,q.λ,q.σ,q.splitprod,q.j0,q.k0,i,j,k,dx2,dy2,dz2)
end
function _qj(gs)
    q = gs.qp
    q === nothing && return nothing
    if q isa GQP
        v = q.var
        v === nothing && return (δ=q.δ, c=q.σn * prod(q.s), G=q.G)
        return (;q.δ,v.cx,v.cy,v.cz,v.λ,v.σ,splitprod=prod(q.s),q.j0,q.k0)
    end
    (pot=q.μ,s=q.s,σn=q.σn,Gm=q.Gm)
end
# Per-material diffusivities use the harmonic mean on the link.
@inline _hm(a, b) = a == b ? a : 2a * b / (a + b)
@kernel function _heat_mat_k!(T, @Const(R), G, F, @Const(idx), Γt, γt, @Const(σt), @Const(DT), uni::Bool, DTu::Float64, D, σref::Float64,
                              @Const(f), @Const(θx), @Const(θy), @Const(θz), @Const(φx), @Const(φy), @Const(φz),
                              x1::Int, y1::Int, z1::Int, z2::Int, lo::Int, hi::Int, dx2::Float64,
                              dy2::Float64, dz2::Float64, dt::Float64, invdt2::Float64, cx::Float64, cy::Float64, cz::Float64,
                              η::Float64, γb::Float64, θb::Float64, den::Float64, cap::Float64, joule::Bool, ::Val{N}, qj) where N
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds begin
        q = R[i,j,k]
        flux = if uni
            DTu * ((R[i+1,j,k] - 2q + R[i-1,j,k]) / dx2 + (R[i,j+1,k] - 2q + R[i,j-1,k]) / dy2 +
                   (R[i,j,k+1] - 2q + R[i,j,k-1]) / dz2)
        else
            d0 = DT[idx[i,j,k]]
            (_hm(d0, DT[idx[i+1,j,k]]) * (R[i+1,j,k] - q) + _hm(d0, DT[idx[i-1,j,k]]) * (R[i-1,j,k] - q)) / dx2 +
            (_hm(d0, DT[idx[i,j+1,k]]) * (R[i,j+1,k] - q) + _hm(d0, DT[idx[i,j-1,k]]) * (R[i,j-1,k] - q)) / dy2 +
            (_hm(d0, DT[idx[i,j,k+1]]) * (R[i,j,k+1] - q) + _hm(d0, DT[idx[i,j,k-1]]) * (R[i,j,k-1] - q)) / dz2
        end
        m = idx[i,j,k]
        dentro = lo < i < hi
        src = 0.0
        if dentro
            for µ in 1:N
                src += TDGL._band_heat(Γt[µ][m], γt[µ][m], G[µ][i,j,k], F[µ][i,j,k], invdt2)
            end
        end
        if joule
            power = 0.0
            if dentro && f[i,j,k] > 0
                _, power = TDGL._regional_electric(θx,θy,θz,φx,φy,φz,D,i,j,k,cx,cy,cz,σref,σt[m])
            end
            qq = (qj !== nothing && dentro && f[i,j,k] > 0) ? _qpjoule(qj, i, j, k, dx2, dy2, dz2) : 0.0
            acc = q + dt * (flux + η * ((src + power) + qq))
        else
            acc = q + dt * (flux + η * src)
        end
        θn = (acc + dt * γb * θb) / den
        θn = θn < 0 ? 0.0 : θn > cap ? cap : θn
        T[i,j,k] = θn
    end
end
function _temperature_input!(gs)
    T = gs.θ
    (; x1,x2,y1,y2,z1,z2) = gs.st.grid
    _launch(gs, _tfx_k!, (y2 - y1 + 2, z2 - z1 + 2), T, x1, x2, y1, z1)
    _launch(gs, _tfy_k!, (x2 - x1 + 2, z2 - z1 + 2), T, x1, y1, y2, z1)
    _launch(gs, _tfz_k!, (x2 - x1 + 2, y2 - y1 + 2), T, x1, y1, z1, z2)
    _hsync(gs)
    copyto!(gs.previous_temperature,T)
end

function _heat_step_mat!(g::GState{N}, gs) where N
    st = gs.st; hf = st.heat; hp = hf.h; T = gs.θ; gr = st.grid; dt = st.dt; M = gs.mat; mt = st.mt
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    R = _temperature_input!(gs)
    invdt2 = 1 / (dt * dt); dx2 = dx^2; dy2 = dy^2; dz2 = dz^2
    uni = all(==(hp.D_T), mt.DT)
    m = hp.margin; lo = x1 + m; hi = x2 + 1 - m
    D = st.D === nothing ? nothing : (gs.sep isa GPCG ? gs.sep.D : gs.D)
    _launch(gs, _heat_mat_k!, (x2-x1, y2-y1, z2-z1), T, R, g.G, g.F, M.idx, M.Γ, M.γk, M.σn, M.DT, uni, hp.D_T, D, st.model.σn, gs.f, g.θx, g.θy, g.θz, g.φx, g.φy, g.φz,
                         x1, y1, z1, z2, lo, hi, dx2, dy2, dz2, dt, invdt2, invdt2 / dx2, invdt2 / dy2, invdt2 / dz2,
                         hp.eta, hp.gamma_bath, hf.T, 1 + dt * hp.gamma_bath, hp.cap, hp.joule, Val(N), _qj(gs))
    g
end

function _heat_step!(g::GState{N}, gs) where N
    gs.mat === nothing || return _heat_step_mat!(g, gs)
    st = gs.st; hf = st.heat; hp = hf.h; T = gs.θ; gr = st.grid; dt = st.dt
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    R = _temperature_input!(gs)
    invdt2 = 1 / (dt * dt); dx2 = dx^2; dy2 = dy^2; dz2 = dz^2
    Γ = ntuple(µ -> st.model.bands[µ].Γ, N); γk = ntuple(µ -> st.model.bands[µ].γkwt, N)
    m = hp.margin; lo = x1 + m; hi = x2 + 1 - m
    _launch(gs, _heat_k!, (x2-x1, y2-y1, z2-z1), T, R, g.G, g.F, Γ, γk, gs.f, g.θx, g.θy, g.θz, g.φx, g.φy, g.φz,
                x1, y1, z1, z2, lo, hi, dx2, dy2, dz2, dt, invdt2, invdt2 / dx2, invdt2 / dy2, invdt2 / dz2, hp.D_T,
                hp.eta, st.model.σn, hp.gamma_bath, hf.T, 1 + dt * hp.gamma_bath, hp.cap, hp.joule, Val(N), _qj(gs))
    g
end

# ---------------------------------------------------------------------------
#  thermal noise without KWT (noise.jl: noise_kick!, field_kick!).  The draws are those of the seeded stream of the CPU
#  Stepper (st.noise.rng), taken on the host in the order of the CPU loops, so the stream, its checkpoints and its resumption
#  are those of the CPU code; the device adds them with the same arithmetic.
# ---------------------------------------------------------------------------
struct GNoise{C,R}
    hQ::Vector{Array{ComplexF64,3}}; dQ::Vector{C}        # per band: the draws of the nodes (0 where none)
    hφ::NTuple{3,Array{Float64,3}}; dφ::NTuple{3,R}       # the field: the draws of the links
    dθ::Vector{R}                                         # per band: the phase kick δθ of SK-ROCK (noise with KWT on RKC)
    absent::Vector{Any}                                   # with materials: per band, whether each material lacks it (Bool vector)
end
function GNoise(backend, st)
    N = length(st.model.bands); sz = size(st.masks.f)
    hQ = [zeros(ComplexF64, sz) for _ in 1:N]
    (; Nx, Ny, Nz) = st.grid
    hφ = (zeros(Nx, Ny + 1, Nz + 1), zeros(Nx + 1, Ny, Nz + 1), zeros(Nx + 1, Ny + 1, Nz))
    dQ = [_dev(backend, q) for q in hQ]; dφ = map(x -> _dev(backend, x), hφ)
    dθ = [_dev(backend, zeros(sz)) for _ in 1:N]
    ab = st.mt === nothing ? Any[nothing for _ in 1:N] : Any[_dev(backend, Bool[st.mt.absent[m, µ] for m in 1:length(st.mt.models)]) for µ in 1:N]
    GNoise{eltype(dQ),eltype(dφ)}(hQ, dQ, hφ, dφ, dθ, ab)
end
# with materials: the amplitude of the node's material (sqrt(T̃dt/(Γ_m dV)), as _noise_kick_mat!)
@kernel function _kick_mat_k!(F, @Const(G), @Const(Q), @Const(idx), Γt, γt, Tdt::Float64, dV::Float64, x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]
        if ξ != 0
            m = idx[i,j,k]; Γ = Γt[m]; γ2 = γt[m]^2
            if γ2 == 0
                F[i,j,k] += sqrt(Tdt / (Γ * dV)) * ξ
            else                              # _noise_kick_mat!: the polar kick of the node's material
                c = sqrt(Tdt / dV); dr = Tdt / (2dV) * γ2 / Γ; a = sqrt(Tdt / (Γ * dV))
                F[i,j,k] = TDGL._kwt_kick(F[i,j,k], G[i,j,k], ξ, a, c, dr, γ2, Γ, Tdt / (2dV * Γ))
            end
        end
    end
end
# a KWT band after Euler substeps (noise_kick!, γ̃ > 0): the polar kick of _kwt_kick at Ψⁿ
@kernel function _kick_kwt_k!(F, @Const(G), @Const(Q), a::Float64, c::Float64, dr::Float64, γ2::Float64, Γ::Float64, d0::Float64,
                              x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]
        ξ != 0 && (F[i,j,k] = TDGL._kwt_kick(F[i,j,k], G[i,j,k], ξ, a, c, dr, γ2, Γ, d0))
    end
end
@kernel function _kick_k!(F, @Const(Q), a::Float64, x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]
        ξ != 0 && (F[i,j,k] += a * ξ)
    end
end
function _noise_kick!(g::GState{N}, gs) where N
    st = gs.st; nz = st.noise; gr = st.grid; f = st.masks.f; hard = st.hard; vac = st.masks.vac
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    dV = dx * dy * dz; rng = nz.rng
    mt = st.mt
    for µ in 1:N
        Q = gs.nz.hQ[µ]; fill!(Q, 0.0 + 0.0im)
        @inbounds for k in z1+1:z2, j in y1+1:y2, i in x1+1:x2
            (hard && f[i,j,k] == 0.0) && continue
            vac === nothing || vac[i,j,k] && continue
            ξ = complex(randn(rng), randn(rng))
            # a band absent from the node's material takes its two draws and no kick
            (mt === nothing || !mt.absent[mt.idx[i,j,k], µ]) && (Q[i,j,k] = ξ)
        end
        copyto!(gs.nz.dQ[µ], Q)
        if mt === nothing
            Γ = st.model.bands[µ].Γ; γ2 = st.model.bands[µ].γkwt^2
            a = sqrt(nz.T * st.dt / (Γ * dV))
            if γ2 == 0
                _launch(gs, _kick_k!, (x2 - x1, y2 - y1, z2 - z1), g.F[µ], gs.nz.dQ[µ], a, x1, y1, z1)
            else
                c = sqrt(nz.T * st.dt / dV); dr = nz.T * st.dt / (2dV) * γ2 / Γ
                _launch(gs, _kick_kwt_k!, (x2 - x1, y2 - y1, z2 - z1), g.F[µ], g.G[µ], gs.nz.dQ[µ], a, c, dr, γ2, Γ,
                        nz.T * st.dt / (2dV * Γ), x1, y1, z1)
            end
        else
            _launch(gs, _kick_mat_k!, (x2 - x1, y2 - y1, z2 - z1), g.F[µ], g.G[µ], gs.nz.dQ[µ], gs.mat.idx, gs.mat.Γ[µ],
                    gs.mat.γk[µ], nz.T * st.dt, dV, x1, y1, z1)
        end
    end
    g
end
# noise_draw!: every draw of the step before the bands (host, the CPU order); δθ of each KWT band with RKC on the device
@kernel function _qtheta_k!(Qθ, @Const(Q), @Const(G), c::Float64, γ2::Float64, Γ::Float64, x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]; ψ = G[i,j,k]; r2 = abs2(ψ)
        if ξ != 0 && γ2 > 0 && r2 > TDGL._ROT_MIN2
            sk_ = sqrt(1 + γ2 * r2); ρ = sqrt(r2)
            Qθ[i,j,k] = c * imag(conj(ψ / ρ) * ξ) * sqrt(sk_ / Γ) / ρ
        else
            Qθ[i,j,k] = 0.0
        end
    end
end
function _noise_draw!(g::GState{N}, gs) where N
    st = gs.st; nz = st.noise; gr = st.grid; f = st.masks.f; hard = st.hard; vac = st.masks.vac
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    dV = dx * dy * dz; rng = nz.rng; c = sqrt(nz.T * st.dt / dV)
    for µ in 1:N
        Q = gs.nz.hQ[µ]; fill!(Q, 0.0 + 0.0im)
        @inbounds for k in z1+1:z2, j in y1+1:y2, i in x1+1:x2
            (hard && f[i,j,k] == 0.0) && continue
            vac === nothing || vac[i,j,k] && continue
            Q[i,j,k] = complex(randn(rng), randn(rng))
        end
        copyto!(gs.nz.dQ[µ], Q)
        fill!(gs.nz.dθ[µ], 0.0)
        if TDGL._skrock(st, µ)
            if gs.mat === nothing
                b = st.model.bands[µ]
                _launch(gs, _qtheta_k!, (x2 - x1, y2 - y1, z2 - z1), gs.nz.dθ[µ], gs.nz.dQ[µ], g.G[µ], c, b.γkwt^2, b.Γ, x1, y1, z1)
            else
                _launch(gs, _qtheta_mat_k!, (x2 - x1, y2 - y1, z2 - z1), gs.nz.dθ[µ], gs.nz.dQ[µ], g.G[µ], c, gs.mat.idx,
                        gs.mat.γk[µ], gs.mat.Γ[µ], gs.nz.absent[µ], x1, y1, z1)
            end
        end
    end
    g
end
# noise_apply!: what the stages did not take, after the bands
@kernel function _napply_k!(F, @Const(G), @Const(Q), @Const(Qθ), a::Float64, c::Float64, γ2::Float64, Γ::Float64, Tdt::Float64,
                            dV::Float64, x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]
        if ξ != 0
            if γ2 == 0
                F[i,j,k] += a * ξ
            elseif Qθ[i,j,k] != 0.0
                ψ = G[i,j,k]; ρ = abs(ψ); sk = sqrt(1 + γ2 * ρ^2); u = ψ / ρ
                δρ = c * real(conj(u) * ξ) / sqrt(Γ * sk) + Tdt / (2dV * Γ) / (ρ * sk^3)
                aF = abs(F[i,j,k])
                F[i,j,k] = aF > sqrt(TDGL._ROT_MIN2) ? F[i,j,k] * ((aF + δρ) / aF) : F[i,j,k] + u * δρ
            else
                F[i,j,k] = TDGL._kwt_kick(F[i,j,k], G[i,j,k], ξ, a, c, Tdt / (2dV) * γ2 / Γ, γ2, Γ, Tdt / (2dV * Γ))
            end
        end
    end
end
function _noise_apply!(g::GState{N}, gs) where N
    st = gs.st; nz = st.noise; gr = st.grid
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    dV = dx * dy * dz; c = sqrt(nz.T * st.dt / dV)
    for µ in 1:N
        if gs.mat === nothing
            b = st.model.bands[µ]
            _launch(gs, _napply_k!, (x2 - x1, y2 - y1, z2 - z1), g.F[µ], g.G[µ], gs.nz.dQ[µ], gs.nz.dθ[µ],
                    sqrt(nz.T * st.dt / (b.Γ * dV)), c, b.γkwt^2, b.Γ, nz.T * st.dt, dV, x1, y1, z1)
        else
            _launch(gs, _napply_mat_k!, (x2 - x1, y2 - y1, z2 - z1), g.F[µ], g.G[µ], gs.nz.dQ[µ], gs.nz.dθ[µ], gs.mat.idx,
                    gs.mat.γk[µ], gs.mat.Γ[µ], gs.nz.absent[µ], c, nz.T * st.dt, dV, x1, y1, z1)
        end
    end
    g
end
# with materials: δθ and the rest of the kick with the node's material (an absent band: no kick)
@kernel function _qtheta_mat_k!(Qθ, @Const(Q), @Const(G), c::Float64, @Const(idx), γt, Γt, @Const(ab), x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]; m = idx[i,j,k]; γ2 = γt[m]^2; ψ = G[i,j,k]; r2 = abs2(ψ)
        if ξ != 0 && !ab[m] && γ2 > 0 && r2 > TDGL._ROT_MIN2
            sk_ = sqrt(1 + γ2 * r2); ρ = sqrt(r2)
            Qθ[i,j,k] = c * imag(conj(ψ / ρ) * ξ) * sqrt(sk_ / Γt[m]) / ρ
        else
            Qθ[i,j,k] = 0.0
        end
    end
end
@kernel function _napply_mat_k!(F, @Const(G), @Const(Q), @Const(Qθ), @Const(idx), γt, Γt, @Const(ab), c::Float64, Tdt::Float64,
                                dV::Float64, x1::Int, y1::Int, z1::Int)
    p, q, r = @index(Global, NTuple); i = x1 + p; j = y1 + q; k = z1 + r
    @inbounds begin
        ξ = Q[i,j,k]; m = idx[i,j,k]
        if ξ != 0 && !ab[m]
            Γ = Γt[m]; γ2 = γt[m]^2; a = sqrt(Tdt / (Γ * dV))
            if γ2 == 0
                F[i,j,k] += a * ξ
            elseif Qθ[i,j,k] != 0.0
                ψ = G[i,j,k]; ρ = abs(ψ); sk = sqrt(1 + γ2 * ρ^2); u = ψ / ρ
                δρ = c * real(conj(u) * ξ) / sqrt(Γ * sk) + Tdt / (2dV * Γ) / (ρ * sk^3)
                aF = abs(F[i,j,k])
                F[i,j,k] = aF > sqrt(TDGL._ROT_MIN2) ? F[i,j,k] * ((aF + δρ) / aF) : F[i,j,k] + u * δρ
            else
                F[i,j,k] = TDGL._kwt_kick(F[i,j,k], G[i,j,k], ξ, a, c, Tdt / (2dV) * γ2 / Γ, γ2, Γ, Tdt / (2dV * Γ))
            end
        end
    end
end
@kernel function _fkick_k!(φx, φy, φz, @Const(nx), @Const(ny), @Const(nz), ax::Float64, ay::Float64, az::Float64, D)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        j >= 2 && k >= 2 && (φx[i,j,k] += (D === nothing ? ax : ax * sqrt(D[1][i,j,k])) * nx[i,j,k])
        i >= 2 && k >= 2 && (φy[i,j,k] += (D === nothing ? ay : ay * sqrt(D[2][i,j,k])) * ny[i,j,k])
        i >= 2 && j >= 2 && (φz[i,j,k] += (D === nothing ? az : az * sqrt(D[3][i,j,k])) * nz[i,j,k])
    end
end
function _field_kick!(g::GState, gs)
    st = gs.st; rng = st.noise.rng; (; Nx, Ny, Nz, dx, dy, dz) = st.grid
    hx, hy, hz = gs.nz.hφ
    @inbounds for k in 2:Nz, j in 2:Ny, i in 1:Nx; hx[i,j,k] = randn(rng); end
    @inbounds for k in 2:Nz, j in 1:Ny, i in 2:Nx; hy[i,j,k] = randn(rng); end
    @inbounds for k in 1:Nz, j in 2:Ny, i in 2:Nx; hz[i,j,k] = randn(rng); end
    for c in 1:3; copyto!(gs.nz.dφ[c], gs.nz.hφ[c]); end
    c = sqrt(st.noise.T * st.dt / (st.model.σn * dx * dy * dz))
    D = st.D === nothing ? nothing : (gs.sep isa GPCG ? gs.sep.D : gs.D)
    _launch(gs, _fkick_k!, (Nx, Ny, Nz), g.φx, g.φy, g.φz, gs.nz.dφ..., c * dx, c * dy, c * dz, D)
    g
end

