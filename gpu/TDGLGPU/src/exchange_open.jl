# ---------------------------------------------------------------------------
#  two normal fluids (exchange.jl: qp_potential!, qp_turn!) of a two-band model with one material: the conversion of each
#  band on the block (TDGL._conv, its body), the separable Helmholtz solve of δ (the dense products of _tx3!, the division
#  by the modes), δ on the nodes, and each band turned by e^{−iμ_µ dt}
# ---------------------------------------------------------------------------
struct GQP{M,V,R,CG,VR,GT}
    Vx::M; Wx::M; ex::V; Vy::M; Wy::M; ey::V; Vz::M; Wz::M; ez::V
    δ::R; S::R; T1::R; T2::R
    s::NTuple{2,Float64}; σn::Float64; λ0::Float64; j0::Int; k0::Int
    cg::CG                                  # a sculpted sample: the CG of the δ equation (GQPCG), or nothing
    G::Float64                              # the exchange conductance (the Joule heat of the exchange)
    var::VR                                 # materials with σn, λ or a one-fluid region by node (GQPVar), or nothing
    γt::GT                                  # materials: per band, the Josephson row of each material (the conversion), or nothing
end
GQP(backend, q, mt=nothing) = GQP(_dev(backend, q.Vx), _dev(backend, q.Wx), _dev(backend, q.ex), _dev(backend, q.Vy), _dev(backend, q.Wy),
                      _dev(backend, q.ey), _dev(backend, q.Vz), _dev(backend, q.Wz), _dev(backend, q.ez), _dev(backend, q.δ),
                      _dev(backend, q.S), _dev(backend, q.T1), _dev(backend, q.T2), q.s, q.σn, q.λ0, q.ps.j0, q.ps.k0,
                      q.ps.cond === nothing ? nothing : GQPCG(backend, q.ps), q.G,
                      q.var === nothing ? nothing : GQPVar(backend, q.var, q.ps),
                      mt === nothing ? nothing : ntuple(µ -> _dev(backend, [Tuple(m.γ[µ]) for m in mt.models]), 2))
@kernel function _conv_k!(S, G, g1, g2, γ1, γ2, dragν, @Const(Vx), @Const(Vy), @Const(Vz), @Const(τx), @Const(τy), @Const(τz),
                          rx2::Float64, ry2::Float64, rz2::Float64, s1::Float64, s2::Float64, x1::Int, y1::Int, z1::Int,
                          j0::Int, k0::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        c1 = TDGL._conv(G, 1, g1, γ1, dragν, Vx, Vy, Vz, τx, τy, τz, i, j, k, rx2, ry2, rz2)
        c2 = TDGL._conv(G, 2, g2, γ2, dragν, Vx, Vy, Vz, τx, τy, τz, i, j, k, rx2, ry2, rz2)
        S[i-1, j-j0, k-k0] = c2 / s2 - c1 / s1
    end
end
# _tx3!: B ← A transformed by Mx along x, My along y, Mz along z (the products of exchange.jl)
function _tx3g!(B, A, T, Mx, My, Mz, gs)
    n1, n2, n3 = size(A)
    mul!(reshape(T, n1, n2 * n3), Mx, reshape(A, n1, n2 * n3))
    _dim2!(B, T, transpose(My), gs)
    mul!(reshape(T, n1 * n2, n3), reshape(B, n1 * n2, n3), transpose(Mz))
    copyto!(B, T)
    B
end
@kernel function _qdiv_k!(T2, @Const(ex), @Const(ey), @Const(ez), σn::Float64, λ::Float64)
    i, j, k = @index(Global, NTuple)
    @inbounds T2[i,j,k] /= σn * (ex[i] + ey[j] + ez[k]) - λ
end
@kernel function _qdelta_k!(δ, @Const(S), Nx::Int, j0::Int, k0::Int)
    j, k = @index(Global, NTuple)
    @inbounds begin
        δ[1, j+j0, k+k0] = 0.0; δ[Nx+1, j+j0, k+k0] = 0.0
        for i in 2:Nx; δ[i, j+j0, k+k0] = S[i-1, j, k]; end
    end
end
function _qp_potential!(g::GState, gs)
    st = gs.st; md = st.model; q = gs.qp; gr = st.grid
    (; Nx, x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    fill!(q.S, 0.0)
    gb = ntuple(µ -> ntuple(i -> TDGL.stiffness(md.bands[µ], i), 3), 2)
    if gs.mat === nothing
        _launch(gs, _conv_k!, (x2 - x1 + 2, y2 - y1 + 2, z2 - z1 + 2), q.S, g.G, gb[1], gb[2], md.γ[1], md.γ[2], st.dragν,
                g.Vx, g.Vy, g.Vz, gs.τx, gs.τy, gs.τz, 1 / dx^2, 1 / dy^2, 1 / dz^2, q.s[1], q.s[2], x1, y1, z1, q.j0 - 1, q.k0 - 1)
    else                       # with materials: the link weights ρ of each band and the Josephson row of the node's material
        _launch(gs, _convmat_k!, (x2 - x1 + 2, y2 - y1 + 2, z2 - z1 + 2), q.S, g.G, gb[1], gb[2], q.γt[1], q.γt[2], gs.mat.idx,
                st.dragν, g.Vx, g.Vy, g.Vz, gs.mat.ρ[1], gs.mat.ρ[2], 1 / dx^2, 1 / dy^2, 1 / dz^2, q.s[1], q.s[2], x1, y1, z1,
                q.j0 - 1, q.k0 - 1)
    end
    _hsync(gs)
    if q.var !== nothing                                               # variable coefficients: their CG
        d = q.σn * (2 / gr.dx^2 + 2 / gr.dy^2 + 2 / gr.dz^2) + q.λ0
        _qp_cg_var_dev!(q.S, q.var, d, (Z, R) -> _qsep!(Z, R, q, max(q.λ0, 1e-12 * q.σn), gs), gs)
    elseif q.cg === nothing
        _qsep!(q.S, q.S, q, q.λ0, gs)                                  # _qp_sep!(S, S, ...): to the modes, divided, back
    else
        dx, dy, dz = gr.dx, gr.dy, gr.dz
        _qp_cg_dev!(q.S, q.cg, q.σn, max(q.λ0, 1e-12 * q.σn), dx, dy, dz, (Z, R) -> _qsep!(Z, R, q, q.λ0, gs), gs)
    end
    _launch(gs, _qdelta_k!, (size(q.S, 2), size(q.S, 3)), q.δ, q.S, Nx, q.j0 - 1, q.k0 - 1)
    g
end
@kernel function _qturn_k!(F, @Const(δ), c::Float64, x1::Int, y1::Int, z1::Int)
    a, b, e = @index(Global, NTuple); i = x1 + a; j = y1 + b; k = z1 + e
    @inbounds F[i,j,k] *= cis(-c * δ[i,j,k])
end
function _qp_turn!(g::GState, gs)
    st = gs.st; gr = st.grid; q = gs.qp
    m = (-q.s[2], q.s[1])
    for µ in 1:2
        _launch(gs, _qturn_k!, (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1), g.F[µ], q.δ, m[µ] * st.dt, gr.x1, gr.y1, gr.z1)
    end
    g
end

# _qp_sep!: Z ← (σn∇² − λ)⁻¹ R on the region, separable (the modes of the 1D Laplacians)
function _qsep!(Z, R, q, λ, gs)
    _tx3g!(q.T2, R, q.T1, q.Wx, q.Wy, q.Wz, gs)
    _launch(gs, _qdiv_k!, size(q.T2), q.T2, q.ex, q.ey, q.ez, q.σn, λ)
    _hsync(gs)
    _tx3g!(Z, q.T2, q.T1, q.Vx, q.Vy, q.Vz, gs)
    Z
end
# _qp_cg! (a sculpted sample: the links to the vacuum cut): conjugate gradients preconditioned by the separable solve.  The
# weighted dot products are reductions on the device (another order of additions than the CPU loop): the solution to the
# tolerance of the solve (1e-10), not to the bit.
struct GQPCG{B,R,G}
    cond::B; wt::R; r::R; z::R; p::R; q::R; x::R
    tol::Float64; maxit::Int; iters::Vector{Int}
    red::G
end
GQPCG(backend, ps) = GQPCG(_dev(backend, Array{Bool}(ps.cond)), _dev(backend, ps.wt), _dev(backend, ps.r), _dev(backend, ps.z),
                           _dev(backend, ps.p), _dev(backend, ps.q), _dev(backend, ps.x), ps.tol, ps.maxit, ps.iters, GReduce(backend))
@kernel function _qapply_k!(y, @Const(x), @Const(c), ax::Float64, ay::Float64, az::Float64, λ::Float64, n1::Int, n2::Int, n3::Int)
    i, j, k = @index(Global, NTuple)
    @inbounds if !c[i,j,k]
        y[i,j,k] = (2ax + 2ay + 2az + λ) * x[i,j,k]
    else
        v = x[i,j,k]; acc = λ * v
        acc += ax * (v - (i > 1 ? (c[i-1,j,k] ? x[i-1,j,k] : v) : 0.0))
        acc += ax * (v - (i < n1 ? (c[i+1,j,k] ? x[i+1,j,k] : v) : 0.0))
        if n2 > 1
            if j == 1
                c[i,2,k] && (acc += 2ay * (v - x[i,2,k]))
            elseif j == n2
                c[i,n2-1,k] && (acc += 2ay * (v - x[i,n2-1,k]))
            else
                c[i,j-1,k] && (acc += ay * (v - x[i,j-1,k])); c[i,j+1,k] && (acc += ay * (v - x[i,j+1,k]))
            end
        end
        if n3 > 1
            if k == 1
                c[i,j,2] && (acc += 2az * (v - x[i,j,2]))
            elseif k == n3
                c[i,j,n3-1] && (acc += 2az * (v - x[i,j,n3-1]))
            else
                c[i,j,k-1] && (acc += az * (v - x[i,j,k-1])); c[i,j,k+1] && (acc += az * (v - x[i,j,k+1]))
            end
        end
        y[i,j,k] = acc
    end
end
@kernel function _qproj_k!(z, @Const(c))                     # z ← −z on the conducting unknowns, 0 elsewhere
    I = @index(Global, Linear)
    @inbounds z[I] = c[I] ? -z[I] : 0.0
end
@kernel function _qmask_k!(S, @Const(c))
    I = @index(Global, Linear)
    @inbounds c[I] || (S[I] = 0.0)
end
@kernel function _wdot_k!(p1, @Const(a), @Const(b), @Const(w), ntot::Int32, stride::Int32)
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    @inbounds while idx <= ntot
        acc += w[idx] * a[idx] * b[idx]
        idx += stride
    end
    @inbounds sh[lid] = acc
    @synchronize()
    @inbounds begin
        lid <= 128 && (sh[lid] += sh[lid + 128]); @synchronize()
        lid <=  64 && (sh[lid] += sh[lid +  64]); @synchronize()
        lid <=  32 && (sh[lid] += sh[lid +  32]); @synchronize()
        lid <=  16 && (sh[lid] += sh[lid +  16]); @synchronize()
        lid <=   8 && (sh[lid] += sh[lid +   8]); @synchronize()
        lid <=   4 && (sh[lid] += sh[lid +   4]); @synchronize()
        lid <=   2 && (sh[lid] += sh[lid +   2]); @synchronize()
        lid ==   1 && (p1[gid] = sh[1] + sh[2])
    end
end
@kernel function _qp_xr_rnorm_k!(p1, x, r, @Const(p), @Const(q), @Const(w), α::Float64, ntot::Int32, stride::Int32)
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    @inbounds while idx <= ntot
        x[idx] += α * p[idx]
        rn = r[idx] - α * q[idx]
        r[idx] = rn
        acc += w[idx] * rn * rn
        idx += stride
    end
    @inbounds sh[lid] = acc
    @synchronize()
    @inbounds begin
        lid <= 128 && (sh[lid] += sh[lid + 128]); @synchronize()
        lid <=  64 && (sh[lid] += sh[lid +  64]); @synchronize()
        lid <=  32 && (sh[lid] += sh[lid +  32]); @synchronize()
        lid <=  16 && (sh[lid] += sh[lid +  16]); @synchronize()
        lid <=   8 && (sh[lid] += sh[lid +   8]); @synchronize()
        lid <=   4 && (sh[lid] += sh[lid +   4]); @synchronize()
        lid <=   2 && (sh[lid] += sh[lid +   2]); @synchronize()
        lid ==   1 && (p1[gid] = sh[1] + sh[2])
    end
end
function _wdot_red!(red::GReduce, gs, a, b, w)
    ntot = Int32(length(a)); nb = _red_nb(Int(ntot)); nd = Int(nb) * _RED_BS
    _wdot_k!(gs.backend, _RED_BS)(red.p1, a, b, w, ntot, Int32(nd); ndrange=nd)
    _red_read1(red, gs, nb)
end
function _qp_xr_rnorm!(red::GReduce, gs, x, r, p, q, w, α::Float64)
    ntot = Int32(length(x)); nb = _red_nb(Int(ntot)); nd = Int(nb) * _RED_BS
    _qp_xr_rnorm_k!(gs.backend, _RED_BS)(red.p1, x, r, p, q, w, α, ntot, Int32(nd); ndrange=nd)
    _red_read1(red, gs, nb)
end
function _qp_cg_dev!(S, ps::GQPCG, σn, λ, hx, hy, hz, sep!, gs)
    r, z, p, q, x, w, c, red = ps.r, ps.z, ps.p, ps.q, ps.x, ps.wt, ps.cond, ps.red
    n1, n2, n3 = size(S); ax = σn / hx^2; ay = σn / hy^2; az = σn / hz^2
    A!(y, v) = (_launch(gs, _qapply_k!, (n1, n2, n3), y, v, c, ax, ay, az, λ, n1, n2, n3); _hsync(gs); y)
    _launch(gs, _qmask_k!, (length(S),), S, c); _hsync(gs)
    @. r = -S
    bn = sqrt(_wdot_red!(red, gs, r, r, w)); bn == 0 && (fill!(S, 0.0); ps.iters[1] = 0; return S)
    prec!(zz, rr) = (sep!(zz, rr); _launch(gs, _qproj_k!, (length(zz),), zz, c); _hsync(gs); zz)
    prec!(z, r)
    copyto!(x, z)
    A!(q, x); @. r = r - q
    prec!(z, r); copyto!(p, z)
    rz = _wdot_red!(red, gs, r, z, w); it = 0
    rn = sqrt(_wdot_red!(red, gs, r, r, w))
    tol_bn = ps.tol * bn
    while rn > tol_bn && it < ps.maxit
        A!(q, p)
        α = rz / _wdot_red!(red, gs, p, q, w)
        rn = sqrt(_qp_xr_rnorm!(red, gs, x, r, p, q, w, α))
        it += 1
        rn <= tol_bn && break
        prec!(z, r)
        rz2 = _wdot_red!(red, gs, r, z, w); β = rz2 / rz; rz = rz2
        @. p = z + β * p
    end
    ps.iters[1] = it
    copyto!(S, x)
end

# the conversion with materials (qp_potential!, the mt branch): ρ of each band, the node's Josephson rows
@kernel function _convmat_k!(S, G, g1, g2, γt1, γt2, @Const(idx), dragν, @Const(Vx), @Const(Vy), @Const(Vz), ρ1, ρ2,
                             rx2::Float64, ry2::Float64, rz2::Float64, s1::Float64, s2::Float64, x1::Int, y1::Int, z1::Int,
                             j0::Int, k0::Int)
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        m = idx[i,j,k]
        c1 = TDGL._conv(G, 1, g1, γt1[m], dragν, Vx, Vy, Vz, ρ1[1], ρ1[2], ρ1[3], i, j, k, rx2, ry2, rz2)
        c2 = TDGL._conv(G, 2, g2, γt2[m], dragν, Vx, Vy, Vz, ρ2[1], ρ2[2], ρ2[3], i, j, k, rx2, ry2, rz2)
        S[i-1, j-j0, k-k0] = c2 / s2 - c1 / s1
    end
end
# QPVar on the device and _qp_cg_var! (the weighted dots as reductions: to the tolerance of the solve)
struct GQPVar{I,R,G}
    typ::I; cx::R; cy::R; cz::R; λ::R; σ::R
    wt::R; r::R; z::R; p::R; q::R; x::R
    tol::Float64; maxit::Int; iters::Vector{Int}
    red::G
end
GQPVar(backend, v, ps) = GQPVar(_dev(backend, v.typ), _dev(backend, v.cx), _dev(backend, v.cy), _dev(backend, v.cz), _dev(backend, v.λ), _dev(backend, v.σ),
                                _dev(backend, ps.wt), _dev(backend, ps.r), _dev(backend, ps.z), _dev(backend, ps.p), _dev(backend, ps.q),
                                _dev(backend, ps.x), ps.tol, ps.maxit, ps.iters, GReduce(backend))
@inline _nbv(t, x, c, a, ii, jj, kk) = @inbounds t[ii,jj,kk] == 1 ? c * (a - x[ii,jj,kk]) : t[ii,jj,kk] == 2 ? c * a : 0.0
@kernel function _qapply_var_k!(y, @Const(x), @Const(t), @Const(cx), @Const(cy), @Const(cz), @Const(λ), d::Float64,
                                n1::Int, n2::Int, n3::Int)
    i, j, k = @index(Global, NTuple)
    @inbounds if t[i,j,k] != 1
        y[i,j,k] = d * x[i,j,k]
    else
        a = x[i,j,k]; acc = λ[i,j,k] * a
        acc += i > 1 ? _nbv(t, x, cx[i,j,k], a, i-1, j, k) : cx[1,j,k] * a
        acc += i < n1 ? _nbv(t, x, cx[i+1,j,k], a, i+1, j, k) : cx[n1+1,j,k] * a
        if n2 > 1
            if j == 1
                acc += 2 * _nbv(t, x, cy[i,1,k], a, i, 2, k)
            elseif j == n2
                acc += 2 * _nbv(t, x, cy[i,n2-1,k], a, i, n2-1, k)
            else
                acc += _nbv(t, x, cy[i,j-1,k], a, i, j-1, k) + _nbv(t, x, cy[i,j,k], a, i, j+1, k)
            end
        end
        if n3 > 1
            if k == 1
                acc += 2 * _nbv(t, x, cz[i,j,1], a, i, j, 2)
            elseif k == n3
                acc += 2 * _nbv(t, x, cz[i,j,n3-1], a, i, j, n3-1)
            else
                acc += _nbv(t, x, cz[i,j,k-1], a, i, j, k-1) + _nbv(t, x, cz[i,j,k], a, i, j, k+1)
            end
        end
        y[i,j,k] = acc
    end
end
@kernel function _vproj_k!(z, @Const(t))
    I = @index(Global, Linear)
    @inbounds z[I] = t[I] == 1 ? -z[I] : 0.0
end
@kernel function _vmask_k!(S, @Const(t))
    I = @index(Global, Linear)
    @inbounds t[I] == 1 || (S[I] = 0.0)
end
function _qp_cg_var_dev!(S, v::GQPVar, d, sep!, gs)
    r, z, p, q, x, w, t, red = v.r, v.z, v.p, v.q, v.x, v.wt, v.typ, v.red
    n1, n2, n3 = size(S)
    A!(y, u) = (_launch(gs, _qapply_var_k!, (n1, n2, n3), y, u, t, v.cx, v.cy, v.cz, v.λ, d, n1, n2, n3); _hsync(gs); y)
    _launch(gs, _vmask_k!, (length(S),), S, t); _hsync(gs)
    @. r = -S
    bn = sqrt(_wdot_red!(red, gs, r, r, w)); bn == 0 && (fill!(S, 0.0); v.iters[1] = 0; return S)
    prec!(zz, rr) = (sep!(zz, rr); _launch(gs, _vproj_k!, (length(zz),), zz, t); _hsync(gs); zz)
    prec!(z, r); copyto!(x, z)
    A!(q, x); @. r = r - q
    prec!(z, r); copyto!(p, z)
    rz = _wdot_red!(red, gs, r, z, w); it = 0
    rn = sqrt(_wdot_red!(red, gs, r, r, w))
    tol_bn = v.tol * bn
    while rn > tol_bn && it < v.maxit
        A!(q, p)
        α = rz / _wdot_red!(red, gs, p, q, w)
        rn = sqrt(_qp_xr_rnorm!(red, gs, x, r, p, q, w, α))
        it += 1
        rn <= tol_bn && break
        prec!(z, r)
        rz2 = _wdot_red!(red, gs, r, z, w); β = rz2 / rz; rz = rz2
        @. p = z + β * p
    end
    v.iters[1] = it
    copyto!(S, x)
end

# N normal fluids (exchange.jl, QPExchangeN): the conversion of every band, the right sides, the modes of S⁻¹L (each a separable
# Helmholtz solve, as the two-band δ), the potentials back on the nodes, each band turned by e^{−iμ_µ dt}
struct GQPN{N,M,V,R}
    Vx::M; Wx::M; ex::V; Vy::M; Wy::M; ey::V; Vz::M; Wz::M; ez::V
    R::NTuple{N,R}; Mo::NTuple{N,R}; μ::NTuple{N,R}; T1::R; T2::R
    s::NTuple{N,Float64}; P::NTuple{N,NTuple{N,Float64}}; Pinv::NTuple{N,NTuple{N,Float64}}; λ::NTuple{N,Float64}
    σn::Float64; j0::Int; k0::Int
    cg::Any                                 # a sculpted sample: GQPCG, or nothing
    Gm::NTuple{N,NTuple{N,Float64}}         # the exchange conductances (the Joule heat)
end
function GQPN(backend, q::TDGL.QPExchangeN{N}) where N
    d(x) = _dev(backend, x)
    GQPN(d(q.Vx), d(q.Wx), d(q.ex), d(q.Vy), d(q.Wy), d(q.ey), d(q.Vz), d(q.Wz), d(q.ez), map(d, q.R), map(d, q.M), map(d, q.μ),
         d(q.T1), d(q.T2), q.s, ntuple(a -> ntuple(b -> q.P[a, b], N), N), ntuple(a -> ntuple(b -> q.Pinv[a, b], N), N),
         Tuple(q.λ), q.σn, q.ps.j0, q.ps.k0, q.ps.cond === nothing ? nothing : GQPCG(backend, q.ps),
         ntuple(a -> ntuple(b -> q.Gm[a, b], N), N))
end
@kernel function _convN_k!(R, G, gb, γ, dragν, @Const(Vx), @Const(Vy), @Const(Vz), @Const(τx), @Const(τy), @Const(τz),
                           rx2::Float64, ry2::Float64, rz2::Float64, s, x1::Int, y1::Int, z1::Int, j0::Int, k0::Int, ::Val{N}) where N
    a, b, e = @index(Global, NTuple); i = x1 - 1 + a; j = y1 - 1 + b; k = z1 - 1 + e
    @inbounds begin
        c = ntuple(µ -> TDGL._conv(G, µ, gb[µ], γ[µ], dragν, Vx, Vy, Vz, τx, τy, τz, i, j, k, rx2, ry2, rz2), Val(N))
        C = c[1]
        for µ in 2:N; C += c[µ]; end
        for µ in 1:N; R[µ][i-1, j-j0, k-k0] = c[µ] / s[µ] - C; end
    end
end
@kernel function _tomodes_k!(Mo, R, Pinv, ::Val{N}) where N
    I = @index(Global, Linear)
    @inbounds for kk in 1:N
        acc = 0.0
        for µ in 1:N; acc += Pinv[kk][µ] * R[µ][I]; end
        Mo[kk][I] = acc
    end
end
@kernel function _frommodes_k!(pot, Mo, P, Nx::Int, j0::Int, k0::Int, ::Val{N}) where N   # (pot: µ and μ are one name)
    jy, kz = @index(Global, NTuple)
    @inbounds for b in 1:N, ix in 2:Nx
        acc = 0.0
        for kk in 1:N; acc += P[b][kk] * Mo[kk][ix-1, jy, kz]; end
        pot[b][ix, jy+j0, kz+k0] = acc
    end
end
function _qpN_potential!(g::GState{N}, gs) where N
    st = gs.st; md = st.model; q = gs.qp; gr = st.grid
    (; Nx, x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    for r in q.R; fill!(r, 0.0); end
    gb = ntuple(µ -> ntuple(i -> TDGL.stiffness(md.bands[µ], i), 3), N)
    γ = ntuple(µ -> Tuple(md.γ[µ]), N)
    _launch(gs, _convN_k!, (x2 - x1 + 2, y2 - y1 + 2, z2 - z1 + 2), q.R, g.G, gb, γ, st.dragν, g.Vx, g.Vy, g.Vz,
            gs.τx, gs.τy, gs.τz, 1 / dx^2, 1 / dy^2, 1 / dz^2, q.s, x1, y1, z1, q.j0 - 1, q.k0 - 1, Val(N))
    _launch(gs, _tomodes_k!, (length(q.R[1]),), q.Mo, q.R, q.Pinv, Val(N))
    _hsync(gs)
    for kk in 1:N                                                     # _qp_sep!(M, M, ..., λ_k), or its CG
        λ = q.λ[kk]
        if q.cg === nothing
            _qsep!(q.Mo[kk], q.Mo[kk], q, λ, gs)
        elseif λ > 0 || maximum(abs, q.Mo[kk]) > 0
            _qp_cg_dev!(q.Mo[kk], q.cg, q.σn, max(λ, 1e-12 * q.σn), dx, dy, dz, (Z, R) -> _qsep!(Z, R, q, λ, gs), gs)
        end
    end
    for m in q.μ; fill!(m, 0.0); end
    _launch(gs, _frommodes_k!, (size(q.Mo[1], 2), size(q.Mo[1], 3)), q.μ, q.Mo, q.P, Nx, q.j0 - 1, q.k0 - 1, Val(N))
    g
end
function _qpN_turn!(g::GState{N}, gs) where N
    st = gs.st; gr = st.grid; q = gs.qp
    for µ in 1:N                                                       # F *= cis(−dt μ_µ): _qturn_k! with c = dt
        _launch(gs, _qturn_k!, (gr.x2 - gr.x1, gr.y2 - gr.y1, gr.z2 - gr.z1), g.F[µ], q.μ[µ], st.dt, gr.x1, gr.y1, gr.z1)
    end
    g
end

# ---------------------------------------------------------------------------
#  The shared OpenBC keeps the clock and serializable ramp. GOpen below retains
#  the host FFT path (KA-CPU and controlled comparisons). The optional CUDA
#  extension replaces _make_open with device convolution and syncs the ramp
#  at cycle boundaries. Both use the same interpolation in _open_add!.
# ---------------------------------------------------------------------------
struct GOpen{R}
    ob::TDGL.OpenBC
    old::NTuple{3,R}; new::NTuple{3,R}       # device copies of the ramp
    h::NTuple{3,Array{Float64,3}}            # host buffers of h for the recomputation
end
GOpen(backend, ob) = GOpen(ob, map(x -> _dev(backend, x), ob.old), map(x -> _dev(backend, x), ob.new),
                           map(similar, ob.old))
_make_open(backend, ob) = GOpen(backend, ob)
_open_up!(gs) = _open_up!(gs.open, gs)
_open_down!(gs) = _open_down!(gs.open, gs)
_open_down!(o, gs) = nothing
function _open_up!(o::GOpen, gs)
    for c in 1:3; copyto!(o.old[c], o.ob.old[c]); copyto!(o.new[c], o.ob.new[c]); end
end
# _delta_current! of openbc.jl on host arrays of h (its body)
function _delta_current_h!(ob, hx, hy, hz, gr, κ2::Float64, HJ::Float64)
    (; Nx, Ny, Nz, dx, dy, dz) = gr
    bx, by, bz = ob.buf
    fill!(bx, 0.0); fill!(by, 0.0); fill!(bz, 0.0)
    @inbounds for k in 2:Nz, j in 2:Ny, i in 2:Nx-1
        bx[i,j,k] = κ2 * ((hz[i,j,k] - hz[i,j-1,k]) / dy - (hy[i,j,k] - hy[i,j,k-1]) / dz) - HJ * ob.Jbar[j,k]
    end
    @inbounds for k in 2:Nz, j in 2:Ny-1, i in 2:Nx
        by[i,j,k] = κ2 * ((hx[i,j,k] - hx[i,j,k-1]) / dz - (hz[i,j,k] - hz[i-1,j,k]) / dx)
    end
    @inbounds for k in 2:Nz-1, j in 2:Ny, i in 2:Nx
        bz[i,j,k] = κ2 * ((hy[i,j,k] - hy[i-1,j,k]) / dx - (hx[i,j,k] - hx[i,j-1,k]) / dy)
    end
    ob
end
# open_update!: the clock, and the recomputation every `every` steps (with h of the device)
_open_update!(g::GState, gs, HJ::Float64) = _open_update!(gs.open, g, gs, HJ)
function _open_update!(o::GOpen, g::GState, gs, HJ::Float64)
    ob = o.ob; gr = gs.st.grid
    first = ob.count < 0
    ob.count += 1
    if ob.count >= ob.every || first
        for c in 1:3; copyto!(ob.old[c], ob.new[c]); end
        KA.synchronize(gs.backend)
        hx, hy, hz = o.h
        copyto!(hx, g.hx); copyto!(hy, g.hy); copyto!(hz, g.hz)
        _delta_current_h!(ob, hx, hy, hz, gr, gs.st.model.κ^2, HJ)
        TDGL._convolve!(ob)
        TDGL._face_field!(ob.new, ob, gr)
        first && for c in 1:3; copyto!(ob.old[c], ob.new[c]); end
        ob.count = 0
        _open_up!(gs)
    end
    g
end
# _open_add!: h_δ at the current point of the ramp, on the six faces (its loops as broadcasts, in its order)
function _open_add!(g::GState, gs)
    (; Nx, Ny, Nz) = gs.st.grid
    ob = gs.open.ob; o = gs.open.old; n = gs.open.new
    f = min((ob.count + 1) / ob.every, 1.0)
    hx, hy, hz = g.hx, g.hy, g.hz
    @views begin
        for j in (1, Ny); hz[2:Nx-1, j, :] .+= o[3][2:Nx-1, j, :] .+ f .* (n[3][2:Nx-1, j, :] .- o[3][2:Nx-1, j, :]); end
        for j in (1, Ny); hx[2:Nx, j, 1:Nz] .= o[1][2:Nx, j, 1:Nz] .+ f .* (n[1][2:Nx, j, 1:Nz] .- o[1][2:Nx, j, 1:Nz]); end
        for k in (1, Nz); hy[2:Nx-1, :, k] .+= o[2][2:Nx-1, :, k] .+ f .* (n[2][2:Nx-1, :, k] .- o[2][2:Nx-1, :, k]); end
        for k in (1, Nz); hx[2:Nx, 1:Ny, k] .= o[1][2:Nx, 1:Ny, k] .+ f .* (n[1][2:Nx, 1:Ny, k] .- o[1][2:Nx, 1:Ny, k]); end
        for i in (1, Nx); hz[i, 1:Ny, :] .+= o[3][i, 1:Ny, :] .+ f .* (n[3][i, 1:Ny, :] .- o[3][i, 1:Ny, :]); end
        for i in (1, Nx); hy[i, 1:Ny+1, 1:Nz] .+= o[2][i, 1:Ny+1, 1:Nz] .+ f .* (n[2][i, 1:Ny+1, 1:Nz] .- o[2][i, 1:Ny+1, 1:Nz]); end
    end
    g
end

