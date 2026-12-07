# ---------------------------------------------------------------------------
#  the separable implicit solve, with device matrices (implicit.jl: _tx!, _sep_solve!, implicit_curl!)
# ---------------------------------------------------------------------------
struct GSep{M,V,R}
    Vx::M; Ux::M; sx::V
    Vy::M; Uy::M; sy::V
    Vz::M; Uz::M; sz::V
    a::Float64
    metric::NTuple{3,Float64}
    rx::NTuple{3,UnitRange{Int}}; ry::NTuple{3,UnitRange{Int}}; rz::NTuple{3,UnitRange{Int}}
    BX::R; BY::R; BZ::R
    fx::NTuple{3,R}; bx::NTuple{3,R}; fy::NTuple{3,R}; by::NTuple{3,R}; fz::NTuple{3,R}; bz::NTuple{3,R}
end
_ax3(backend, S) = (_dev(backend, S.A1), _dev(backend, S.A2), _dev(backend, S.A3))
GSep(backend, S::SepSolver) =
    GSep(_dev(backend, S.Vx), _dev(backend, S.Ux), _dev(backend, S.sx), _dev(backend, S.Vy), _dev(backend, S.Uy),
         _dev(backend, S.sy), _dev(backend, S.Vz), _dev(backend, S.Uz), _dev(backend, S.sz), S.a, S.metric, S.rx, S.ry, S.rz,
         _dev(backend, S.BX), _dev(backend, S.BY), _dev(backend, S.BZ),
         _ax3(backend, S.fx), _ax3(backend, S.bx), _ax3(backend, S.fy), _ax3(backend, S.by), _ax3(backend, S.fz), _ax3(backend, S.bz))

# A transformed by L along dim 1 (L applied on the left: transpose(M1) of _tx!), M2 along dim 2 and M3 along dim 3: the
# products of _tx!, in its order
function _tx!(T, A, L, M2, M3, gs)
    n1, n2, n3 = size(A); m1, m2, m3 = size(L, 1), size(M2, 2), size(M3, 2)
    A1, A2, A3 = T
    mul!(reshape(A1, m1, n2*n3), L, reshape(A, n1, n2*n3))
    _dim2!(A2, A1, M2, gs)
    mul!(reshape(A3, m1*m2, m3), reshape(A2, m1*m2, n3), M3)
    A3
end
# A2[:, :, k] = A1[:, :, k] M2 for every k: on the CPU backend the products of _tx! (its bits); on a GPU one kernel instead
# of one GEMM per plane (n3 small GEMMs were most of the launches of a step)
@kernel function _dim2_k!(A2, @Const(A1), @Const(M), tr::Bool)
    i, j, k = @index(Global, NTuple)
    acc = zero(eltype(A2))
    @inbounds for l in 1:size(A1, 2)
        acc += A1[i,l,k] * (tr ? M[j,l] : M[l,j])
    end
    @inbounds A2[i,j,k] = acc
end
_unwrap(M::Union{Adjoint,Transpose}) = (parent(M), true)
_unwrap(M) = (M, false)
const _DIM2_F32_HOOK = Ref{Any}(nothing)
function _dim2!(A2, A1, M2, gs)
    if gs.backend isa KA.CPU
        for k in 1:size(A1, 3); mul!(view(A2, :, :, k), view(A1, :, :, k), M2); end
    else
        P, tr = _unwrap(M2)
        h = _DIM2_F32_HOOK[]
        if h !== nothing && eltype(A2) === Float32 && size(A1, 2) >= 40 && applicable(h, A2, A1, P, tr)
            h(A2, A1, P, tr)
        else
            _launch(gs, _dim2_k!, size(A2), A2, A1, P, tr)
        end
    end
    A2
end

@kernel function _modes!(X, Y, Z, @Const(sx), @Const(sy), @Const(sz), a, metric)
    mx, my, mz = @index(Global, NTuple)
    @inbounds begin
        k1, k2, k3 = sx[mx], sy[my], sz[mz]
        k2s = k1^2 + k2^2 + k3^2
        if k2s != 0
            o = zero(k2s)
            x1 = mx > 1 ? X[mx-1, my, mz] : o
            y1 = my > 1 ? metric[2]*Y[mx, my-1, mz] : o
            z1 = mz > 1 ? metric[3]*Z[mx, my, mz-1] : o
            d = (k1*x1 + k2*y1 + k3*z1) / k2s; f = 1 / (1 + a*k2s)
            mx > 1 && (X[mx-1, my, mz] = k1*d + f*(x1 - k1*d))
            my > 1 && (Y[mx, my-1, mz] = (k2*d + f*(y1 - k2*d))/metric[2])
            mz > 1 && (Z[mx, my, mz-1] = (k3*d + f*(z1 - k3*d))/metric[3])
        end
    end
end

function _sep_solve!(S::GSep, gs)
    X = _tx!(S.fx, S.BX, transpose(S.Ux), S.Vy, S.Vz, gs)
    Y = _tx!(S.fy, S.BY, transpose(S.Vx), S.Uy, S.Vz, gs)
    Z = _tx!(S.fz, S.BZ, transpose(S.Vx), S.Vy, S.Uz, gs)
    _launch(gs, _modes!, (length(S.sx), length(S.sy), length(S.sz)), X, Y, Z, S.sx, S.sy, S.sz, S.a, S.metric)
    _hsync(gs)
    # the back transform: transpose(M') = M for the real bases (what transpose(S.Ux') of the CPU code multiplies by)
    S.BX .= _tx!(S.bx, X, S.Ux, S.Vy', S.Vz', gs)
    S.BY .= _tx!(S.by, Y, S.Vx, S.Uy', S.Vz', gs)
    S.BZ .= _tx!(S.bz, Z, S.Vx, S.Vy', S.Uz', gs)
    nothing
end

function _implicit_curl!(g::GState, S::GSep, gs)
    _hsync(gs)
    @views begin
        S.BX .= g.φx[S.rx...] .- g.θx[S.rx...]
        S.BY .= g.φy[S.ry...] .- g.θy[S.ry...]
        S.BZ .= g.φz[S.rz...] .- g.θz[S.rz...]
    end
    _sep_solve!(S, gs)
    @views begin
        g.φx[S.rx...] .= g.θx[S.rx...] .+ S.BX
        g.φy[S.ry...] .= g.θy[S.ry...] .+ S.BY
        g.φz[S.rz...] .= g.θz[S.rz...] .+ S.BZ
    end
    g
end

# ---------------------------------------------------------------------------
#  deterministic zero-alloc 2-stage @localmem reduction buffer (works on CUDA and KA-CPU)
# ---------------------------------------------------------------------------
const _RED_BS = 256
const _RED_MAXB = 256

struct GReduce{V}
    p1::V
    p2::V
    out::V
    hout::Vector{Float64}
end
GReduce(backend) = GReduce(KA.zeros(backend, Float64, _RED_MAXB),
                           KA.zeros(backend, Float64, _RED_MAXB),
                           KA.zeros(backend, Float64, 2),
                           zeros(Float64, 2))
@inline _red_nb(ntot::Int) = Int32(clamp(cld(ntot, _RED_BS), 1, _RED_MAXB))

@kernel function _red_fin1_k!(out, @Const(p1), nb::Int32)
    lid = @index(Local, Linear)
    sh = @localmem Float64 (256,)
    @inbounds sh[lid] = lid <= nb ? p1[lid] : 0.0
    @synchronize()
    @inbounds begin
        lid <= 128 && (sh[lid] += sh[lid + 128]); @synchronize()
        lid <=  64 && (sh[lid] += sh[lid +  64]); @synchronize()
        lid <=  32 && (sh[lid] += sh[lid +  32]); @synchronize()
        lid <=  16 && (sh[lid] += sh[lid +  16]); @synchronize()
        lid <=   8 && (sh[lid] += sh[lid +   8]); @synchronize()
        lid <=   4 && (sh[lid] += sh[lid +   4]); @synchronize()
        lid <=   2 && (sh[lid] += sh[lid +   2]); @synchronize()
        lid ==   1 && (out[1] = sh[1] + sh[2])
    end
end

@kernel function _red_fin2_k!(out, @Const(p1), @Const(p2), nb::Int32)
    lid = @index(Local, Linear)
    sh1 = @localmem Float64 (256,)
    sh2 = @localmem Float64 (256,)
    @inbounds begin
        sh1[lid] = lid <= nb ? p1[lid] : 0.0
        sh2[lid] = lid <= nb ? p2[lid] : 0.0
    end
    @synchronize()
    @inbounds begin
        lid <= 128 && (sh1[lid] += sh1[lid + 128]; sh2[lid] += sh2[lid + 128]); @synchronize()
        lid <=  64 && (sh1[lid] += sh1[lid +  64]; sh2[lid] += sh2[lid +  64]); @synchronize()
        lid <=  32 && (sh1[lid] += sh1[lid +  32]; sh2[lid] += sh2[lid +  32]); @synchronize()
        lid <=  16 && (sh1[lid] += sh1[lid +  16]; sh2[lid] += sh2[lid +  16]); @synchronize()
        lid <=   8 && (sh1[lid] += sh1[lid +   8]; sh2[lid] += sh2[lid +   8]); @synchronize()
        lid <=   4 && (sh1[lid] += sh1[lid +   4]; sh2[lid] += sh2[lid +   4]); @synchronize()
        lid <=   2 && (sh1[lid] += sh1[lid +   2]; sh2[lid] += sh2[lid +   2]); @synchronize()
        lid ==   1 && (out[1] = sh1[1] + sh1[2]; out[2] = sh2[1] + sh2[2])
    end
end

function _red_read1(red::GReduce, gs, nb::Int32)
    _red_fin1_k!(gs.backend, _RED_BS)(red.out, red.p1, nb; ndrange=_RED_BS)
    _hsync(gs)
    copyto!(red.hout, 1, red.out, 1, 1)
    red.hout[1]
end
function _red_read2(red::GReduce, gs, nb::Int32)
    _red_fin2_k!(gs.backend, _RED_BS)(red.out, red.p1, red.p2, nb; ndrange=_RED_BS)
    _hsync(gs)
    copyto!(red.hout, 1, red.out, 1, 2)
    red.hout[1], red.hout[2]
end

@inline function _ijk32(t::Int32, lx::Int32, ly::Int32)
    q = t ÷ lx
    i = t - q * lx + Int32(2)
    k = q ÷ ly
    j = q - k * ly + Int32(2)
    i, j, k + Int32(2)
end

@kernel function _pcg_dot3_k!(p1, @Const(a1), @Const(a2), @Const(a3), @Const(b1), @Const(b2), @Const(b3),
                              n1::Int32, n2::Int32, ntot::Int32, stride::Int32, weight::NTuple{3,Float64})
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    n12 = n1 + n2
    @inbounds while idx <= ntot
        if idx <= n1
            acc += weight[1] * (a1[idx] * b1[idx])
        elseif idx <= n12
            l = idx - n1
            acc += weight[2] * (a2[l] * b2[l])
        else
            l = idx - n12
            acc += weight[3] * (a3[l] * b3[l])
        end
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

@kernel function _pcg_pAp_k!(p1, @Const(P1), @Const(P2), @Const(P3), @Const(Q1), @Const(Q2), @Const(Q3),
                             lx1::Int32, ly1::Int32, n1::Int32, lx2::Int32, ly2::Int32, n2::Int32,
                             lx3::Int32, ly3::Int32, ntot::Int32, stride::Int32, weight::NTuple{3,Float64})
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    n12 = n1 + n2
    @inbounds while idx <= ntot
        if idx <= n1
            i, j, k = _ijk32(idx - Int32(1), lx1, ly1)
            acc += weight[1] * (P1[i,j,k] * Q1[i,j,k])
        elseif idx <= n12
            i, j, k = _ijk32(idx - n1 - Int32(1), lx2, ly2)
            acc += weight[2] * (P2[i,j,k] * Q2[i,j,k])
        else
            i, j, k = _ijk32(idx - n12 - Int32(1), lx3, ly3)
            acc += weight[3] * (P3[i,j,k] * Q3[i,j,k])
        end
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

@kernel function _pcg_xr_rnorm_k!(p1, x1, x2, x3, r1, r2, r3,
                                  @Const(P1), @Const(P2), @Const(P3), @Const(Q1), @Const(Q2), @Const(Q3),
                                  α::Float64, lx1::Int32, ly1::Int32, n1::Int32, lx2::Int32, ly2::Int32, n2::Int32,
                                  lx3::Int32, ly3::Int32, ntot::Int32, stride::Int32, weight::NTuple{3,Float64})
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    n12 = n1 + n2
    @inbounds while idx <= ntot
        if idx <= n1
            i, j, k = _ijk32(idx - Int32(1), lx1, ly1)
            x1[idx] += α * P1[i,j,k]
            rn = r1[idx] - α * Q1[i,j,k]
            r1[idx] = rn
            acc += weight[1] * (rn * rn)
        elseif idx <= n12
            l = idx - n1
            i, j, k = _ijk32(l - Int32(1), lx2, ly2)
            x2[l] += α * P2[i,j,k]
            rn = r2[l] - α * Q2[i,j,k]
            r2[l] = rn
            acc += weight[2] * (rn * rn)
        else
            l = idx - n12
            i, j, k = _ijk32(l - Int32(1), lx3, ly3)
            x3[l] += α * P3[i,j,k]
            rn = r3[l] - α * Q3[i,j,k]
            r3[l] = rn
            acc += weight[3] * (rn * rn)
        end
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

@kernel function _pcg_res_rnorm_k!(p1, r1, r2, r3, @Const(b1), @Const(b2), @Const(b3),
                                   @Const(Q1), @Const(Q2), @Const(Q3),
                                   lx1::Int32, ly1::Int32, n1::Int32, lx2::Int32, ly2::Int32, n2::Int32,
                                   lx3::Int32, ly3::Int32, ntot::Int32, stride::Int32, weight::NTuple{3,Float64})
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh = @localmem Float64 (256,)
    acc = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    n12 = n1 + n2
    @inbounds while idx <= ntot
        if idx <= n1
            i, j, k = _ijk32(idx - Int32(1), lx1, ly1)
            rn = b1[idx] - Q1[i,j,k]
            r1[idx] = rn
            acc += weight[1] * (rn * rn)
        elseif idx <= n12
            l = idx - n1
            i, j, k = _ijk32(l - Int32(1), lx2, ly2)
            rn = b2[l] - Q2[i,j,k]
            r2[l] = rn
            acc += weight[2] * (rn * rn)
        else
            l = idx - n12
            i, j, k = _ijk32(l - Int32(1), lx3, ly3)
            rn = b3[l] - Q3[i,j,k]
            r3[l] = rn
            acc += weight[3] * (rn * rn)
        end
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

@kernel function _pcg_rz_zold_k!(p1, p2, @Const(r1), @Const(r2), @Const(r3),
                                 @Const(z1), @Const(z2), @Const(z3), zo1, zo2, zo3,
                                 n1::Int32, n2::Int32, ntot::Int32, stride::Int32, weight::NTuple{3,Float64})
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    sh1 = @localmem Float64 (256,)
    sh2 = @localmem Float64 (256,)
    acc1 = 0.0; acc2 = 0.0
    idx = Int32((gid - 1) * 256 + lid)
    n12 = n1 + n2
    @inbounds while idx <= ntot
        if idx <= n1
            rv = r1[idx]; zv = z1[idx]
            acc1 += weight[1] * (rv * zv)
            acc2 += weight[1] * (rv * zo1[idx])
            zo1[idx] = zv
        elseif idx <= n12
            l = idx - n1
            rv = r2[l]; zv = z2[l]
            acc1 += weight[2] * (rv * zv)
            acc2 += weight[2] * (rv * zo2[l])
            zo2[l] = zv
        else
            l = idx - n12
            rv = r3[l]; zv = z3[l]
            acc1 += weight[3] * (rv * zv)
            acc2 += weight[3] * (rv * zo3[l])
            zo3[l] = zv
        end
        idx += stride
    end
    @inbounds begin
        sh1[lid] = acc1
        sh2[lid] = acc2
    end
    @synchronize()
    @inbounds begin
        lid <= 128 && (sh1[lid] += sh1[lid + 128]; sh2[lid] += sh2[lid + 128]); @synchronize()
        lid <=  64 && (sh1[lid] += sh1[lid +  64]; sh2[lid] += sh2[lid +  64]); @synchronize()
        lid <=  32 && (sh1[lid] += sh1[lid +  32]; sh2[lid] += sh2[lid +  32]); @synchronize()
        lid <=  16 && (sh1[lid] += sh1[lid +  16]; sh2[lid] += sh2[lid +  16]); @synchronize()
        lid <=   8 && (sh1[lid] += sh1[lid +   8]; sh2[lid] += sh2[lid +   8]); @synchronize()
        lid <=   4 && (sh1[lid] += sh1[lid +   4]; sh2[lid] += sh2[lid +   4]); @synchronize()
        lid <=   2 && (sh1[lid] += sh1[lid +   2]; sh2[lid] += sh2[lid +   2]); @synchronize()
        lid ==   1 && (p1[gid] = sh1[1] + sh1[2]; p2[gid] = sh2[1] + sh2[2])
    end
end

@kernel function _pcg_p_upd_k!(P1, P2, P3, @Const(z1), @Const(z2), @Const(z3), β::Float64,
                               lx1::Int32, ly1::Int32, n1::Int32, lx2::Int32, ly2::Int32, n2::Int32,
                               lx3::Int32, ly3::Int32, ntot::Int32)
    idx = Int32(@index(Global, Linear))
    n12 = n1 + n2
    @inbounds if idx <= n1
        i, j, k = _ijk32(idx - Int32(1), lx1, ly1)
        P1[i,j,k] = β == 0.0 ? z1[idx] : z1[idx] + β * P1[i,j,k]
    elseif idx <= n12
        l = idx - n1
        i, j, k = _ijk32(l - Int32(1), lx2, ly2)
        P2[i,j,k] = β == 0.0 ? z2[l] : z2[l] + β * P2[i,j,k]
    elseif idx <= ntot
        l = idx - n12
        i, j, k = _ijk32(l - Int32(1), lx3, ly3)
        P3[i,j,k] = β == 0.0 ? z3[l] : z3[l] + β * P3[i,j,k]
    end
end

@kernel function _cast3_f32_k!(B1, B2, B3, @Const(r1), @Const(r2), @Const(r3), n1::Int32, n2::Int32, ntot::Int32)
    idx = Int32(@index(Global, Linear))
    n12 = n1 + n2
    @inbounds if idx <= n1
        B1[idx] = Float32(r1[idx])
    elseif idx <= n12
        l = idx - n1; B2[l] = Float32(r2[l])
    elseif idx <= ntot
        l = idx - n12; B3[l] = Float32(r3[l])
    end
end

@kernel function _cast3_f64_k!(z1, z2, z3, @Const(B1), @Const(B2), @Const(B3), n1::Int32, n2::Int32, ntot::Int32)
    idx = Int32(@index(Global, Linear))
    n12 = n1 + n2
    @inbounds if idx <= n1
        z1[idx] = Float64(B1[idx])
    elseif idx <= n12
        l = idx - n1; z2[l] = Float64(B2[l])
    elseif idx <= ntot
        l = idx - n12; z3[l] = Float64(B3[l])
    end
end

# ---------------------------------------------------------------------------
#  the insulating padding: PCG with the separable preconditioner (implicit.jl: _apply_A!, _precond!, implicit_curl!,
#  _implicit_curl_fast!, _precond32!).  The flags of the warm start (warm, have2) are the CPU solver's own vectors, so
#  _pcg_reset! and _pcg_back! of the protocol act on both; x and xprev are copied with the state every cycle (_gpu_cycle!),
#  so the checkpoints of the CPU code hold them.
# ---------------------------------------------------------------------------
struct GFast{R,R32,M32,V32}
    xprev::NTuple{3,R}; have2::Vector{Bool}
    zold::NTuple{3,R}
    f32::Bool; extrap::Bool
    V::NTuple{9,M32}; W::NTuple{3,M32}; s32::NTuple{3,V32}
    B32::NTuple{3,R32}; T32::NTuple{6,R32}
end
struct GPCG{S,R,F,G}
    sep::S
    D::NTuple{3,R}
    s::NTuple{6,Float64}
    dx::Float64; dy::Float64; dz::Float64
    tol::Float64; maxit::Int
    P::NTuple{3,R}; Q::NTuple{3,R}; H::NTuple{3,R}
    x::NTuple{3,R}; r::NTuple{3,R}; z::NTuple{3,R}; b::NTuple{3,R}
    iters::Vector{Int}; warm::Vector{Bool}             # the CPU solver's vectors (shared)
    fast::F
    red::G
end
_d3(backend, t) = ntuple(c -> _dev(backend, t[c]), length(t))
function GPCG(backend, S::PCGSolver)
    f = S.fast
    fg = f === nothing ? nothing :
         GFast(_d3(backend, f.xprev), f.have2, _d3(backend, f.zold), f.f32, f.extrap, _d3(backend, f.V), _d3(backend, f.W),
               _d3(backend, f.s32), _d3(backend, f.B32), _d3(backend, f.T32))
    GPCG(GSep(backend, S.sep), _d3(backend, S.D), S.s, S.dx, S.dy, S.dz, S.tol, S.maxit, _d3(backend, S.P),
         _d3(backend, S.Q), _d3(backend, S.H), _d3(backend, S.x), _d3(backend, S.r), _d3(backend, S.z), _d3(backend, S.b),
         S.iters, S.warm, fg, GReduce(backend))
end
# the warm-start state between the host solver and the device one
function _pcg_up!(G::GPCG, S::PCGSolver)
    for c in 1:3; copyto!(G.x[c], S.x[c]); end
    G.fast === nothing || for c in 1:3; copyto!(G.fast.xprev[c], S.fast.xprev[c]); end
end
function _pcg_down!(S::PCGSolver, G::GPCG)
    for c in 1:3; copyto!(S.x[c], G.x[c]); end
    G.fast === nothing || for c in 1:3; copyto!(S.fast.xprev[c], G.fast.xprev[c]); end
end

@kernel function _ahx_k!(hx, @Const(py), @Const(pz), dydz::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hx[i,j,k] = ((pz[i,j+1,k] - pz[i,j,k]) - py[i,j,k+1] + py[i,j,k]) / dydz
end
@kernel function _ahy_k!(hy, @Const(px), @Const(pz), dzdx::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hy[i,j,k] = ((px[i,j,k+1] - px[i,j,k]) - pz[i+1,j,k] + pz[i,j,k]) / dzdx
end
@kernel function _ahz_k!(hz, @Const(px), @Const(py), dxdy::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds hz[i,j,k] = ((py[i+1,j,k] - py[i,j,k]) - px[i,j+1,k] + px[i,j,k]) / dxdy
end
@kernel function _aqx_k!(qx, @Const(Dx), @Const(px), @Const(hy), @Const(hz), sxy::Float64, sxz::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds qx[i,j,k] = Dx[i,j,k]*px[i,j,k] + sxy*(hz[i,j,k] - hz[i,j-1,k]) - sxz*(hy[i,j,k] - hy[i,j,k-1])
end
@kernel function _aqy_k!(qy, @Const(Dy), @Const(py), @Const(hx), @Const(hz), syz::Float64, syx::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds qy[i,j,k] = Dy[i,j,k]*py[i,j,k] + syz*(hx[i,j,k] - hx[i,j,k-1]) - syx*(hz[i,j,k] - hz[i-1,j,k])
end
@kernel function _aqz_k!(qz, @Const(Dz), @Const(pz), @Const(hx), @Const(hy), szx::Float64, szy::Float64)
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    @inbounds qz[i,j,k] = Dz[i,j,k]*pz[i,j,k] + szx*(hy[i,j,k] - hy[i-1,j,k]) - szy*(hx[i,j,k] - hx[i,j-1,k])
end
function _apply_A!(S::GPCG, gs, Nx, Ny, Nz)
    px, py, pz = S.P; qx, qy, qz = S.Q; hx, hy, hz = S.H
    sxy, sxz, syx, syz, szx, szy = S.s
    Dx, Dy, Dz = S.D
    _launch(gs, _h3_k!, (Nx - 1, Ny - 1, Nz - 1), hx, hy, hz, px, py, pz, Nx, Ny, Nz, S.dy*S.dz, S.dz*S.dx, S.dx*S.dy)
    _launch(gs, _q3_k!, (Nx - 1, Ny - 1, Nz - 1), qx, qy, qz, Dx, Dy, Dz, px, py, pz, hx, hy, hz, Nx, Ny, Nz, S.s)
    _hsync(gs)
    nothing
end

# qx on i 2:Nx-1, j 2:Ny, k 2:Nz; qy on i 2:Nx, j 2:Ny-1, k 2:Nz; qz on i 2:Nx, j 2:Ny, k 2:Nz-1
@kernel function _q3_k!(qx, qy, qz, @Const(Dx), @Const(Dy), @Const(Dz), @Const(px), @Const(py), @Const(pz),
                        @Const(hx), @Const(hy), @Const(hz), Nx::Int, Ny::Int, Nz::Int, s::NTuple{6,Float64})
    a, b, e = @index(Global, NTuple); i = a + 1; j = b + 1; k = e + 1
    sxy, sxz, syx, syz, szx, szy = s
    @inbounds begin
        i <= Nx - 1 && (qx[i,j,k] = Dx[i,j,k]*px[i,j,k] + sxy*(hz[i,j,k] - hz[i,j-1,k]) - sxz*(hy[i,j,k] - hy[i,j,k-1]))
        j <= Ny - 1 && (qy[i,j,k] = Dy[i,j,k]*py[i,j,k] + syz*(hx[i,j,k] - hx[i,j,k-1]) - syx*(hz[i,j,k] - hz[i-1,j,k]))
        k <= Nz - 1 && (qz[i,j,k] = Dz[i,j,k]*pz[i,j,k] + szx*(hy[i,j,k] - hy[i-1,j,k]) - szy*(hx[i,j,k] - hx[i,j-1,k]))
    end
end

_dot3(a, b) = dot(a[1], b[1]) + dot(a[2], b[2]) + dot(a[3], b[3])

function _precond!(z, r, S::GPCG, gs)
    sp = S.sep
    sp.BX .= r[1]; sp.BY .= r[2]; sp.BZ .= r[3]
    _sep_solve!(sp, gs)
    z[1] .= sp.BX; z[2] .= sp.BY; z[3] .= sp.BZ
    z
end
function _tx32!(T1, T2, B, A, M1, M2, M3, gs)
    n1, n2, n3 = size(A); m1, m2, m3 = size(M1, 2), size(M2, 2), size(M3, 2)
    mul!(reshape(T1, m1, n2*n3), transpose(M1), reshape(A, n1, n2*n3))
    _dim2!(T2, T1, M2, gs)
    mul!(reshape(B, m1*m2, m3), reshape(T2, m1*m2, n3), M3)
    B
end
function _precond32!(z, r, S::GPCG, f::GFast, gs)
    sp = S.sep; a = Float32(sp.a)
    Vx, Ux, Vy, Uy, Vz, Uz, Vxt, Vyt, Vzt = f.V; Uxt, Uyt, Uzt = f.W
    sx, sy, sz = f.s32; BX, BY, BZ = f.B32; T = f.T32
    n1 = Int32(length(r[1])); n2 = Int32(length(r[2])); ntot = n1 + n2 + Int32(length(r[3]))
    _launch(gs, _cast3_f32_k!, (Int(ntot),), BX, BY, BZ, r[1], r[2], r[3], n1, n2, ntot)
    _hsync(gs)
    X = _tx32!(T[1], T[2], BX, BX, Ux, Vy, Vz, gs); Y = _tx32!(T[3], T[4], BY, BY, Vx, Uy, Vz, gs)
    Z = _tx32!(T[5], T[6], BZ, BZ, Vx, Vy, Uz, gs)
    _launch(gs, _modes!, (length(sx), length(sy), length(sz)), X, Y, Z, sx, sy, sz, a, Float32.(sp.metric))
    _hsync(gs)
    X2 = _tx32!(T[1], T[2], BX, X, Uxt, Vyt, Vzt, gs); Y2 = _tx32!(T[3], T[4], BY, Y, Vxt, Uyt, Vzt, gs)
    Z2 = _tx32!(T[5], T[6], BZ, Z, Vxt, Vyt, Uzt, gs)
    _launch(gs, _cast3_f64_k!, (Int(ntot),), z[1], z[2], z[3], X2, Y2, Z2, n1, n2, ntot)
    _hsync(gs)
    z
end
_precf!(z, r, S, f, gs) = f.f32 ? _precond32!(z, r, S, f, gs) : _precond!(z, r, S, gs)

@kernel function _extrap_k!(xc, pc)                     # x ← 2xₙ − xₙ₋₁, and xₙ kept as the next step's xₙ₋₁
    i = @index(Global, Linear)
    @inbounds begin; v = xc[i]; xc[i] = 2v - pc[i]; pc[i] = v; end
end

function _implicit_curl!(g::GState, S::GPCG, gs)
    f = S.fast
    sp = S.sep
    weight = sp.metric .^ 2
    red = S.red
    Nx = size(g.φy, 1) - 1; Ny = size(g.φx, 2) - 1; Nz = size(g.φx, 3) - 1
    Dx, Dy, Dz = S.D
    b = S.b; x = S.x; r = S.r; z = S.z
    P = S.P; Q = S.Q
    lx1, ly1 = Int32(size(x[1], 1)), Int32(size(x[1], 2)); n1 = Int32(length(x[1]))
    lx2, ly2 = Int32(size(x[2], 1)), Int32(size(x[2], 2)); n2 = Int32(length(x[2]))
    lx3, ly3 = Int32(size(x[3], 1)), Int32(size(x[3], 2)); n3 = Int32(length(x[3]))
    ntot = n1 + n2 + n3
    nb = _red_nb(Int(ntot))
    nd_red = Int(nb) * _RED_BS
    stride = Int32(nd_red)
    _hsync(gs)
    @views begin
        b[1] .= g.φx[sp.rx...] .- g.θx[sp.rx...]
        b[2] .= g.φy[sp.ry...] .- g.θy[sp.ry...]
        b[3] .= g.φz[sp.rz...] .- g.θz[sp.rz...]
    end
    @. g.φx = g.θx + (g.φx - g.θx) / Dx
    @. g.φy = g.θy + (g.φy - g.θy) / Dy
    @. g.φz = g.θz + (g.φz - g.θz) / Dz
    _pcg_dot3_k!(gs.backend, _RED_BS)(red.p1, b[1], b[2], b[3], b[1], b[2], b[3], n1, n2, ntot, stride, weight; ndrange=nd_red)
    nbnorm = sqrt(_red_read1(red, gs, nb))
    nbnorm == 0 && return TDGL._pcg_zero_update!(g, S)
    if f === nothing
        S.warm[1] || _precond!(x, b, S, gs)
    elseif !S.warm[1]
        _precond!(x, b, S, gs); f.have2[1] = false
    elseif !f.extrap
    elseif f.have2[1]
        for c in 1:3; _launch(gs, _extrap_k!, (length(x[c]),), x[c], f.xprev[c]); end
        _hsync(gs)
    else
        for c in 1:3; copyto!(f.xprev[c], x[c]); end
        f.have2[1] = true
    end
    S.warm[1] = true
    # P outer faces remain permanently zero (initialized zero in GPCG constructor and untouched outside rx/ry/rz)
    _launch(gs, _pcg_p_upd_k!, (Int(ntot),), P[1], P[2], P[3], x[1], x[2], x[3], 0.0,
            lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot)
    _hsync(gs)
    _apply_A!(S, gs, Nx, Ny, Nz)
    _pcg_res_rnorm_k!(gs.backend, _RED_BS)(red.p1, r[1], r[2], r[3], b[1], b[2], b[3], Q[1], Q[2], Q[3],
                                           lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot, stride, weight; ndrange=nd_red)
    rn = sqrt(_red_read1(red, gs, nb))
    it = 0
    if nbnorm > 0 && rn > S.tol * nbnorm
        f === nothing ? _precond!(z, r, S, gs) : _precf!(z, r, S, f, gs)
        _launch(gs, _pcg_p_upd_k!, (Int(ntot),), P[1], P[2], P[3], z[1], z[2], z[3], 0.0,
                lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot)
        _hsync(gs)
        if f !== nothing && f.f32
            for c in 1:3; copyto!(f.zold[c], z[c]); end
        end
        _pcg_dot3_k!(gs.backend, _RED_BS)(red.p1, r[1], r[2], r[3], z[1], z[2], z[3], n1, n2, ntot, stride, weight; ndrange=nd_red)
        rz = _red_read1(red, gs, nb)
        tol_bn = S.tol * nbnorm
        while it < S.maxit
            it += 1
            _apply_A!(S, gs, Nx, Ny, Nz)
            # Sync #1: pAp across all 3 components without SubArrays
            _pcg_pAp_k!(gs.backend, _RED_BS)(red.p1, P[1], P[2], P[3], Q[1], Q[2], Q[3],
                                             lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot, stride, weight; ndrange=nd_red)
            pAp = _red_read1(red, gs, nb)
            α = rz / pAp
            # Sync #2: fused x += αP, r -= αQ + ‖r‖²
            _pcg_xr_rnorm_k!(gs.backend, _RED_BS)(red.p1, x[1], x[2], x[3], r[1], r[2], r[3],
                                                  P[1], P[2], P[3], Q[1], Q[2], Q[3], α,
                                                  lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot, stride, weight; ndrange=nd_red)
            sqrt(_red_read1(red, gs, nb)) <= tol_bn && break
            f === nothing ? _precond!(z, r, S, gs) : _precf!(z, r, S, f, gs)
            # Sync #3: fused (r·z, r·zold) + zold = z (or just r·z for non-f32)
            if f !== nothing && f.f32
                zo = f.zold
                _pcg_rz_zold_k!(gs.backend, _RED_BS)(red.p1, red.p2, r[1], r[2], r[3], z[1], z[2], z[3],
                                                     zo[1], zo[2], zo[3], n1, n2, ntot, stride, weight; ndrange=nd_red)
                rz2, rzold = _red_read2(red, gs, nb)
                β = (rz2 - rzold) / rz
            else
                _pcg_dot3_k!(gs.backend, _RED_BS)(red.p1, r[1], r[2], r[3], z[1], z[2], z[3], n1, n2, ntot, stride, weight; ndrange=nd_red)
                rz2 = _red_read1(red, gs, nb)
                β = rz2 / rz
            end
            rz = rz2
            _launch(gs, _pcg_p_upd_k!, (Int(ntot),), P[1], P[2], P[3], z[1], z[2], z[3], β,
                    lx1, ly1, n1, lx2, ly2, n2, lx3, ly3, ntot)
            _hsync(gs)
        end
    end
    S.iters[1] = it
    @views begin
        g.φx[sp.rx...] .= g.θx[sp.rx...] .+ x[1]
        g.φy[sp.ry...] .= g.θy[sp.ry...] .+ x[2]
        g.φz[sp.rz...] .= g.θz[sp.rz...] .+ x[3]
    end
    g
end
# the explicit curl-curl with a conductivity per link (scale_increment!)
function _scale_increment!(g::GState, D, gs)
    _hsync(gs)
    @. g.φx = g.θx + (g.φx - g.θx) / D[1]
    @. g.φy = g.θy + (g.φy - g.θy) / D[2]
    @. g.φz = g.θz + (g.φz - g.θz) / D[3]
    g
end

