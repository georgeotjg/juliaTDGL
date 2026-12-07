# ============================================================================
#  terms.jl — optional terms: heat and interband drag (from release 1.2, off by default)
#
#  Heat: a temperature field theta(r, t) above the bath, eps_mu = a_mu - theta on every node.
#      d_t theta = D_T lap theta + eta [ sum_mu Gamma_mu |d_t Psi_mu|^2 + sigma_n |E|^2 ] - gamma (theta - T)
#  (implicit in the bath term, explicit in the rest).  The source is the dissipation of the
#  functional, not j^2 (which would heat a Meissner state).  `margin` cells next to the injection
#  faces are not counted: there the normal current converts into supercurrent and E != 0 even in
#  the silent state (contact heat, which leads would remove).  The cap theta = 1.5 is a numerical
#  brake: a run that reaches it is not quoted.  `joule = false` reproduces the heat runs of release 1.x
#  made before the Joule term existed.
#
#  Drag: the mixed-gradient term nu_{mu nu} Re[(D Psi_mu)^* . D Psi_nu] of the functional
#  (Silaev-Babaev): band mu feels nu_{mu nu} D^2 Psi_nu, and the supercurrent carries
#  nu_{mu nu} Im(Psi_mu^* D Psi_nu + Psi_nu^* D Psi_mu).
# ============================================================================

"""
    Heat(; D_T=0.25, gamma_bath=0.2, eta=0.05, joule=false, margin=0)

The temperature field (coefficients in t_GL and ξ₁).
"""
Base.@kwdef struct Heat
    D_T::Float64 = 0.25
    gamma_bath::Float64 = 0.2
    eta::Float64 = 0.05
    joule::Bool = false
    margin::Int = 0
    cap::Float64 = 1.5
    cut::Float64 = 0.45          # a ladder point with max θ above this is cut ('T')
    historical_sweep::Bool = false  # 1.2 CPU reproduction of uniform diffusion
end

Heat(D, γ, η, joule, margin, cap, cut) = Heat(D, γ, η, joule, margin, cap, cut, false)

mutable struct HeatField
    h::Heat
    θ::A3r
    previous::A3r                 # reusable diffusion stencil input
    T::Float64                    # bath
    diag::Vector{Float64}         # mean dissipation of Ψ, nodes at the cap, mean |E|²
end

HeatField(h, θ, bath, diag) = HeatField(h, θ, similar(θ), bath, diag)

# drag coefficients of band µ on band ν for one step: (ν_µν rx/Γ̂_µ, ν_µν ry/Γ̂_µ, ν_µν rz/Γ̂_µ)
_drag_coef(ν::Float64, rx, ry, rz, Γh) = ((ν * rx) / Γh, (ν * ry) / Γh, (ν * rz) / Γh)

# The same local metric is used for an instantaneous intrinsic velocity and a
# finite increment. Keep the inverse squared time factor outside the sum.
@inline function _intrinsic_power(Γ, γk, g, d, invdt2)
    γk == 0 && return Γ * (abs2(d) * invdt2)
    γ2 = γk * γk
    r = real(conj(g) * d)
    (Γ / sqrt(1 + γ2 * abs2(g))) * ((abs2(d) + γ2 * (r * r)) * invdt2)
end

"""
    intrinsic_power(band::Band, ψ, velocity)

Instantaneous dimensionless condensate power density at one material node.
Supply the local band parameters and the intrinsic covariant velocity in the
same gauge as ψ, before the QP turn. The radial and tangential KWT metric
weights are Γ√(1+γ²|ψ|²) and Γ/√(1+γ²|ψ|²). For TDGL both equal Γ.
Joule heating, cell volume and time integration are separate. To evaluate a
field, broadcast over co-located states and velocities with `Ref(band)`.
"""
@inline intrinsic_power(band::Band, ψ::Number, velocity::Number) =
    _intrinsic_power(band.Γ, band.γkwt, ψ, velocity, 1.0)

@inline _band_heat(Γ::Float64, γk::Float64, g::ComplexF64, f::ComplexF64, invdt2::Float64) =
    _intrinsic_power(Γ, γk, g, f - g, invdt2)

# Neumann faces belong to the same time level as the interior stencil.
function _temperature_input!(hf, gr, historical)
    T = hf.θ
    (;x1,x2,y1,y2,z1,z2) = gr
    @inbounds for k in z1:z2+1, j in y1:y2+1
        T[x1, j, k] = T[x1+1, j, k]; T[x2+1, j, k] = T[x2, j, k]
    end
    @inbounds for k in z1:z2+1, i in x1:x2+1
        T[i, y1, k] = T[i, y1+1, k]; T[i, y2+1, k] = T[i, y2, k]
    end
    @inbounds for j in y1:y2+1, i in x1:x2+1
        T[i, j, z1] = T[i, j, z1+1]; T[i, j, z2+1] = T[i, j, z2]
    end
    historical && return T
    copyto!(hf.previous, T)
end

"""
    heat_step!(s, st)

One step of the temperature field.  Runs after the intrinsic band update, before the QP phase turn.
F − G is the intrinsic increment of Ψ and θ − φ (after the swap of the previous step) the change of the
link phases, so E_x = Δθ_x/(dx dt). The condensate source uses the square of the mean intrinsic
rate over the outer step, with the KWT metric evaluated at its start. Its time integral approximates
physical dissipation when the outer step resolves the relaxing modes. Extra RKL/RKC stages extend
stability; their count alone does not control the error in deposited heat.
"""
function heat_step!(s::State{N}, st) where N
    hf = st.heat
    hp = hf.h; T = hf.θ; gr = st.grid; dt = st.dt
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    dx2 = dx^2; dy2 = dy^2; dz2 = dz^2
    γ = hp.gamma_bath; η = hp.eta; θb = hf.T
    den = 1 + dt * γ
    invdt2 = 1 / (dt * dt)
    st.mt === nothing || return _heat_step_mat!(s, st)
    σn = st.model.σn
    Γ = ntuple(µ -> st.model.bands[µ].Γ, N); γk = ntuple(µ -> st.model.bands[µ].γkwt, N)
    R = _temperature_input!(hf, gr, hp.historical_sweep)
    nclamp = 0; sumd = 0.0; sumE = 0.0; cnt = 0
    m = hp.margin
    lo = x1 + m; hi = x2 + 1 - m
    cx = invdt2 / dx2; cy = invdt2 / dy2; cz = invdt2 / dz2
    f = st.masks.f
    @inbounds for k in z1+1:z2, j in y1+1:y2, i in x1+1:x2
        q = R[i,j,k]
        lap = (R[i+1,j,k] - 2q + R[i-1,j,k]) / dx2 + (R[i,j+1,k] - 2q + R[i,j-1,k]) / dy2 +
              (R[i,j,k+1] - 2q + R[i,j,k-1]) / dz2
        dentro = lo < i < hi
        src = 0.0
        if dentro
            src = _band_heat(Γ[1], γk[1], s.G[1][i,j,k], s.F[1][i,j,k], invdt2)
            for µ in 2:N
                src += _band_heat(Γ[µ], γk[µ], s.G[µ][i,j,k], s.F[µ][i,j,k], invdt2)
            end
        end
        sumd += src; cnt += 1
        if hp.joule
            e2 = 0.0
            if dentro && f[i,j,k] > 0
                ex = 0.5 * (abs2(s.θx[i-1,j,k] - s.φx[i-1,j,k]) + abs2(s.θx[i,j,k] - s.φx[i,j,k])) * cx
                ey = 0.5 * (abs2(s.θy[i,j-1,k] - s.φy[i,j-1,k]) + abs2(s.θy[i,j,k] - s.φy[i,j,k])) * cy
                ez = 0.5 * (abs2(s.θz[i,j,k-1] - s.φz[i,j,k-1]) + abs2(s.θz[i,j,k] - s.φz[i,j,k])) * cz
                e2 = ex + ey + ez
            end
            sumE += e2
            # two normal fluids: the heat of their potential gradients and of the exchange (exchange.jl, qp_joule)
            qj = (st.qpx !== nothing && dentro && f[i,j,k] > 0) ? qp_joule(st.qpx, i, j, k, gr) : 0.0
            acc = q + dt * (hp.D_T * lap + η * ((src + σn * e2) + qj))
        else
            acc = q + dt * (hp.D_T * lap + η * src)
        end
        θn = (acc + dt * γ * θb) / den
        if θn < 0
            θn = 0.0
        elseif θn > hp.cap
            θn = hp.cap; nclamp += 1
        end
        T[i,j,k] = θn
    end
    hf.diag[1] = cnt == 0 ? 0.0 : sumd / cnt
    hf.diag[2] = Float64(nclamp)
    hf.diag[3] = cnt == 0 ? 0.0 : sumE / cnt
    s
end

# Return mean E² (diagnostic) and heat density, separately. D carries the
# field operator's σ_link/σref. Thermal masks select the receiving nodes.
@inline function _electric_pair(θ, φ, D, left, right, scale, σref, σnode)
    @inbounds begin
        l = abs2(θ[left] - φ[left]); r = abs2(θ[right] - φ[right])
        e2 = 0.5 * (l+r) * scale
        power = D === nothing ? σnode*e2 :
            0.5 * scale * σref^2/σnode * (D[left]^2*l + D[right]^2*r)
        return e2, power
    end
end

@inline function _regional_electric(θx,θy,θz,φx,φy,φz,D,i,j,k,cx,cy,cz,σref,σnode)
    I = CartesianIndex(i,j,k)
    x, px = _electric_pair(θx,φx,D === nothing ? nothing : D[1],CartesianIndex(i-1,j,k),I,cx,σref,σnode)
    y, py = _electric_pair(θy,φy,D === nothing ? nothing : D[2],CartesianIndex(i,j-1,k),I,cy,σref,σnode)
    z, pz = _electric_pair(θz,φz,D === nothing ? nothing : D[3],CartesianIndex(i,j,k-1),I,cz,σref,σnode)
    x+y+z, px+py+pz
end

function _heat_step_mat!(s::State{N}, st) where N
    hf = st.heat; mt = st.mt
    hp = hf.h; T = hf.θ; gr = st.grid; dt = st.dt
    (; x1, x2, y1, y2, z1, z2, dx, dy, dz) = gr
    dx2 = dx^2; dy2 = dy^2; dz2 = dz^2
    γ = hp.gamma_bath; η = hp.eta; θb = hf.T
    den = 1 + dt * γ
    invdt2 = 1 / (dt * dt)
    DT = mt.DT; idx = mt.idx
    hm(a, b) = a == b ? a : 2a * b / (a + b)
    uni = all(==(hp.D_T), DT)
    R = _temperature_input!(hf, gr, uni && hp.historical_sweep)
    nclamp = 0; sumd = 0.0; sumE = 0.0; cnt = 0
    m = hp.margin
    lo = x1 + m; hi = x2 + 1 - m
    cx = invdt2 / dx2; cy = invdt2 / dy2; cz = invdt2 / dz2
    f = st.masks.f
    @inbounds for k in z1+1:z2, j in y1+1:y2, i in x1+1:x2
        q = R[i,j,k]
        flux = if uni
            hp.D_T * ((R[i+1,j,k] - 2q + R[i-1,j,k]) / dx2 + (R[i,j+1,k] - 2q + R[i,j-1,k]) / dy2 +
                      (R[i,j,k+1] - 2q + R[i,j,k-1]) / dz2)
        else
            d0 = DT[idx[i,j,k]]
            (hm(d0, DT[idx[i+1,j,k]]) * (R[i+1,j,k] - q) + hm(d0, DT[idx[i-1,j,k]]) * (R[i-1,j,k] - q)) / dx2 +
            (hm(d0, DT[idx[i,j+1,k]]) * (R[i,j+1,k] - q) + hm(d0, DT[idx[i,j-1,k]]) * (R[i,j-1,k] - q)) / dy2 +
            (hm(d0, DT[idx[i,j,k+1]]) * (R[i,j,k+1] - q) + hm(d0, DT[idx[i,j,k-1]]) * (R[i,j,k-1] - q)) / dz2
        end
        md = mt.models[idx[i,j,k]]
        dentro = lo < i < hi
        src = 0.0
        if dentro
            for µ in 1:N
                src += _band_heat(md.bands[µ].Γ, md.bands[µ].γkwt, s.G[µ][i,j,k], s.F[µ][i,j,k], invdt2)
            end
        end
        sumd += src; cnt += 1
        if hp.joule
            e2, power = 0.0, 0.0
            if dentro && f[i,j,k] > 0
                e2, power = _regional_electric(s.θx,s.θy,s.θz,s.φx,s.φy,s.φz,st.D,
                                               i,j,k,cx,cy,cz,st.model.σn,md.σn)
            end
            sumE += e2
            qj = (st.qpx !== nothing && dentro && f[i,j,k] > 0) ? qp_joule(st.qpx, i, j, k, gr) : 0.0
            acc = q + dt * (flux + η * ((src + power) + qj))
        else
            acc = q + dt * (flux + η * src)
        end
        θn = (acc + dt * γ * θb) / den
        if θn < 0
            θn = 0.0
        elseif θn > hp.cap
            θn = hp.cap; nclamp += 1
        end
        T[i,j,k] = θn
    end
    hf.diag[1] = cnt == 0 ? 0.0 : sumd / cnt
    hf.diag[2] = Float64(nclamp)
    hf.diag[3] = cnt == 0 ? 0.0 : sumE / cnt
    s
end
