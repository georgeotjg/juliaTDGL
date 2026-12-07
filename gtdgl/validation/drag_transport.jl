# Fixed-duration rungs. Compare all policies using the same physical times,
# gauge-invariant voltage planes and prepared state. No extrapolation to infinite time.
using TDGL, LinearAlgebra, Printf, Statistics
BLAS.set_num_threads(1)
function measure(rot,scale)
    grid = Grid(12,6,4;dx=.5)
    md = two_band(xi_ratio=2.,κ=2.,gamma_kwt=4.,gamma12=.02)
    mk = box_masks(grid)
    st = Stepper(md,grid,mk; drag=.2,qp_exchange=.15,qp_split=[.75,.25],rotframe=rot,dt_scale=scale,threads=false)
    s = initial_state(md,grid,mk,.03)
    vi,vo = grid.x1+2, grid.x2-1
    phase = zeros(grid.y2-grid.y1+2,grid.z2-grid.z1+2)
    # Sixty time units settle each rung, then sample for another sixty.
    half = round(Int,60/st.dt)
    for drive in (1.6,2.2,2.8,3.4)
        last = copy(phase); total = zero(phase); turns = zero(phase); mid = zero(phase)
        TDGL._path_phase!(last,s.G[1],s,grid,vi,vo)
        imbalance = 0.
        for n in 1:2half
            step!(s,st;H=.03,HJ=selffield(st,drive))
            TDGL._path_phase!(phase,s.G[1],s,grid,vi,vo)
            inc = phase .- last
            turns .+= round.(inc ./ (2pi))
            TDGL._unwrap!(total,phase,last)
            if n == half
                copyto!(mid,total); fill!(turns,0)
            elseif n > half
                imbalance = max(imbalance,maximum(abs,st.qpx.δ))
            end
        end
        t = half*st.dt
        @printf("frame=%5s scale=%.4f dt=%.8g stages=%s J=%.2f Vdc=%.8g net_turn_rate=%.8g max_delta_mu=%.7g T=%.5g\n",
                rot,scale,st.dt,string(st.rkl),drive,-mean(total-mid)/t,abs(mean(turns))/t,imbalance,t)
        flush(stdout)
    end
end
for (rot,scale) in ((true,.5),(false,.5),(true,.125),(false,.125),(false,.0625))
    measure(rot,scale)
end
