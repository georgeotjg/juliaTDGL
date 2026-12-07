# Two active temperature cells, with insulating ghost faces. Their sum and
# difference give independent analytic predictions for the discrete update.
function diffusion_pair_checks(advance!)
    gr = Grid(3,2,2;dx=.5)
    base = box_masks(gr)
    md = Model((Band(),),zeros(1,1);κ=2.)
    i,j,k = gr.x1+1,gr.y1+1,gr.z1+1
    for medium in (:uniform,:same_regions,:interface), flipped in (false,true), n in (1,9)
        regional = medium != :uniform
        D1 = .25
        D2 = medium == :interface ? .125 : D1
        ids = ones(UInt8,size(base.f))
        ids[i+1:end,:,:] .= 2
        mk = regional ? Masks(base.f,base.τx,base.τy,base.τz,base.τψ,base.vac,ids) : base
        options = regional ? (;materials=[md],heat_DT=[D1,D2]) : (;)
        st = Stepper(md,gr,mk;threads=false,dt_scale=.2,implicit=false,rkl=false,
                     heat=Heat(;D_T=D1,eta=0.,gamma_bath=0.),options...)
        seed = initial_state(md,gr,mk,0.)
        a,b = flipped ? (.2,.8) : (.8,.2)
        st.heat.θ[i,j,k] = a
        st.heat.θ[i+1,j,k] = b
        advance!(seed,st,n)
        u,v = st.heat.θ[i,j,k],st.heat.θ[i+1,j,k]
        r = st.dt*(2D1*D2/(D1+D2))/gr.dx^2
        @test u+v ≈ a+b atol=3e-15
        @test u-v ≈ (a-b)*(1-2r)^n atol=3e-15
    end
end
