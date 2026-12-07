# Manufactured powers in a conducting box. A constant δ eliminates the
# diffusion part locally. A single electric link tests the two half-resistors.
function regional_joule_checks(thermal_step)
    gr = Grid(10,8,6;dx=.5,buf=2); base = box_masks(gr)
    cut = gr.x1+4; mat = ones(UInt8,size(base.f)); mat[cut+1:end,:,:] .= 2
    mk = Masks(base.f,base.τx,base.τy,base.τz,base.τψ,nothing,mat)
    bands = (Band(),Band(Γ=.4)); model(σ) = Model(bands,[0. .1;.1 0.];κ=2.,σn=σ,T=0.)
    hp = Heat(D_T=0.,gamma_bath=0.,eta=1.,margin=0,cap=10.,joule=true)
    st = Stepper(model(1.),gr,mk;heat=hp,materials=[model(2.5)],qp_exchange=.1,σvac=.1,implicit=true,threads=false)
    s = initial_state(st.model,gr,mk,0.;materials=st.mt.models); q = st.qpx
    foreach(copyto!,s.F,s.G); fill!(q.δ,.2)
    I = CartesianIndex(cut,gr.y1+3,gr.z1+2); e = CartesianIndex(1,0,0)
    s.φx[I] = s.θx[I]+st.dt*gr.dx  # |E|=1 only here
    T = thermal_step(s,st)
    g1 = q.s[1]*.1   # Γ1=g1(stiffness)=1, σ1=1
    conductance = 2/(1+1/2.5)
    @test T[I-e]/st.dt ≈ g1*.2^2
    @test T[I+2e]/st.dt ≈ 2.5g1*.2^2
    @test T[I]/st.dt ≈ conductance^2/2 + g1*.2^2
    @test T[I+e]/st.dt ≈ conductance^2/5 + 2.5g1*.2^2
    @test (T[I]+T[I+e]-T[I-e]-T[I+2e])/st.dt ≈ conductance
end
