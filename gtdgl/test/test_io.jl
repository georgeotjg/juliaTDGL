# Checkpoints: resuming = continuing, to the bit (with band substeps and extrapolated links), and
# previous JLD2 states without a stored link history remain readable.
@testset "checkpoints" begin
    par, ini, fin, mk = _load_case("k25_R4_prod")
    st = _stepper_12(par, mk)
    run(s, n) = (for _ in 1:n; step!(s, st; H=par["H"], HJ=par["HJ"]); end; s)
    a = run(_state_from(st.grid, ini), par["N1"])
    b = run(_state_from(st.grid, ini), par["N1"] ÷ 2)
    path = joinpath(mktempdir(), "state_test.jld2")
    save_state(path, b; jp=3, J=par["J"])
    c, w = load_state(path, st.grid)
    @test w["jp"] == 3 && w["nbands"] == 2 && startswith(w["tdgl_version"], "TDGL")
    run(c, par["N1"] - par["N1"] ÷ 2)
    @test _same(c.G[1], a.G[1]) && _same(c.G[2], a.G[2]) && _same(c.θx, a.θx) && _same(c.hz, a.hz)
    @test _same(c.G[2], fin["G2"])
    mktempdir() do dir
        ck = checkpoint_path(dir, "J+")
        other = joinpath(dir, "state_J+.mat")
        write(other, "not a checkpoint")
        @test ck == joinpath(dir, "state_J+.jld2") && !isfile(ck)
        @test_throws ArgumentError read_state(other)
        @test_throws ArgumentError save_state(other, b)
        @test read(other, String) == "not a checkpoint"
        JLD2.jldopen(ck, "w") do f
            for key in ("G1", "G2", "thetax", "thetay", "thetaz", "hx", "hy", "hz")
                f[key] = w[key]
            end
        end
        old, _ = load_state(ck, st.grid)
        @test old.G == b.G
        @test (old.φx, old.φy, old.φz) == (b.θx, b.θy, b.θz)
        @test (old.hx, old.hy, old.hz) == (b.hx, b.hy, b.hz)
        @test checkpoint_path(dir, "J+") == ck
    end
end
