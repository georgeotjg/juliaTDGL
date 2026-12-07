# Compare an uninterrupted contact example with resuming both first-rung states.
using TDGL, LinearAlgebra
BLAS.set_num_threads(1)
length(ARGS) == 2 || error("usage: check_restart.jl COMPLETED_CONTACT NEW_DIRECTORY")
original, replay = abspath.(ARGS)
ispath(replay) && error("Choose a new replay directory")
input = joinpath(original, "run.toml")
c = load_config(input)
c.protocol.keep_rung_states || error("This example needs keep_rung_states = true")
base(dir, label) = joinpath(dir, "restart", "state_$label.jld2")
labels = ("J+", "J-")
checkpoints = String[]
for label in labels
    TDGL.ladder_done(base(original, label)) || error("Unfinished source ladder $label")
    rungs = joinpath(original, "restart", "rungs")
    name = only(filter(n -> startswith(n, "state_$(label)_J") && endswith(n, "0.0000.jld2"), readdir(rungs)))
    state = joinpath(rungs, name)
    _, meta = load_state(state, c.grid)
    @assert meta["jp"] == 1
    push!(checkpoints, state)
end
mkpath(joinpath(replay, "restart"))
for (label, checkpoint) in zip(labels, checkpoints)
    cp(checkpoint, base(replay, label))
end
result = run_config(input; out_dir=replay, resume=true)
@assert result.brackets !== nothing
for (label, checkpoint) in zip(labels, checkpoints)
    @assert TDGL.ladder_done(base(replay, label))
    initial, _ = load_state(checkpoint, c.grid)
    expected, refmeta = load_state(base(original, label), c.grid)
    actual, meta = load_state(base(replay, label), c.grid)
    @assert meta["jp"] == refmeta["jp"] == 2
    @assert any(initial.G[i] != actual.G[i] for i in eachindex(actual.G))
    arrays(s) = (s.G..., s.θx, s.θy, s.θz, s.φx, s.φy, s.φz, s.hx, s.hy, s.hz)
    for (a,b) in zip(arrays(expected), arrays(actual))
        @assert reinterpret(UInt8,vec(a)) == reinterpret(UInt8,vec(b))
    end
    @assert isequal(meta["V"],refmeta["V"]) && meta["J"] == refmeta["J"]
    flux = rectangular_flux(actual.hz, c.grid, c.grid.z1+1; x=(0.,1.), y=(0.,1.))
    println(label, " first rung -> second rung, matching fields, voltage history and links; flux = ",flux)
end
