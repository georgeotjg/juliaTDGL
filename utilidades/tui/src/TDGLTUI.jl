# Terminal menu for TDGL runs. Closing it NEVER stops Julia. Standard library only: it does not load
# the solver. A package of its own so that its compiled code is cached (precompile workload at the end):
# the first start compiles it once, every later one takes a fraction of a second.
#
#   julia utilidades/scripts/tdgl_tui.jl              interactive (live runs; a = all)
#   julia utilidades/scripts/tdgl_tui.jl --once       print the table once (--all: every run)
#   julia utilidades/scripts/tdgl_tui.jl RUNDIR       details of one run directory
#   julia utilidades/scripts/tdgl_tui.jl --add-dir [PATH]   watch a folder of runs from now on
#   julia utilidades/scripts/tdgl_tui.jl --rm-dir PATH      stop watching it;  --dirs lists them
#   julia utilidades/scripts/tdgl_tui.jl --help
module TDGLTUI
using Dates, Printf, Sockets, TOML
include("json_min.jl"); using .JSONMin

const SOFTWARE = realpath(joinpath(realpath(@__DIR__), "..", "..", ".."))
include(joinpath(SOFTWARE,"gtdgl","scripts","backend.jl"))
const WORKSPACE = if isfile(joinpath(@__DIR__, "workspace.jl"))
    include("workspace.jl")
else
    (; root=SOFTWARE, archive=nothing, relocated=())
end
const BASE = WORKSPACE.root
const UTILITIES = joinpath(SOFTWARE, "utilidades")
const LANZAR = joinpath(UTILITIES, "scripts", "pin_cpu.sh")
const FORMAS = joinpath(UTILITIES, "shapes")
const EDITOR = joinpath(UTILITIES, "editor", "server.jl")
const RUNS = joinpath(UTILITIES, "runs")
const GTDGL = joinpath(SOFTWARE, "gtdgl")
const GPU_PROJECT = joinpath(SOFTWARE, "gpu", "TDGLGPU")
const GPU_RUN = joinpath(GPU_PROJECT, "scripts", "run_gpu.jl")
const GTDGL_RUN = joinpath(GTDGL, "scripts", "run.jl")
_carpetas_file() = joinpath(get(ENV, "XDG_CONFIG_HOME", joinpath(homedir(), ".config")), "tdgl_tui", "carpetas.txt")

# --- small path helpers (Base has no glob) -----------------------------------------------------
_subdirs(d) = isdir(d) ? [joinpath(d, x) for x in readdir(d) if isdir(joinpath(d, x))] : String[]
_oculta(rel) = any(x -> startswith(x, ".") || startswith(x, "trash_"), splitpath(rel))
"""Files named `name` under `d`, at any depth (`**/name`), skipping hidden and trash_ folders."""
function _rbuscar(d, name)
    out = String[]
    isdir(d) || return out
    for (raiz, dirs, files) in walkdir(d; onerror=_ -> nothing)
        filter!(x -> !startswith(x, ".") && !startswith(x, "trash_"), dirs)
        name in files && push!(out, joinpath(raiz, name))
    end
    sort!(out)
end
"""`d/name`, `d/*/name` and `d/*/*/name` that exist."""
_hasta2(d, name) = filter(isfile, vcat(joinpath(d, name), [joinpath(x, name) for x in _subdirs(d)],
                                        [joinpath(y, name) for x in _subdirs(d) for y in _subdirs(x)]))
_mtime(p) = try mtime(p) catch; 0.0 end
_leer(p) = try read(p, String) catch; "" end
function _realpath(p)
    ispath(p) && return realpath(p)
    path = abspath(p)
    for (from, to) in WORKSPACE.relocated
        if path == from || startswith(path, from * "/")
            relocated = joinpath(to, relpath(path, from))
            ispath(relocated) && return realpath(relocated)
        end
    end
    archive = WORKSPACE.archive
    if archive !== nothing && startswith(path, BASE * "/")
        old = joinpath(archive, relpath(path, BASE))
        ispath(old) && return realpath(old)
    end
    path
end
function _dentro(p, d)
    path, dir = _realpath(p), _realpath(d)
    path != dir && startswith(path * "/", rstrip(dir, '/') * "/")
end
_managed_gtdgl(d) = isfile(joinpath(d, ".tdgl-tui-run"))

# The menu's own runs come first. Look for other runs/ folders at the first two levels
# of each project root. Explicitly added folders are searched in full.
const ROOTS_PROYECTO = String[]       # filled at start (not at precompile time): runs/ folders appear
function _raices_proyecto()
    r = [joinpath(UTILITIES, "runs")]
    projects = WORKSPACE.archive === nothing ? (BASE,) : (BASE, WORKSPACE.archive)
    cands = String[]
    for root in projects
        dirs = _subdirs(root)
        append!(cands, [joinpath(d, "runs") for d in [root; dirs; [y for x in dirs for y in _subdirs(x)]]])
    end
    for d in sort(cands)
        if isdir(d) && !_oculta(relpath(d, BASE))
            dir = realpath(d)
            dir in r || push!(r, dir)
        end
    end
    empty!(ROOTS_PROYECTO); append!(ROOTS_PROYECTO, r)
end
const EXTRA = String[]
const ROOTS = String[]

function _carpetas_guardadas()
    p = _carpetas_file()
    isfile(p) || return String[]
    [strip(x) for x in eachline(p) if !isempty(strip(x)) && !startswith(lstrip(x), "#")]
end

function _recargar_carpetas()
    isempty(ROOTS_PROYECTO) && _raices_proyecto()
    extra = vcat(split(get(ENV, "TDGL_TUI_EXTRA", ""), ":"), _carpetas_guardadas())
    extra = unique([_realpath(expanduser(p)) for p in extra if !isempty(p)])
    empty!(EXTRA); append!(EXTRA, filter(isdir, extra))
    empty!(ROOTS); append!(ROOTS, ROOTS_PROYECTO); append!(ROOTS, [d for d in EXTRA if !(d in ROOTS_PROYECTO)])
end

"""%XX escapes decoded as bytes, so that a UTF-8 letter (%C3%A9 = é) comes back as one letter."""
function _pct_bytes(t)
    b = UInt8[]; i = 1; u = codeunits(t)
    while i <= length(u)
        if u[i] == UInt8('%') && i + 2 <= length(u) && (x = tryparse(UInt8, String(u[i+1:i+2]); base=16)) !== nothing
            push!(b, x); i += 3
        else
            push!(b, u[i]); i += 1
        end
    end
    String(b)
end

"""A path typed, pasted or dragged from a file manager ('...', file:///..., ~/...)."""
function _ruta_pegada(t)
    t = strip(strip(t), ['\'', '"'])
    if startswith(t, "file://")
        t = _pct_bytes(t[8:end])
    end
    abspath(expanduser(isempty(t) ? "." : t))
end

function _cambiar_carpeta(d, quitar::Bool)
    d = rstrip(_realpath(d), '/')
    guardadas = unique([rstrip(_realpath(expanduser(x)), '/') for x in _carpetas_guardadas()])
    !quitar && !isdir(d) && return "not a folder: $d"
    quitar && !(d in guardadas) && return "not in the list: $d"
    quitar ? filter!(!=(d), guardadas) : (d in guardadas || push!(guardadas, d))
    p = _carpetas_file(); mkpath(dirname(p)); write(p, join(guardadas .* "\n"))
    _recargar_carpetas()
    (quitar ? "no longer watching " : "watching ") * d
end

const CATALOG = [
    ("SIM", "clean box: control, η must be 0"),
    ("WEDGE", "sawtooth notch on face y1 (geometric diode)"),
    ("WEDGE_REF", "WEDGE mirrored in y (sign control)"),
    ("WEDGE_BOTH", "notches on y1 and y2"),
    ("ESFERA", "through cylinder of reduced f (pins, does not rectify)"),
    ("ARRAY", "three cylinders of growing radius"),
    ("ESF_CUNA", "cylinder + notch"),
    ("FGRAD", "sawtooth in f(y), no hole"),
    ("SAWROW", "row of five notches"),
    ("SPHROW", "three cylinders (R=3,6,4)"),
    ("SAWSPH", "notches + cylinders"),
    ("STAGGER", "staggered triangles"),
    ("FUNNEL", "two rows of triangles (funnels); one apex touches y2"),
    ("FUNNEL_IN", "FUNNEL with the apex away from y2"),
    ("TRI_Y1", "one triangle with its base on face y1"),
    ("TRI_Y1_INV", "triangle with its apex on y1"),
    ("RECT_Y1", "11×5 rectangle on y1"),
    ("HEX", "hexagonal hole"),
    ("HEX_STAG", "hexagonal hole + triangles around it"),
]
const USADAS = ("SIM", "WEDGE", "WEDGE_REF", "STAGGER", "FUNNEL")
const CATALOG_VISIBLE = [c for c in CATALOG if c[1] in USADAS]
const CATALOG_OTRAS = [c for c in CATALOG if !(c[1] in USADAS)]

# --- processes --------------------------------------------------------------------------------
"""True only if a Julia process of THIS run is alive. STATUS 'done' means off (the .pid file stays
and Linux reuses the number)."""
function _alive(pid::AbstractString, status::AbstractString="")
    st = lowercase(status)
    (occursin(" done", st) || endswith(rstrip(st), "done")) && return false
    all(isdigit, pid) && !isempty(pid) || return false
    proc = "/proc/$pid"
    isdir(proc) || return false
    occursin("julia", lowercase(_leer("$proc/comm")))
end

function _ps(pid)
    try
        o = split(read(`ps -o etime=,pcpu= -p $pid`, String))
        length(o) >= 2 && return (String(o[1]), o[2] * "%")
    catch
    end
    ("—", "—")
end

"""True when the script loads the TDGL package (using/import in its first 16 kB)."""
function _carga_tdgl(script)
    cab = try String(read(open(script), 16384)) catch; return false end
    occursin(r"^\s*(using|import)\s+TDGL\b"m, cab)
end

"""Julia processes running a .jl of this project that the menu did not launch (campaign or
verification scripts): one row each, so they show as live."""
function _julia_externos(conocidos::Set{String})
    filas = Dict{String,Any}[]
    for pid in readdir("/proc")
        (all(isdigit, pid) && !(pid in conocidos) && pid != string(getpid())) || continue
        proc = "/proc/$pid"
        occursin("julia", lowercase(_leer("$proc/comm"))) || continue
        args = filter(!isempty, split(_leer("$proc/cmdline"), '\0'))
        i = findfirst(a -> endswith(a, ".jl"), args)
        i === nothing && continue
        jl = args[i]
        cwd = try readlink("$proc/cwd") catch; BASE end
        script = isabspath(jl) ? jl : normpath(joinpath(cwd, jl))
        basename(dirname(script)) == "test" && continue
        # the menu and the editor server themselves are not runs (another open menu would show up live)
        (basename(script) in ("tdgl_tui.jl", "server.jl") || occursin("/tui/", script)) && continue
        (_dentro(script, BASE) || any(d -> _dentro(script, d), EXTRA) || _carga_tdgl(script)) || continue
        rundir = dirname(script)
        # A just-launched run may still be compiling and have no STATUS.txt yet.
        id = findfirst(==("--dir"), args)
        if script in (GTDGL_RUN, GPU_RUN) && id !== nothing && id < length(args)
            d = isabspath(args[id+1]) ? args[id+1] : normpath(joinpath(cwd, args[id+1]))
            _managed_gtdgl(d) && (rundir = d)
        end
        et, pc = _ps(pid)
        last, js, n_exp, caso, conv = "—", String[], 0, 0, ""
        outs = try [readlink("$proc/fd/1")] catch; sort(filter(f -> startswith(basename(f), "stdout") && endswith(f, ".txt"), readdir(rundir; join=true))) end
        # only regular files: reading a terminal or a pipe would wait forever
        filter!(isfile, outs)
        for out in outs
            texto = _leer(out); isempty(texto) && continue
            partes = split(texto, r"^=== TDGL two-band solver.*$"m)
            caso = length(partes) - 1
            actual = partes[end]
            hits = collect(eachmatch(r"\[(J[+-])\] J=([+-][0-9.]+).*?conv=(\S)", actual))
            m = match(r"\[J_list\][^\n]*?(\d+) points", actual)
            if !isempty(hits) || m !== nothing
                js = ["J" * h[2] for h in hits]
                n_exp = m === nothing ? 0 : 2 * parse(Int, m[1])
                isempty(hits) || ((last, conv) = ("J" * hits[end][2], hits[end][3]))
            end
        end
        extra = join(args[i+1:end], " ")
        kx = findfirst(d -> _dentro(rundir, d), EXTRA)
        base = _dentro(rundir, BASE) ? BASE : kx === nothing ? nothing : EXTRA[kx]
        sitio = base === nothing ? replace(rundir, homedir() => "~"; count=1) :
                relpath(rundir, base == BASE ? BASE : dirname(base))
        tag = sitio * (isempty(extra) ? "" : " [$extra]")
        push!(filas, Dict{String,Any}("tag" => tag * (caso > 1 ? " · case $caso" : ""), "on" => true,
            "etime" => et, "pcpu" => pc, "last" => last, "age_min" => nothing, "dir" => rundir,
            "status" => "running (script)", "pid" => pid, "n_j" => length(js), "js" => js,
            "job" => Dict{String,Any}("n_expected" => n_exp), "hist" => isempty(conv) ? Dict{String,String}[] : [Dict("conv" => conv)],
            "stdout" => isempty(outs) ? "" : outs[1], "frozen" => !_managed_gtdgl(rundir), "mtime" => time()))
    end
    filas
end

# --- quick results: the verdict rule of the papers, read from j_history.csv --------------------
"""Physical time of one cycle (dt*lMax): run_info.txt next to the history, else the run summary,
else the dt printed in a stdout of the folder or its parent."""
function _tciclo(d)
    for ri in (joinpath(d, "run_info.txt"), joinpath(d, "output", "run_info.txt"))
        m = match(r"t_cycle=([0-9.eE+-]+)", _leer(ri)); m === nothing || return parse(Float64, m[1])
    end
    v = _tciclo_resumen(d); v === nothing || return v
    for s in vcat(_lista(d, r"^stdout.*\.txt$"), _lista(dirname(d), Regex("^stdout.*" * basename(d) * ".*\\.txt\$")),
                  _lista(dirname(d), r"^stdout\.txt$"))
        dts = collect(eachmatch(r"CFL: dt=([0-9.eE+-]+)", _leer(s)))
        isempty(dts) || return parse(Float64, dts[end][1]) * 40
    end
    nothing
end
_lista(d, re) = isdir(d) ? sort([joinpath(d, f) for f in readdir(d) if occursin(re, f)]) : String[]

function _tciclo_resumen(d)
    for s in reverse(sort(vcat(_lista(d, r"^RUN_SUMMARY_.*\.txt$"), _lista(joinpath(d, "output"), r"^RUN_SUMMARY_.*\.txt$"),
                               _lista(dirname(d), r"^RUN_SUMMARY_.*\.txt$"))))
        t = _leer(s); a = match(r"dt=([0-9.eE+-]+) t_GL", t); b = match(r"lMax=(\d+)", t)
        (a === nothing || b === nothing) || return parse(Float64, a[1]) * parse(Int, b[1])
    end
    nothing
end

"""Rows are (|J|, V, cycles, optional verdict) of one polarity, ascending."""
function _bracket(rows, tc)
    cls = Tuple{Float64,String,Float64,Float64}[]
    for row in rows
        j, v, it = row
        c = abs(v) * it * tc / 2π
        verdict = length(row) == 4 ? row[4] : ""
        push!(cls, (j, isempty(verdict) ? (c >= 10 ? "D" : c < 1 ? "S" : "U") : verdict, c, v))
    end
    d = findfirst(x -> x[2] == "D", cls)
    hi = d === nothing ? Inf : cls[d][1]
    below = d === nothing ? cls : cls[1:d-1]
    s = [x[1] for x in below if x[2] == "S"]
    lo = isempty(s) ? NaN : s[end]
    und = [x[1] for x in below if x[2] == "U" && (isnan(lo) || x[1] > lo)]
    (lo=lo, hi=hi, und=und, cls=cls)
end

function _csv(p)
    lineas = split(_leer(p), '\n'; keepempty=false)
    isempty(lineas) && return Dict{String,String}[]
    hdr = strip.(split(lineas[1], ','))
    [Dict(string(i <= length(hdr) ? hdr[i] : i) => String(strip(x)) for (i, x) in enumerate(split(l, ',')))
     for l in lineas[2:end] if length(split(l, ',')) >= 5]
end

"""One line per case (j_history.csv) under d: brackets, η with its range, undecided rungs and σ_V
where both polarities dissipate."""
function quick_result(d)
    out = String[]
    for csvp in unique(_hasta2(d, "j_history.csv"))
        basename(dirname(csvp)) == "output" && continue
        cd_ = dirname(csvp)
        tc = something(_tciclo(cd_), _tciclo(joinpath(cd_, "output")), Some(nothing))
        last = Dict{Tuple{String,Float64},Tuple{Float64,Int,String}}()
        for r in _csv(csvp)
            try
                j = abs(parse(Float64, r["J"]))
                j > 1e-12 && (last[(r["pol"], round(j; digits=6))] =
                    (parse(Float64, r["V"]), round(Int, parse(Float64, get(r, "it", "0"))), get(r, "onset_class", "")))
            catch
            end
        end
        caso = cd_ == d ? basename(d) : relpath(cd_, d)
        if tc === nothing || isempty(last)
            push!(out, "$caso: (no summary with dt yet)"); continue
        end
        any_band = any(r -> !isempty(r[3]), values(last))
        B = Dict(pol => _bracket(sort([(j, v, it, verdict) for ((p_, j), (v, it, verdict)) in last if p_ == pol]), tc)
                 for pol in ("J+", "J-"))
        f(x) = isnan(x) ? "?" : isinf(x) ? "∞" : _g4(x)
        bp, bn = B["J+"], B["J-"]
        br(b) = isempty(b.cls) ? "— (not started)" : "($(f(b.lo)), $(f(b.hi)))"
        line = "$caso: Ic+ ∈ $(br(bp))  |Ic−| ∈ $(br(bn))"
        any_band && (line *= "  (any band)")
        if all(isfinite, (bp.lo, bp.hi, bn.lo, bn.hi))
            e(a, b) = 100 * (a - b) / (a + b)
            line *= @sprintf("  η = %+.1f %% [%+.1f, %+.1f]", e((bp.lo + bp.hi) / 2, (bn.lo + bn.hi) / 2), e(bp.lo, bn.hi), e(bp.hi, bn.lo))
        end
        und = vcat(["+" * f(x) for x in bp.und], ["−" * f(x) for x in bn.und])
        isempty(und) || (line *= "  undecided: " * join(und, " "))
        dp = Dict(x[1] => x[4] for x in bp.cls if x[2] == "D"); dn = Dict(x[1] => x[4] for x in bn.cls if x[2] == "D")
        com = sort(collect(intersect(keys(dp), keys(dn))))
        if !any_band && !isempty(com)
            j = com[1]; a, b = abs(dp[j]), abs(dn[j])
            line *= @sprintf("  σ_V@%s = %+.1f %%", f(j), 100 * (a - b) / (a + b))
        end
        push!(out, line)
    end
    out
end
_g4(x) = (s = @sprintf("%.4g", x); occursin('e', s) ? s : s)

"""Breaks a result line before 'undecided', 'σ_V' or 'η =' when it does not fit."""
function _envolver(lineas, ancho)
    out = String[]
    for ln in lineas
        if _vis(ln) <= ancho
            push!(out, ln)
        else
            partes = split(ln, r"  (?=undecided:|σ_V@|η =)")
            push!(out, partes[1]); append!(out, ["      " * x for x in partes[2:end]])
        end
    end
    out
end

_notificar(t, c) = Sys.which("notify-send") === nothing ||
    run(pipeline(`notify-send -a TDGL $t $c`; stdout=devnull, stderr=devnull); wait=false)

const TERMINADAS = String[]

"""Background watcher: when a live run disappears, notify with its result."""
function _vigia(intervalo=30.0)
    vivos = Dict{String,Tuple{String,String}}()
    while true
        try
            ahora = Dict(r["pid"] => (r["tag"], r["dir"]) for r in collect_runs() if r["on"] && !isempty(r["pid"]))
            for (pid, (tag, d)) in vivos
                haskey(ahora, pid) && continue
                res = quick_result(d)
                push!(TERMINADAS, Dates.format(now(), "HH:MM") * " $tag: " * (isempty(res) ? "finished" : res[end]))
                _notificar("TDGL: finished $tag", isempty(res) ? d : join(res[max(1, end - 2):end], "\n"))
            end
            vivos = ahora
        catch
        end
        sleep(intervalo)
    end
end

function _resultados(rows)
    println()
    lin, vistos = String[], Set{String}()
    for r in rows
        res = [x for x in quick_result(r["dir"]) if !(x in vistos)]
        union!(vistos, res)
        isempty(res) && continue
        push!(lin, _col("1", r["tag"]) * (r["on"] ? "  " * _dim("(live)") : ""))
        append!(lin, ["  " * x for x in res])
    end
    caja("results — verdict rule: crossings per line <1 silent, ≥10 dissipating",
         isempty(lin) ? ["no j_history.csv yet"] : _envolver(lin, _ancho() - 6))
    _volver()
end

_jtag(name) = (m = match(r"(J[+-][0-9.]+)", name); m === nothing ? name : m[1])

function _job_json(rundir)
    p = joinpath(rundir, "job.json")
    isfile(p) || return Dict{String,Any}()
    try
        v = json_parse(read(p, String)); v isa Dict ? v : Dict{String,Any}()
    catch
        Dict{String,Any}()
    end
end

function _j_history(rundir)
    for cand in vcat(joinpath(rundir, "j_history.csv"), _rbuscar(rundir, "j_history.csv"))
        isfile(cand) || continue
        rows = _csv(cand)
        isempty(rows) || return rows
    end
    Dict{String,String}[]
end

function _j_points(rundir, hist)
    if !isempty(hist)
        tags = String[]
        for rec in hist
            t = try @sprintf("J%+.3f", parse(Float64, rec["J"])) catch; get(rec, "pol", "") * get(rec, "J", "") end
            t in tags || push!(tags, t)
        end
        return tags
    end
    pts = Tuple{Float64,String}[]; vistos = Set{String}()
    for (raiz, _, files) in walkdir(rundir; onerror=_ -> nothing), f in files
        endswith(f, "psi_s.pgm") || continue
        p = joinpath(raiz, f); rel = splitpath(relpath(p, rundir))
        tag = strip((length(rel) > 1 ? rel[1] : "") * " " * _jtag(f))
        tag in vistos && continue
        push!(vistos, tag); push!(pts, (_mtime(p), tag))
    end
    [t for (_, t) in sort(pts)]
end

function _log_js(rundir)
    out = String[]
    for cand in (joinpath(rundir, "log.txt"), joinpath(rundir, "stdout.txt"))
        for line in split(_leer(cand), '\n')
            occursin(r"J=[+-]", line) && occursin("V=", line) || continue
            (occursin("it=0", line) && occursin("conv= ", line)) && continue
            push!(out, strip(line))
        end
    end
    unique(out)
end

function collect_runs(roots=ROOTS; include_external=true)
    ahora = time(); rows = Dict{String,Any}[]; vistos = Set{String}()
    for root in roots
        isdir(root) || continue
        for status in _rbuscar(root, "STATUS.txt")
            rundir = dirname(status)
            physical = realpath(rundir)
            (basename(rundir) in ("output", "restart", "figures", "snapshots") || physical in vistos) && continue
            push!(vistos, physical)
            lineas = split(strip(_leer(status)), '\n')
            st = isempty(lineas) ? "" : String(lineas[end])
            pidf = joinpath(rundir, "julia.pid")
            pid = isfile(pidf) ? strip(_leer(pidf)) : ""
            on = _alive(pid, st)
            et, pc = on ? _ps(pid) : ("—", "—")
            last, age_min = "—", nothing
            pgms = String[]
            for (raiz, _, files) in walkdir(rundir; onerror=_ -> nothing), f in files
                endswith(f, "psi_s.pgm") && push!(pgms, joinpath(raiz, f))
            end
            if !isempty(pgms)
                p = pgms[argmax(_mtime.(pgms))]
                last = _jtag(basename(p)); age_min = floor(Int, (ahora - _mtime(p)) / 60)
            end
            hist = _j_history(rundir)
            if !isempty(hist)
                try last = @sprintf("J%+.3f", parse(Float64, hist[end]["J"])) catch end
            end
            partes = splitpath(relpath(rundir, root))
            tag = join(partes[max(1, end - 1):end], "/")     # the last two folders: the run, not its campaign
            tag == "." && (tag = basename(rundir))
            pts = _j_points(rundir, hist)
            mt = maximum(_mtime.(vcat(status, _hasta2(rundir, "j_history.csv"))))
            push!(rows, Dict{String,Any}("tag" => tag, "on" => on, "etime" => et, "pcpu" => pc, "last" => last,
                "age_min" => age_min, "dir" => rundir, "status" => st, "pid" => pid, "n_j" => length(pts),
                "js" => pts, "job" => _job_json(rundir), "hist" => hist,
                "frozen" => root != ROOTS[1] && !_managed_gtdgl(rundir), "mtime" => mt))
        end
    end
    include_external && append!(rows, _julia_externos(Set{String}(String(r["pid"]) for r in rows if r["on"])))
    sort!(rows; by=r -> (!r["on"], -get(r, "mtime", ahora)))     # live first, then the most recent
    rows
end

"""Run without job.json: 'J=+0.56,+0.64' → (those |J| ∪ {0}) × 2 polarities."""
function _n_exp_from_status(st)
    m = match(r"J=([0-9eE+.,\-]+)", st); m === nothing && return 0
    js = Float64[]
    for p in split(m[1], ','); x = tryparse(Float64, p); x === nothing || push!(js, abs(x)); end
    isempty(js) ? 0 : 2 * length(unique(vcat(0.0, js)))
end

function _pct(row)
    job = row["job"]
    n_exp = try Int(round(Float64(something(get(job, "n_expected", 0), 0)))) catch; 0 end
    n = row["n_j"]
    n_exp <= 0 && occursin("HARD1200", row["tag"]) && (n_exp = 4)
    n_exp <= 0 && occursin(",", row["status"]) && (n_exp = _n_exp_from_status(row["status"]))
    (n_exp <= 0 || n > n_exp) && return n > 0 ? "$n pts" : "—"
    frac = n / n_exp
    (row["on"] && n < n_exp && row["age_min"] !== nothing) && (frac = min(0.99, frac + 0.05))
    @sprintf("%.0f%% %d/%d", 100frac, n, n_exp)
end

# --- drawing ------------------------------------------------------------------------------------
_tty() = stdout isa Base.TTY
_col(code, s) = _tty() ? "\e[$(code)m$(s)\e[0m" : s
_dim(s) = _col("2", s)
const _ANSI = r"\e\[[0-9;]*m"
_vis(s) = length(replace(s, _ANSI => ""))
_ancho() = clamp(_tty() ? displaysize(stdout)[2] : something(tryparse(Int, get(ENV, "COLUMNS", "100")), 100), 76, 130)
_corta(s, n) = _vis(s) <= n ? s : first(replace(s, _ANSI => ""), max(0, n - 1)) * "…"

"""Cut a run name to n characters. For "folder/run" the folder goes first (it is shared by many
runs), down to a few characters; then the run is cut in the middle, since names differ at the end
and often in the middle too (field, sign)."""
function _corta_medio(s, n)
    length(s) <= n && return s
    if occursin('/', s)
        car, run = rsplit(s, '/'; limit=2)
        resto = n - length(run) - 1
        resto >= 4 && return length(car) > resto ? first(car, resto - 1) * "…/" * run : car * "/" * run
        s = first(car, 3) * "…/" * run
        length(s) <= n && return s
    end
    cab = (n - 1) ÷ 2
    first(s, cab) * "…" * last(s, n - 1 - cab)
end

"""A box as wide as the terminal, title on the left."""
function caja(titulo, lineas; derecha="", color="36")
    W = _ancho(); t = " $titulo "; d = isempty(derecha) ? "" : " $derecha "
    println(_dim("┌─") * _col("1;" * color, t) * _dim("─"^max(0, W - 3 - _vis(t) - _vis(d)) * d * "┐"))
    for ln in lineas
        ln = _corta(ln, W - 4)
        println(_dim("│ ") * ln * " "^max(0, W - 4 - _vis(ln)) * _dim(" │"))
    end
    println(_dim("└" * "─"^(W - 2) * "┘"))
end

_K(l) = _col("1;36", "[$l]")
function _input(prompt)
    print(prompt); flush(stdout)
    io = stdin
    eof(io) && throw(EOFError())
    # a letter with an accent erased by Backspace on a terminal without iutf8 leaves half of it behind
    String(strip(filter(isvalid, readline(io))))
end
_volver() = _input("$(_K("Enter")) back ")
_clear() = _tty() && print("\e[H\e[2J")

function _motor(r)
    r["status"] == "running (script)" && return "script"
    r["frozen"] && return "archive"
    t = _term_de_job(r["job"])
    isempty(t) ? "base" : haskey(t, "drag") ? "drag" : haskey(t, "calor") ? "heat" : "Q diff."
end

function _estado(r)
    st = lowercase(r["status"])
    startswith(st, "cuda launch failed") && return _col("31", "× failed")
    r["on"] && return _col("1;32", "● live")
    (occursin("done", st) || occursin("terminad", st)) && return _dim("✓ done")
    occursin("stop", st) && return _col("33", "■ stopped")
    _dim("· idle")
end

function _barra(r)
    pc = _pct(r); m = match(r"(\d+)/(\d+)", pc)
    m === nothing && return _dim(endswith(pc, "pts") ? pc : "—")
    a, b = parse(Int, m[1]), parse(Int, m[2])
    k = b > 0 ? min(8, round(Int, 8a / b)) : 0
    _col("36", "█"^k) * _dim("░"^(8 - k)) * " $a/$b"
end

function _ultimo(r)
    h = r["hist"]; conv = isempty(h) ? "" : get(h[end], "conv", "")
    r["last"] * (isempty(conv) ? "" : " " * _col(get(Dict("V" => "33", "T" => "31", "F" => "2"), conv, "0"), conv))
end

_pad(s, n) = s * " "^max(0, n - _vis(s))

function table(rows; only_on::Bool)
    show = only_on ? filter(r -> r["on"], rows) : rows
    W = _ancho(); wjob = max(18, W - 4 - 62)
    cab = rpad("#", 3) * " " * rpad("run", wjob) * " " * rpad("term", 8) * " " * rpad("state", 9) * " " *
          rpad("progress", 14) * " " * rpad("last J", 13) * " " * lpad("%CPU", 6)
    filas = [_dim("Closing this does not stop Julia."), "", _col("1", cab)]
    isempty(show) && push!(filas, _dim(only_on ? "  (no live runs: [a] shows all)" : "  (empty)"))
    for (i, r) in enumerate(show)
        push!(filas, join([rpad(string(i), 3), _pad(_corta_medio(r["tag"], wjob), wjob), rpad(_motor(r), 8),
                           _pad(_estado(r), 9), _pad(_barra(r), 14), _pad(_ultimo(r), 13), lpad(r["pcpu"], 6)], " "))
    end
    caja("TDGL · runs", filas; derecha=Dates.format(now(), "yyyy-mm-dd HH:MM") * " · " * (only_on ? "live only" : "all"))
end

function _ascii_curve(hist, pol; width=52, height=8)
    pts = Tuple{Float64,Float64}[]
    for rec in hist
        j = tryparse(Float64, get(rec, "J", "")); v = tryparse(Float64, get(rec, "V", ""))
        (j === nothing || v === nothing) && continue
        p = get(rec, "pol", "")
        pol == "+" && (j < -1e-12 || endswith(p, "-")) && continue
        pol == "-" && (j > 1e-12 || endswith(p, "+")) && continue
        push!(pts, (abs(j), v))
    end
    length(pts) < 2 && return
    sort!(pts); ys = last.(pts); lo, hi = extrema(ys); hi - lo < 1e-18 && (hi = lo + 1e-12)
    @printf("  V(J) polarity %s   %.2f → %.2f\n", pol, pts[1][1], pts[end][1])
    grid = fill(' ', height, width)
    for (j, v) in pts
        x = clamp(floor(Int, (j - pts[1][1]) / max(pts[end][1] - pts[1][1], 1e-12) * (width - 1)), 0, width - 1)
        y = clamp(floor(Int, (hi - v) / (hi - lo) * (height - 1)), 0, height - 1)
        grid[y+1, x+1] = '•'
    end
    for k in 1:height; println("  |", String(grid[k, :])); end
    println("  +", "-"^width)
end

_fv(v) = (x = tryparse(Float64, v); x === nothing ? first(v, 12) : @sprintf("%+.4e", x))

function detail(r)
    d = r["dir"]; job = r["job"]
    println()
    res = quick_result(d)
    isempty(res) || caja("result (verdict rule)", _envolver(res, _ancho() - 6); color="32")
    caja(r["tag"], ["folder   $d", "state    $(_estado(r))   $(_dim(r["status"]))",
                    "term     $(_motor(r))   pid $(isempty(r["pid"]) ? "—" : r["pid"])   progress $(_barra(r))",
                    "         $(_term_texto(_term_de_job(job)))"])
    if !_vacio(get(job, "geom", nothing))
        g(k) = string(something(get(job, k, ""), ""))
        bits = ["geom=$(g("geom"))", "κ=$(g("kappa"))", "H=$(g("H"))", "γ12=$(g("gamma12"))"]
        _vacio(get(job, "Nx", nothing)) || push!(bits, "mesh=$(g("Nx"))x$(g("Ny"))x$(g("Nz")) dx=$(g("dx"))")
        _vacio(get(job, "t_min_GL", nothing)) || push!(bits, "t=$(g("t_min_GL"))/$(g("t_min_GL_res"))")
        something(get(job, "T_red", 0), 0) != 0 && push!(bits, "T=$(g("T_red"))")
        println("params ", join(bits, " "))
        jl = get(job, "J_list", nothing)
        (jl === nothing || isempty(jl)) || println("J list $(jl isa AbstractVector ? "[" * join(string.(jl), ", ") * "]" : jl)   expected $(g("n_expected")) closed points (both polarities)")
    end
    csvd = d
    if r["status"] == "running (script)"
        cands = filter(c -> !("output" in splitpath(relpath(c, d))), _rbuscar(d, "j_history.csv"))
        hist = Dict{String,String}[]
        if !isempty(cands)
            so = splitext(basename(get(r, "stdout", "")))[1]
            mio = filter(c -> !isempty(basename(dirname(c))) && occursin(basename(dirname(c)), so), cands)
            pool = isempty(mio) ? cands : mio
            csvd = dirname(pool[argmax(_mtime.(pool))]); hist = _j_history(csvd)
            println("case   $(csvd == d ? basename(d) : relpath(csvd, d))  (the one running now)")
        end
    else
        hist = isempty(r["hist"]) ? _j_history(d) : r["hist"]
    end
    if !isempty(hist)
        println("--- history (one line per closed current point; j_history.csv) ---")
        println("  ", rpad("time", 20), " ", rpad("pol", 4), " ", lpad("J", 8), " ", lpad("V", 12), " ", rpad("class", 5), " Nv  |Ψπ|²")
        for rec in hist
            println("  ", rpad(get(rec, "time", ""), 20), " ", rpad(get(rec, "pol", ""), 4), " ",
                    lpad(first(get(rec, "J", ""), 8), 8), " ", lpad(_fv(get(rec, "V", "")), 12), " ",
                    rpad(get(rec, "conv", ""), 5), " ", get(rec, "Nv_s", ""), "/", get(rec, "Nv_p", ""), "  ", get(rec, "psi_p2", ""))
        end
        c = joinpath(csvd, "j_history.csv")
        println("  csv  ", isfile(c) ? c : joinpath(d, "**", "j_history.csv"))
        _ascii_curve(hist, "+"); _ascii_curve(hist, "-")
    else
        js = r["js"]
        println("closed points ($(length(js))): ", isempty(js) ? "(none yet)" : join(js, " → "))
        logs = _log_js(d)
        if isempty(logs)
            println("(no V yet: results are written when each current point CLOSES)")
        else
            println("--- V in log.txt ---"); foreach(l -> println("  ", l), logs[max(1, end - 19):end])
        end
    end
    println("Checkpoint = last closed point. Stopping in the middle of a point loses that point.")
    println("Classes: F fixed point (no flow), V limit cycle (flux flow), T heat cap reached, * cycle ceiling.")
    if r["status"] == "running (script)" || r["frozen"]
        println(r["frozen"] && r["status"] != "running (script)" ? "Article run (archive): read only." :
                "Launched by a script, outside the menu: read only here.")
        println(); println("$(_K("Enter")) or $(_K("b")) back   $(_K("o")) folder   $(_K("e")) csv   $(_K("f")) figures" * _film_key(r))
    else
        println(); println("$(_K("Enter")) or $(_K("b")) back   $(_K("s")) stop   $(_K("u")) resume   $(_K("o")) folder   " *
                           "$(_K("d")) to trash_   $(_K("e")) csv   $(_K("f")) figures" * _film_key(r) * _loop_keys(r))
    end
    k = lowercase(_input("> "))
    if k == "o"; _open_dir(d)
    elseif k == "s" && !r["frozen"]; _stop_job(r)
    elseif k == "u" && !r["frozen"]; _resume_job(r)
    elseif k == "d"; _delete_job(r)
    elseif k == "e"
        c = joinpath(csvd, "j_history.csv"); println(isfile(c) ? c : "(no j_history.csv yet)"); _volver()
    elseif k == "f"; _figuras(r)
    elseif k == "m" && occursin("3D film", _film_key(r)); _pelicula(r)
    elseif k == "h" && !r["frozen"] && occursin("down branch", _loop_keys(r)); _bajada(r)
    elseif k == "l" && !r["frozen"] && occursin("M(H)", _loop_keys(r)); _lazo_mh(r)
    elseif k == "c" && occursin("Colab", _loop_keys(r)); _colab_gpu(r)
    elseif k == "w" && _film_html(r) !== nothing; f = _film_html(r); println(f); _abrir(f)
    end
end

# the 3D film of a release-2 run (scripts/film.jl): only when the run kept its rung states
_film_key(r) = (isfile(joinpath(r["dir"], "run.toml")) && isdir(joinpath(r["dir"], "restart", "rungs")) &&
                isfile(joinpath(GTDGL, "scripts", "film.jl")) ? "   $(_K("m")) 3D film" : "") *
               (_film_html(r) === nothing ? "" : "   $(_K("w")) open the film in the browser")
"""The newest film.html of a run (figures/film_*/), or nothing."""
function _film_html(r)
    d = joinpath(r["dir"], "figures"); isdir(d) || return nothing
    fs = [joinpath(d, f, "film.html") for f in readdir(d) if startswith(f, "film_") && isfile(joinpath(d, f, "film.html"))]
    isempty(fs) ? nothing : fs[argmax(mtime.(fs))]
end

"""The 3D film of a release-2 run, in the background: the vortex events only, as a page to turn in the browser (film.html), a GIF
and the data as VTK files (film.pvd)."""
function _pelicula(r)
    println("3D film (scripts/film.jl): from the kept state of the first flowing rung, at its J, the frames around each vortex")
    println("event only: film.html (3D, turn it with the mouse), film.gif and the data (film.pvd), in figures/film_<polarity>_J<J>/.")
    pol = strip(_input("polarity [+ / -, Enter +] > ")); pol = pol == "-" ? "-" : "+"
    Js = strip(_input("J [Enter: the first flowing rung; a higher J gives the events sooner] > "))
    ev = strip(_input("events [Enter 2] > "))
    args = String[r["dir"], pol]
    isempty(Js) || push!(args, "--J", Js)
    isempty(ev) || push!(args, "--events", ev)
    log = joinpath(r["dir"], "figures", "film_log.txt"); mkpath(dirname(log))
    cmd = addenv(`$(Base.julia_cmd().exec[1]) --startup-file=no --project=$GTDGL $(joinpath(GTDGL, "scripts", "film.jl")) $args`,
                 "OPENBLAS_NUM_THREADS" => "1")
    try
        run(pipeline(cmd; stdout=log, stderr=log); wait=false)
        println("running in the background; it writes $log (minutes for a small box, more near the onset)")
    catch e; println(sprint(showerror, e)) end
    _volver()
end

# the down branch (scripts/hysteresis.jl) and the magnetisation loop (scripts/mh.jl) of a release-2 run
_gtdglscript(n) = joinpath(GTDGL, "scripts", n)

"""Launch a secondary gtdgl script (hysteresis.jl / mh.jl) using the run's backend (CPU or CUDA via with_gpu.jl)."""
function _aux_script_cmd(r, script_name::String, script_args::Vector{String})
    julia = Base.julia_cmd().exec[1]
    script = _gtdglscript(script_name)
    settings = _launch_settings(r["dir"])
    with_gpu = joinpath(GPU_PROJECT, "scripts", "with_gpu.jl")
    hardware = settings.hardware
    if hardware == "auto"
        raw = TOML.parsefile(joinpath(r["dir"],"run.toml"))
        hardware = LaunchBackend.resolve(hardware,raw["mesh"])
    end
    if hardware in ("cuda","ka-cpu")
        project = LaunchBackend.project()
        isfile(joinpath(project,"Project.toml")) || error("missing accelerator project: $project")
        flag = hardware == "cuda" ? "--require-gpu" : "--cpu-backend"
        return addenv(`$julia --startup-file=no --project=$project $with_gpu $flag --strict-backend $script $script_args`,
                      "OPENBLAS_NUM_THREADS" => "1")
    end
    addenv(`$julia --startup-file=no --project=$GTDGL $script $script_args`, "OPENBLAS_NUM_THREADS" => "1")
end

"""The down branch of a release-2 run (scripts/hysteresis.jl), in the background."""
function _bajada(r)
    println("Down branch (scripts/hysteresis.jl): walks J back down from the last flowing checkpoint to measure Ir and Ic − Ir.")
    pol = strip(_input("polarity [+ / -, Enter +] > ")); pol = pol == "-" ? "-" : "+"
    step_s = strip(_input("step --step [Enter: walk up-branch rungs] > "))
    jmin = strip(_input("minimum |J| --to [Enter 0] > "))
    res = lowercase(strip(_input("resume existing down branch? y/N [Enter N] > ")))
    args = String[r["dir"], pol]
    isempty(step_s) || append!(args, ["--step", step_s])
    isempty(jmin) || append!(args, ["--to", jmin])
    res in ("y", "s", "si", "yes") && push!(args, "--resume")
    log = joinpath(r["dir"], "down_$(pol == "-" ? "J-" : "J+")_log.txt")
    cmd = _aux_script_cmd(r, "hysteresis.jl", args)
    try
        run(pipeline(cmd; stdout=log, stderr=log, append=true); wait=false)
        println("down branch running in the background; log: $log")
    catch e; println(sprint(showerror, e)) end
    _volver()
end

"""The M(H) magnetisation loop of a release-2 run file (scripts/mh.jl), in the background."""
function _lazo_mh(r)
    println("M(H) loop (scripts/mh.jl): walks H from 0 → Hmax → 0 at fixed current J into <run>_MH_H<Hmax>_d<dH>/.")
    hmax = _ask("Hmax [Hc2]", "0.15"); hmax === nothing && return
    dh = _ask("step dH", "0.01"); dh === nothing && return
    jval = _ask("fixed current J", "0"); jval === nothing && return
    nodown = lowercase(strip(_input("up branch only (--no-down)? y/N [Enter N] > ")))
    res = lowercase(strip(_input("resume existing M(H) folder? y/N [Enter N] > ")))
    args = String[joinpath(r["dir"], "run.toml"), "--Hmax", hmax, "--dH", dh, "--J", jval]
    nodown in ("y", "s", "si", "yes") && push!(args, "--no-down")
    res in ("y", "s", "si", "yes") && push!(args, "--resume")
    log = joinpath(r["dir"], "mh_log.txt")
    cmd = _aux_script_cmd(r, "mh.jl", args)
    try
        run(pipeline(cmd; stdout=log, stderr=log, append=true); wait=false)
        println("M(H) loop running in the background; log: $log")
    catch e; println(sprint(showerror, e)) end
    _volver()
end
_loop_keys(r) = !isfile(joinpath(r["dir"], "run.toml")) ? "" :
    (isfile(_gtdglscript("hysteresis.jl")) && any(l -> isfile(joinpath(r["dir"], "restart", "state_$l.jld2")), ("J+", "J-")) ?
     "   $(_K("h")) down branch" : "") * (isfile(_gtdglscript("mh.jl")) ? "   $(_K("l")) M(H) loop" : "") *
    (_colab_ok(r) ? "   $(_K("c")) again on a Colab GPU" : "")
# the Colab GPU key (colab.jl, a file of the private project only; without it the menu has no such key)
if isfile(joinpath(@__DIR__, "colab.jl"))
    include("colab.jl")
else
    _colab_ok(r) = false
    _colab_gpu(r) = nothing
end

_open_dir(d) = (println(d); _abrir(d))
"""xdg-open without waiting: the viewer does not freeze the menu."""
_abrir(cosa) = Sys.which("xdg-open") === nothing ? println("(no xdg-open: open $cosa by hand)") :
    run(pipeline(_suelto(["xdg-open", cosa]); stdout=devnull, stderr=devnull); wait=false)
"""A command in its own session (setsid), so closing the menu or its terminal does not stop it."""
_suelto(v; dir=BASE) = Cmd(Cmd(Sys.which("setsid") === nothing ? v : vcat("setsid", v)); dir=dir)

function _puerto_vivo(p)
    try
        close(connect(ip"127.0.0.1", p)); true
    catch
        false
    end
end

"""Starts the editor server if it is not running and opens the browser."""
function _editor_url(cargar="")
    if !_puerto_vivo(8765)
        run(pipeline(_suelto([Base.julia_cmd().exec[1], "--startup-file=no", EDITOR, "--no-browser"]); stdout=devnull, stderr=devnull); wait=false)
        # up to 60 s: on a loaded machine (or after a recompile) the server takes longer than the 8 s waited before,
        # and the browser then showed a refused connection
        for _ in 1:300; _puerto_vivo(8765) && break; sleep(0.2); end
    end
    url = "http://127.0.0.1:8765/" * (isempty(cargar) ? "" : "?load=$cargar")
    _abrir(url); url
end

"""Moves utilidades/runs/<run> to trash_/tui_jobs/. Never article runs, never a delete."""
function _delete_job(r)
    d = abspath(r["dir"]); root = abspath(RUNS); trash = joinpath(BASE, "trash_", "tui_jobs")
    println()
    r["on"] && (println("it is running. Stop it first (s)."); return _volver())
    r["frozen"] && (println("article run: not touched from here."); return _volver())
    _dentro(d, root) || (println("outside utilidades/runs/, not touched: $d"); return _volver())
    dest = joinpath(trash, r["tag"])
    ispath(dest) && (dest = joinpath(trash, r["tag"] * "_" * Dates.format(now(), "yyyymmdd_HHMMSS")))
    println("move  $d\n  →   $dest\nnothing is deleted; trash_ is emptied by hand.")
    conf = _input("type exactly:  TRASH $(r["tag"])\n> ")
    conf == "TRASH $(r["tag"])" || (println("cancelled"); return _volver())
    mkpath(dirname(dest)); mv(d, dest)
    println("moved to $dest"); _volver()
end

"""Shape editor in the browser (local server on 127.0.0.1:8765)."""
function _abrir_editor(cargar="")
    isfile(EDITOR) || (println("editor not found: $EDITOR"); return _volver())
    println("editor: $(_editor_url(cargar))   (saves to utilidades/shapes/)")
    println(_dim("a small local Julia server; it stops by itself 30 min after the editor tab is closed"))
    _volver()
end

function _geom_menu()
    lin = [_dim("The sample is the box; a geometry is where the condensation strength f is reduced."),
           _dim("J runs along x and H along z, so vortices move along y: a diode needs a shape that"),
           _dim("is not symmetric under the mirror in y."), "", _col("1", "most used")]
    for (i, (n, nota)) in enumerate(CATALOG_VISIBLE); push!(lin, "  $(_K(string(i))) $(rpad(n, 10)) $(_dim(nota))"); end
    append!(lin, ["", "$(_K("e")) shape editor (draw, rotate, cut planes, voxels)",
                  "$(_K("p")) templates: the other $(length(CATALOG_OTRAS)) catalogue shapes",
                  _dim("number = open that shape in the editor  ·  Enter or b = back")])
    caja("geometries", lin)
    k = lowercase(_input("geom> "))
    if k == "e"; _abrir_editor()
    elseif k == "p"
        l2 = ["  $(_K(string(i))) $(rpad(n, 10)) $(_dim(nota))" for (i, (n, nota)) in enumerate(CATALOG_OTRAS)]
        push!(l2, _dim("number = open in the editor  ·  Enter or b = back")); caja("templates", l2)
        n = tryparse(Int, _input("template> "))
        (n !== nothing && 1 <= n <= length(CATALOG_OTRAS)) && _abrir_editor("cat_" * CATALOG_OTRAS[n][1])
    else
        n = tryparse(Int, k)
        (n !== nothing && 1 <= n <= length(CATALOG_VISIBLE)) && _abrir_editor("cat_" * CATALOG_VISIBLE[n][1])
    end
end

"""Input with a default; returns nothing when the user types b (back)."""
function _ask(prompt, default; back=true)
    s = _input("$prompt [$default]$(back ? "  b=back" : "")> ")
    back && lowercase(s) in ("b", "-", "q") && return nothing
    isempty(s) ? default : s
end

function _term_texto(t)
    isempty(t) && return "none (two-band TDGL only)"
    haskey(t, "drag") && return "drag ν=$(get(t, "nu", "0.05"))"
    haskey(t, "calor") && return "heat γ=$(t["calor"])" * (get(t, "joule", "0") == "1" ? " + Joule" : "") * ", margin $(get(t, "margen", "0"))"
    haskey(t, "qss") && return "diffused residual (Φ on, λ_TF=2, τ_Q=1, D_Q=0.25)"
    "?"
end

_vacio(x) = x === nothing || x === false || x == "" || x == "null" || x == 0
_nulo(x) = x === nothing || x == "" || x == "null"
"""The optional term a run used, read from its job.json (run_preset names or Config names)."""
function _term_de_job(job)
    (!_vacio(get(job, "drag", nothing)) || !_vacio(get(job, "use_drag", nothing))) &&
        return Dict("drag" => "1", "nu" => string(get(job, "nu_drag", 0.05)))
    calor = get(job, "calor", nothing)
    (_nulo(calor) && !_vacio(get(job, "use_heat", nothing))) && (calor = get(job, "gamma_bath", 0.2))
    if !_nulo(calor)
        return Dict("calor" => string(calor),
                    "joule" => (!_vacio(get(job, "joule", nothing)) || !_vacio(get(job, "use_joule", nothing))) ? "1" : "0",
                    "margen" => string(get(job, "margen", get(job, "heat_margin", get(job, "calor_margen", 0)))))
    end
    (!_vacio(get(job, "qss", nothing)) || !_vacio(get(job, "use_Qss", nothing))) && return Dict("qss" => "1")
    Dict{String,String}()
end

"""A run of the N-band package (release 2) from a TOML file: one of its examples/ or any path. It writes into
utilidades/runs/<package folder>_<name>_<time>/ (or the folder given), where this menu lists it with its points."""
function _launch_gtdgl()
    isfile(GTDGL_RUN) || (println("gtdgl launcher missing: $GTDGL_RUN"); return _volver())
    exdir = joinpath(GTDGL, "examples")
    ej = isdir(exdir) ? sort([joinpath(exdir, f) for f in readdir(exdir) if endswith(f, ".toml")]) : String[]
    lin = [string(_K(string(i)), " ", basename(f), "  ", _dim(_primera_linea(f))) for (i, f) in enumerate(ej)]
    caja("Launch gtdgl from a TOML file", vcat(lin, ["", _dim("a number, or the path of a run file (TOML); b = back")]); color="36")
    s = _input("run file > ")
    lowercase(s) in ("", "b", "q") && return
    n = tryparse(Int, s)
    file = n !== nothing && 1 <= n <= length(ej) ? ej[n] : abspath(expanduser(s))
    isfile(file) || (println("not a file: $file"); return _volver())
    nombre = replace(splitext(basename(file))[1], r"[^A-Za-z0-9_.-]" => "_")
    rundir = _ask("run folder", joinpath(RUNS, basename(GTDGL) * "_" * nombre * "_" * Dates.format(now(), "yyyymmdd_HHMMSS")))
    rundir === nothing && return
    hardware = _ask("execution backend (cpu, cuda [strict NVIDIA], ka-cpu, auto)", LaunchBackend.requested(TOML.parsefile(file),rundir))
    hardware === nothing && return
    hardware = lowercase(hardware)
    hardware in LaunchBackend.choices || return (println("Choose auto, cpu, cuda, or ka-cpu."); _volver())
    prompt = hardware != "cpu" ? "host CPU set for one launcher process" : "CPUs (two IDs run opposite polarities in parallel)"
    cpus = _ask(prompt, _first_cpu())
    cpus === nothing && return
    mkpath(rundir)
    _gtdgl_spawn(rundir, file, cpus; hardware)
    println("launch requested ($hardware). Check TUI_launch.log for startup, errors and backend statistics.")
    _volver()
end

# Use an allowed host CPU even when a container or job scheduler excludes CPU 0.
function _first_cpu()
    m = match(r"(?m)^Cpus_allowed_list:\s*(\d+)", _leer("/proc/self/status"))
    m === nothing ? "0" : String(m[1])
end

function _launch_settings(dir)
    settings = Dict(split(line, '=';limit=2) for line in split(_leer(joinpath(dir,"launch.txt")), '\n') if occursin('=',line))
    config = joinpath(dir,"run.toml")
    raw = isfile(config) ? TOML.parsefile(config) : Dict()
    hardware = LaunchBackend.requested(raw,dir,get(settings,"backend",nothing))
    (;cpus=get(settings,"cpus",_first_cpu()), hardware)
end

function _launch_commands(rundir, file, cpus, hardware, resume)
    hardware in LaunchBackend.choices || throw(ArgumentError("unknown execution backend: $hardware"))
    cs = strip.(split(cpus, ','))
    all(c -> occursin(r"^\d+(?:-\d+)?$",c),cs) || throw(ArgumentError("invalid CPU affinity: $cpus"))
    flags = resume ? ["--resume"] : String[]
    common = ["--dir", abspath(rundir), flags...]
    julia = Base.julia_cmd().exec[1]
    if hardware == "cuda"
        project = get(ENV,"TDGL_CUDA_PROJECT",GPU_PROJECT)
        isfile(joinpath(project,"Project.toml")) || throw(ArgumentError("missing CUDA environment project: $project"))
    end
    if hardware != "cpu"
        return [[LANZAR,join(cs,','),julia,"--project=$GTDGL",GTDGL_RUN,abspath(file),"--backend",hardware,common...]]
    end
    length(cs) <= 2 || throw(ArgumentError("use one CPU set, or two for split polarities"))
    return [[LANZAR,c,julia,"--project=$GTDGL",GTDGL_RUN,abspath(file),"--backend","cpu",common...,
             (length(cs)==2 ? ["--polarity", ("+","-")[i]] : String[])...] for (i,c) in enumerate(cs)]
end

function _gtdgl_spawn(rundir, file, cpus; resume=false, hardware=resume ? _launch_settings(rundir).hardware : "cpu")
    existing = any(isfile(joinpath(rundir,f)) for f in ("STATUS.txt","job.json","j_history.csv")) ||
               isdir(joinpath(rundir,"restart")) ||
               any(isfile(joinpath(rundir,"output","rungs_$l.csv")) for l in ("J+","J-"))
    !resume && existing && throw(ArgumentError("$rundir already contains a run; resume it or choose a new folder"))
    resume && !_managed_gtdgl(rundir) && !_dentro(rundir,RUNS) &&
        throw(ArgumentError("$rundir is an archive, not a run managed by this menu"))
    commands = _launch_commands(rundir,file,cpus,hardware,resume)
    write(joinpath(rundir, ".tdgl-tui-run"), "release 2 run launched by the terminal menu\n")
    _dentro(rundir, RUNS) || _cambiar_carpeta(abspath(rundir), false)
    write(joinpath(rundir, "launch.txt"), "cpus=$cpus\nbackend=$hardware\n")
    log = joinpath(rundir, "TUI_launch.log")
    open(io -> println(io,"[$(now())] launch requested: $hardware, affinity $cpus, resume=$resume"),log,"a")
    for cmd in commands
        if hardware != "cpu"
            # The detached launch outlives the menu. Capture its exit even if CUDA fails to load
            # before the solver has written a status. All user paths are shell arguments.
            watcher = raw"""
                status=$1
                shift
                "$@"
                rc=$?
                if [ "$rc" -ne 0 ]; then
                    printf 'CUDA launch failed (exit %s); see TUI_launch.log\n' "$rc" > "$status"
                fi
                exit "$rc"
                """
            cmd = vcat(["sh", "-c", watcher, "cuda-launch", joinpath(rundir, "STATUS.txt")], cmd)
        end
        run(pipeline(_suelto(cmd); stdout=log, stderr=log, append=true); wait=false)
    end
end
_es_gtdgl(dir) = isfile(joinpath(dir, "run.toml")) && (isdir(joinpath(dir, "restart")) || _managed_gtdgl(dir)) && !isfile(joinpath(dir, "job.json"))
_primera_linea(f) = (l = filter(x -> startswith(x, "#"), readlines(f)); isempty(l) ? "" : _corta(lstrip(l[1], ['#', ' ']), 70))

"""Numbered list in a box; Enter or b goes back without choosing."""
function _pick(rows, prompt)
    titulo = let t = strip(split(prompt, '#')[1]); isempty(t) ? "choose" : t end
    isempty(rows) && (caja(titulo, [_dim("no runs for this")]; color="33"); _volver(); return nothing)
    lin = ["$(_K(string(i))) $(r["tag"])   $(_estado(r))   $(_ultimo(r))" for (i, r) in enumerate(rows)]
    push!(lin, _dim("number = choose  ·  Enter or b = back")); caja(titulo, lin; color="33")
    n = tryparse(Int, _input("$titulo # > "))
    (n === nothing || !(1 <= n <= length(rows))) ? nothing : rows[n]
end

function _stop_job(r)
    d = r["dir"]
    println("\nStop a run. Checkpoint = last CLOSED point.")
    println("  1  clean (STOP.txt): finishes the current point, saves and exits  ← preferred")
    println("  2  immediate (SIGTERM): loses the current point")
    println("  N  cancel")
    r["frozen"] && println("  Article run: only option 2 applies, and it should not be needed.")
    k = lowercase(_input("stop> "))
    if k == "1"
        r["frozen"] && (println("STOP.txt is not written into an article run."); return _volver())
        write(joinpath(d, "STOP.txt"), "stop requested by tdgl_tui\n")
        println("STOP.txt written in $d\nwhen the point closes, STATUS shows the last point and [u] resumes.")
    elseif k == "2"
        if !r["on"] || !all(isdigit, r["pid"])
            println("no live pid")
        else
            x = _ask("SIGTERM to pid $(r["pid"])? y/N", "N")
            (x !== nothing && lowercase(x) in ("y", "s", "si", "yes")) && (run(`kill -TERM $(r["pid"])`); println("SIGTERM sent"))
        end
    end
    _volver()
end

function _resume_job(r)
    if _es_gtdgl(r["dir"]) && !r["frozen"]
        r["on"] && (println("still running; not relaunching on top of it."); return _volver())
        isfile(joinpath(r["dir"], "STOP.txt")) && println(_dim("  STOP.txt is still there: it goes to trash_/tui_jobs/ before resuming"))
        settings = _launch_settings(r["dir"])
        println("resume the release 2 run $(r["tag"]) from its checkpoints (each polarity from its last closed point)")
        println("Execution backend: ",settings.hardware)
        cpus = _ask("host CPU affinity", settings.cpus)
        cpus === nothing && return
        _launch_commands(r["dir"],joinpath(r["dir"],"run.toml"),cpus,settings.hardware,true)
        k = _ask("resume? y/N", "N")
        (k === nothing || !(lowercase(k) in ("y", "s", "si", "yes"))) && return
        sp = joinpath(r["dir"], "STOP.txt")
        if isfile(sp)
            t = joinpath(BASE, "trash_", "tui_jobs"); mkpath(t)
            mv(sp, joinpath(t, "STOP_" * basename(r["dir"]) * "_" * Dates.format(now(), "yyyymmdd_HHMMSS") * ".txt"))
        end
        _gtdgl_spawn(r["dir"], joinpath(r["dir"], "run.toml"), cpus; resume=true)
        println("resumed. log: $(joinpath(r["dir"], "TUI_launch.log"))")
        return _volver()
    end
    println("Open historical runs with their original release.")
    _volver()
end

function _help()
    caja("help", [
        "$(_K("l")) launch a gtdgl run from its TOML file",
        "$(_K("s")) stop a live run: STOP.txt (closes the current point) or SIGTERM (loses it)",
        "$(_K("u")) resume from the last closed point (checkpoint); release 2 runs too, each polarity from its own",
        "$(_K("d")) move a finished run to trash_/tui_jobs/ (nothing is deleted)",
        "$(_K("a")) live only / all      $(_K("r")) refresh      $(_K("o")) open folder",
        "$(_K("f")) figures in RUN/figures/ (matplotlib). Release 2: the ladder sheet, |Ψ|² of each band on three cuts with the vortices,\n  the band shares along x (README.txt says which is which). Release 1.2: V(J), |Ψ|² maps",
        "$(_K("m")) in the details of a release-2 run that kept its rung states: the 3D film of its vortex events (scripts/film.jl)",
        "$(_K("w")) in the details of a run with a film: open its film.html (3D, turned with the mouse) in the browser",
        "$(_K("h")) in the details of a release-2 run: its down branch (scripts/hysteresis.jl), the retrapping current and Ic − Ir",
        "$(_K("l")) in the details of a release-2 run: the M(H) loop of its run file (scripts/mh.jl), into <run>_MH_H<Hmax>_d<dH>/",
        (isfile(joinpath(@__DIR__, "colab.jl")) ? "$(_K("c")) in the details of a release-2 run: the same run file on a Colab GPU, back as <run>_gpu/\n" : "") *
        "$(_K("g")) geometries: catalogue and shape editor in the browser",
        "$(_K("v")) results: Ic brackets with the verdict rule (crossings per line <1 silent, ≥10",
        "  dissipating), η with its range, undecided rungs, σ_V where both polarities flow",
        _dim("While this menu is open a desktop notification is sent when a run finishes;"),
        _dim("without the menu: julia utilidades/scripts/tdgl_tui.jl --watch   (or --results)"),
        "$(_dim("number")) details of a run: current history, V(J) and actions", "",
        _dim("In every menu: Enter = default value, b = previous step, Ctrl+C = back to this list.")]; color="33")
    _volver()
end

"""Ctrl+C inside a menu returns to the list; an error is shown and the menu stays up."""
function _seguro(f, args...)
    try
        f(args...)
    catch e
        if e isa InterruptException
            println("\n", _dim("cancelled: back to the list")); sleep(0.6)
        elseif e isa EOFError
            rethrow()
        else
            caja("error (the menu keeps running; Julia was not touched)", [sprint(showerror, e)]; color="31")
            try _volver() catch end
        end
    end
end

function _figuras(r)
    script = joinpath(UTILITIES, "scripts", "plot_summary.py")
    if isfile(joinpath(r["dir"], "run.toml")) && isfile(joinpath(GTDGL, "scripts", "figures.jl"))
        # a release-2 run: its standard figures (the ladder sheet, |Ψ|² cuts with vortices, the band shares along x)
        println("release-2 figures (scripts/figures.jl) in ", joinpath(r["dir"], "figures"), " — README.txt there says what each one is")
        try run(addenv(`$(Base.julia_cmd().exec[1]) --startup-file=no --project=$GTDGL $(joinpath(GTDGL, "scripts", "figures.jl")) $(r["dir"])`,
                       "OPENBLAS_NUM_THREADS" => "1"))
        catch e; println(sprint(showerror, e)) end
    elseif Sys.which("python3") === nothing
        println("2D figures need Python 3 with matplotlib (optional)")
    else
        println("2D figures with matplotlib (V(J) and |Ψ|² maps) in ", joinpath(r["dir"], "figures"))
        try run(`python3 $script $(r["dir"])`) catch e; println(sprint(showerror, e)) end
    end
    _volver()
end

"""Watched folders: add one (typed, pasted or dragged from a file manager) or remove one."""
function _carpetas_menu()
    while true
        _clear()
        guardadas = [rstrip(_realpath(expanduser(x)), '/') for x in _carpetas_guardadas()]
        lin = [_dim("project (always): ") * join((relpath(d, BASE) for d in ROOTS_PROYECTO), ", ")]
        for d in EXTRA; d in guardadas || push!(lin, _dim("fixed: ") * d); end
        for (i, d) in enumerate(guardadas); push!(lin, "$(_K(string(i))) $d" * (isdir(d) ? "" : _dim("  (missing)"))); end
        append!(lin, ["", _dim("A Julia script that loads TDGL shows as live from any folder, listed or not."),
                      _dim("Listing a folder adds its finished runs to the table and to the results.")])
        caja("watched folders", lin; color="36")
        println("$(_K("+")) add: paste or drag the folder here   $(_K("-")) number: remove   Enter or $(_K("b")): back")
        r = _input("> ")
        (isempty(r) || lowercase(r) in ("b", "q")) && return
        if startswith(r, "-")
            n = tryparse(Int, strip(r[2:end]))
            (n !== nothing && 1 <= n <= length(guardadas)) && (println(_cambiar_carpeta(guardadas[n], true)); sleep(0.8))
            continue
        end
        startswith(r, "+") && (r = strip(r[2:end]); isempty(r) && (r = _input("folder > ")))
        println(_cambiar_carpeta(_ruta_pegada(r), false)); sleep(0.8)
    end
end

"""One key of the main screen. Runs inside _seguro."""
function _accion(key, rows, show, only_on)
    k = lowercase(key)
    if k == "g"; _geom_menu()
    elseif k in ("l", "n"); _launch_gtdgl()
    elseif k in ("h", "?"); _help()
    elseif k == "s"; r = _pick(filter(r -> r["on"], rows), "stop # > "); r === nothing || _stop_job(r)
    elseif k == "u"; r = _pick(filter(r -> !r["on"] && _es_gtdgl(r["dir"]), rows), "resume # > "); r === nothing || _resume_job(r)
    elseif k == "d"; r = _pick(filter(r -> !r["on"] && !r["frozen"], only_on ? collect_runs() : rows), "to trash_ # > "); r === nothing || _delete_job(r)
    elseif k == "o"; r = _pick(isempty(show) ? rows : show, "open # > "); r === nothing || _open_dir(r["dir"])
    elseif k == "f"; r = _pick(isempty(show) ? collect_runs() : show, "figures # > "); r === nothing || _figuras(r)
    elseif k == "v"; _resultados(isempty(show) ? collect_runs() : show)
    elseif k == "c"; _carpetas_menu()
    else
        n = tryparse(Int, k); (n !== nothing && 1 <= n <= length(show)) && detail(show[n])
    end
end

"""Redraw the main menu when the terminal changes size while it waits for a key: a window that opens at 80 columns and is
maximized right after (WezTerm with a maximize rule) otherwise keeps the narrow boxes, and on Wayland stays black until a key."""
function _al_redimensionar(dibujar, esperando, intervalo=0.25)
    antes = displaysize(stdout)
    while true
        sleep(intervalo)
        ahora = displaysize(stdout)
        ahora == antes && continue
        antes = ahora
        esperando[] || continue
        try
            dibujar(); print("> "); flush(stdout)
        catch
        end
    end
end

function interactive()
    Base.exit_on_sigint(false)
    _tty() && print("\e]0;TDGL\a")             # the terminal tab says TDGL, not Julia
    only_on = true
    rows, show = Dict{String,Any}[], Dict{String,Any}[]
    esperando = Ref(false)                      # the menu waits for a key: the size watcher may redraw it
    function dibujar()
        _clear()
        isempty(TERMINADAS) || caja("finished while the menu was open", TERMINADAS[max(1, end - 4):end]; color="32")
        rows = try
            r = collect_runs(); table(r; only_on=only_on); r
        catch e
            caja("error reading the runs", [sprint(showerror, e)]; color="31"); Dict{String,Any}[]
        end
        show = only_on ? filter(r -> r["on"], rows) : rows
        caja("keys", [
            "$(_K("l")) launch   $(_K("s")) stop   $(_K("u")) resume   $(_K("d")) to trash_   " * _dim("number = details"),
            "$(_K("a")) live/all   $(_K("r")) refresh   $(_K("o")) folder   $(_K("f")) figures   $(_K("v")) results",
            "$(_K("c")) watched folders   $(_K("g")) geometries and shape editor   $(_K("h")) help   $(_K("q")) quit (runs continue)",
            _dim("In every menu: Enter = default, b = previous step, Ctrl+C = back here.")]; color="33")
    end
    @async _vigia()
    _tty() && @async _al_redimensionar(dibujar, esperando)
    while true
        dibujar()
        key = try
            esperando[] = true
            _input("> ")
        catch e
            (e isa EOFError || e isa InterruptException) && (println(); return)
            rethrow()
        finally
            esperando[] = false
        end
        key in ("q", "Q") && return
        if key in ("a", "A")
            only_on = !only_on
        elseif !(key in ("r", "R", ""))
            try
                _seguro(_accion, key, rows, show, only_on)
            catch e
                e isa EOFError && return
                rethrow()
            end
        end
    end
end

const AYUDA = """
usage: tdgl-tui [--help] [--once [--all]] [--watch] [--results] [--add-dir [PATH]] [--rm-dir PATH]
                [--dirs] [--notify] [--editor] [rundir]

Terminal menu for TDGL runs: launch, watch, stop, resume.

  rundir            show the details of one run and exit
  --once            print the table of live runs once and exit
  --all             with --once: every run, not only the live ones
  --watch           no menu: notify on the desktop when a run finishes
  --results         print the quick results of every run and exit
  --add-dir [PATH]  watch PATH (default: the current folder); saved under XDG_CONFIG_HOME/tdgl_tui
  --rm-dir PATH     stop watching PATH
  --dirs            list the watched folders
  --notify          with --add-dir/--rm-dir: also a desktop notification
  --editor          start the shape editor server instead (--port N, --no-browser, --idle MIN)
"""

function (@main)(args)
    _recargar_carpetas()
    flag(f) = f in args
    if flag("-h") || flag("--help")
        print(AYUDA); return
    end
    if flag("--editor")
        return editor_main(filter(!=("--editor"), args))
    end
    i = findfirst(==("--add-dir"), args); j = findfirst(==("--rm-dir"), args)
    if i !== nothing || j !== nothing
        quitar = j !== nothing; k = quitar ? j : i
        ruta = k < length(args) && !startswith(args[k+1], "--") ? args[k+1] : (quitar ? error("--rm-dir needs a PATH") : ".")
        msg = _cambiar_carpeta(_ruta_pegada(ruta), quitar); println(msg)
        flag("--notify") && _notificar("TDGL", msg)
        return
    end
    if flag("--dirs")
        foreach(println, ROOTS); println("(list: $(_carpetas_file()); a Julia script that loads TDGL shows as live from any folder)"); return
    end
    pos = filter(a -> !startswith(a, "--"), args)
    if !isempty(pos)
        p = isdir(pos[1]) ? abspath(pos[1]) : abspath(BASE, pos[1])
        if isfile(joinpath(p,"STATUS.txt"))
            rows = filter(r -> realpath(r["dir"]) == realpath(p), collect_runs((p,); include_external=false))
        else
            rows = filter(r -> endswith(r["dir"], rstrip(pos[1], '/')), collect_runs())
        end
        isempty(rows) ? println("no run found at $p") : (try detail(rows[1]) catch e; e isa EOFError || rethrow() end)
        return
    end
    flag("--once") && return table(collect_runs(); only_on=!flag("--all"))
    if flag("--results")
        vistos = Set{String}()
        for r in collect_runs()
            res = [x for x in quick_result(r["dir"]) if !(x in vistos)]; union!(vistos, res)
            isempty(res) && continue
            println(r["tag"], r["on"] ? "  (live)" : ""); foreach(x -> println("  ", x), res)
        end
        return
    end
    if flag("--watch")
        println("watching the runs; a desktop notification is sent when one finishes (Ctrl+C to stop)")
        try _vigia() catch e; e isa InterruptException || rethrow() end
        return
    end
    interactive()
end

# --- shape editor server: 127.0.0.1 only, standard library only ---------------------------------
#   GET  /                  the editor
#   GET  /shapes            list of utilidades/shapes/*.toml (JSON)
#   GET  /shape?name=x      shape x as JSON (TOML parsed) plus its text
#   POST /save?name=x       writes shapes/x.toml; an existing one is MOVED to trash_/shapes/ (never deleted)
#   GET  /materials         the material files of release 2 (materials/*.toml): file, name, bands (JSON)
#   POST /saverun?name=x    writes shapes/x_run.toml, the run file the editor drafted (an existing one is MOVED to trash_)
#   GET  /ping, /quit       keep-alive from the page, and its "close server" button
const EDITOR_HTML = joinpath(UTILITIES, "editor", "shape_editor.html")
const _NOMBRE_OK = r"^[A-Za-z0-9_\-]{1,64}$"
const _ULTIMA = Ref(time())

_json(code, x) = (code, "application/json; charset=utf-8", Vector{UInt8}(json_string(x)))
_pct_dec(t) = _pct_bytes(replace(t, "+" => " "))
function _query(ruta)
    q = Dict{String,String}()
    i = findfirst('?', ruta); i === nothing && return (ruta, q)
    for par in split(ruta[i+1:end], '&'; keepempty=false)
        k, v = occursin('=', par) ? split(par, '='; limit=2) : (par, "")
        q[_pct_dec(k)] = _pct_dec(v)
    end
    (ruta[1:i-1], q)
end

"""The answer of the editor server to one request: (status, content type, body)."""
function _responder(metodo, ruta, cuerpo::Vector{UInt8})
    _ULTIMA[] = time()
    camino, q = _query(ruta)
    nombre = get(q, "name", "")
    if metodo == "GET"
        camino in ("/", "/shape_editor.html") && return (200, "text/html; charset=utf-8", read(EDITOR_HTML))
        camino == "/ping" && return _json(200, Dict("ok" => true))
        camino == "/quit" && return _json(200, Dict("ok" => true, "quit" => true))
        if camino == "/shapes"
            mkpath(FORMAS)
            return _json(200, sort([splitext(f)[1] for f in readdir(FORMAS) if endswith(f, ".toml")]))
        elseif camino == "/materials"
            d = joinpath(GTDGL, "materials")
            L = Dict{String,Any}[]
            for f in (isdir(d) ? sort(readdir(d)) : String[])
                endswith(f, ".toml") && f != "template.toml" || continue
                m = try TOML.parsefile(joinpath(d, f)) catch; continue end
                push!(L, Dict("file" => f, "name" => string(get(m, "name", "")), "bands" => length(get(m, "band", []))))
            end
            return _json(200, L)
        elseif camino == "/shape"
            occursin(_NOMBRE_OK, nombre) || return _json(400, Dict("error" => "name: letters, digits, _ and - (max. 64)"))
            p = joinpath(FORMAS, nombre * ".toml")
            isfile(p) || return _json(404, Dict("error" => "$(basename(p)) does not exist"))
            texto = read(p, String)
            datos = try TOML.parse(texto) catch e; return _json(422, Dict("error" => "invalid TOML: " * sprint(showerror, e))) end
            return _json(200, Dict("toml" => datos, "text" => texto))
        end
    elseif metodo == "POST" && camino == "/saverun"
        occursin(_NOMBRE_OK, nombre) || return _json(400, Dict("error" => "name: letters, digits, _ and - (max. 64)"))
        (isempty(cuerpo) || length(cuerpo) > 200_000) && return _json(400, Dict("error" => "empty or too large body"))
        texto = String(copy(cuerpo))
        try TOML.parse(texto) catch e; return _json(422, Dict("error" => "invalid TOML: " * sprint(showerror, e))) end
        mkpath(FORMAS); dest = joinpath(FORMAS, nombre * "_run.toml"); movido = nothing
        if isfile(dest)
            papelera = joinpath(BASE, "trash_", "shapes"); mkpath(papelera)
            movido = joinpath(papelera, nombre * "_run_" * Dates.format(now(), "yyyymmdd_HHMMSS") * ".toml"); mv(dest, movido)
        end
        write(dest, texto)
        return _json(200, Dict("ok" => true, "path" => relpath(dest, BASE), "previous" => movido === nothing ? nothing : relpath(movido, BASE)))
    elseif metodo == "POST" && camino == "/save"
        occursin(_NOMBRE_OK, nombre) || return _json(400, Dict("error" => "name: letters, digits, _ and - (max. 64)"))
        (isempty(cuerpo) || length(cuerpo) > 2_000_000) && return _json(400, Dict("error" => "empty or too large body"))
        texto = String(copy(cuerpo))
        try TOML.parse(texto) catch e; return _json(422, Dict("error" => "invalid TOML: " * sprint(showerror, e))) end
        mkpath(FORMAS); dest = joinpath(FORMAS, nombre * ".toml"); movido = nothing
        if isfile(dest)
            papelera = joinpath(BASE, "trash_", "shapes"); mkpath(papelera)
            movido = joinpath(papelera, nombre * "_" * Dates.format(now(), "yyyymmdd_HHMMSS") * ".toml"); mv(dest, movido)
        end
        write(dest, texto)
        return _json(200, Dict("ok" => true, "path" => relpath(dest, BASE), "previous" => movido === nothing ? nothing : relpath(movido, BASE)))
    end
    _json(404, Dict("error" => "not found"))
end

const _RAZON = Dict(200 => "OK", 400 => "Bad Request", 404 => "Not Found", 422 => "Unprocessable Entity", 500 => "Internal Server Error")

function _atender(sock, srv)
    try
        linea = readline(sock); isempty(linea) && return
        partes = split(linea, ' '); length(partes) >= 2 || return
        metodo, ruta = partes[1], partes[2]
        cab = Dict{String,String}()
        while true
            l = strip(readline(sock)); isempty(l) && break
            occursin(':', l) || continue
            k, v = split(l, ':'; limit=2); cab[lowercase(strip(k))] = strip(v)
        end
        n = something(tryparse(Int, get(cab, "content-length", "0")), 0)
        cuerpo = metodo == "POST" && 0 < n <= 2_000_000 ? read(sock, n) : UInt8[]
        code, tipo, datos = try
            _responder(metodo, ruta, cuerpo)
        catch e
            _json(500, Dict("error" => sprint(showerror, e)))
        end
        write(sock, "HTTP/1.1 $code $(get(_RAZON, code, ""))\r\nContent-Type: $tipo\r\nContent-Length: $(length(datos))\r\n" *
                    "Cache-Control: no-store\r\nConnection: close\r\n\r\n", datos)
        if startswith(ruta, "/quit")
            println("closed from the page: stopping the editor server"); close(srv)
        end
    catch
    finally
        close(sock)
    end
end

"""The shape editor server. `editor_main(["--port", "8765", "--no-browser", "--idle", "30"])`."""
function editor_main(args)
    if "-h" in args || "--help" in args
        println("usage: julia utilidades/editor/server.jl [--port N] [--no-browser] [--idle MIN]")
        println("Serve the geometry editor on 127.0.0.1 (default port 8765).")
        println("--no-browser skips browser launch. --idle stops after inactivity (default 30 minutes, 0 disables).")
        return
    end
    opt(k, d) = (i = findfirst(==(k), args); i === nothing || i == length(args) ? d : args[i+1])
    puerto = parse(Int, opt("--port", "8765")); idle = parse(Float64, opt("--idle", "30"))
    srv = listen(ip"127.0.0.1", puerto)
    _ULTIMA[] = time()      # the Ref is set when the module is precompiled: without this the idle check sees days of
                            # silence and stops the server before the browser connects
    url = "http://127.0.0.1:$puerto/"
    println("shape editor: $url   (Ctrl+C to close)\nsaves to: $FORMAS")
    "--no-browser" in args || _abrir(url)
    if idle > 0
        @async begin
            while isopen(srv) && time() - _ULTIMA[] < 60idle
                sleep(min(10.0, 15idle))
            end
            isopen(srv) && (println("idle: stopping the editor server"); close(srv))
        end
    end
    while isopen(srv)
        sock = try accept(srv) catch; break end
        @async _atender(sock, srv)
    end
end

# --- precompile workload: a fake run, listed, summarised and shown, so the code is cached ----------
if ccall(:jl_generating_output, Cint, ()) == 1
    let d = mktempdir(), r = joinpath(d, "runs", "demo")
        mkpath(r)
        write(joinpath(r, "STATUS.txt"), "done J=+0.1\n")
        write(joinpath(r, "run_info.txt"), "dt=0.02\nlMax=40\nt_cycle=0.8\n")
        write(joinpath(r, "job.json"), "{\"geom\": \"WEDGE\", \"kappa\": 2.0, \"J_list\": [0.1, 0.2], \"calor\": null, " *
              "\"n_expected\": 4, \"Nx\": 40, \"Ny\": 24, \"Nz\": 6, \"dx\": 0.5, \"project\": \"julia\"}")
        write(joinpath(r, "j_history.csv"), "time,pol,J,V,conv,it,Nv_s,Nv_p,psi_p2\n" *
              "2026-01-01 00:00:00,J+,0.1,1e-9,F,500,0,0,0.3\n2026-01-01 00:01:00,J+,0.2,0.5,V,2000,1,1,0.3\n" *
              "2026-01-01 00:02:00,J-,-0.1,-1e-9,F,500,0,0,0.3\n2026-01-01 00:03:00,J-,-0.2,-0.4,V,2000,1,1,0.3\n")
        empty!(ROOTS); push!(ROOTS, joinpath(d, "runs"))
        redirect_stdout(devnull) do
            rows = collect_runs()
            table(rows; only_on=false); table(rows; only_on=true)
            quick_result(r); _envolver(quick_result(r), 80)
            _ascii_curve(rows[1]["hist"], "+"); _term_texto(_term_de_job(rows[1]["job"]))
            json_string(Dict("a" => [1, 2], "b" => nothing)); _corta_medio("carpeta/run_largo_H0p09_neg", 20)
            # Compile command dispatch without executing actions against a user's installation.
            precompile(main, (Vector{String},))
            precompile(interactive, ())
            for (m, r) in (("GET", "/ping"), ("GET", "/shape?name=b%20ad"),
                           ("POST", "/save?name=b%20ad"), ("GET", "/nada"))
                _responder(m, r, UInt8[])
            end
        end
        empty!(ROOTS); empty!(ROOTS_PROYECTO); empty!(EXTRA)
    end
end

end # module
