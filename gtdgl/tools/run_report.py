#!/usr/bin/env python3
"""One Markdown page per release-2 run: what was run and what it gave, readable without opening the code.

    python3 run_report.py RUNDIR [-o REPORT.md]        (scripts/figures.jl calls it; default RUNDIR/figures/REPORT.md)

From the folder of a run: what was run (material, mesh, the options that change the physics, from run.toml), every rung of
each ladder (J, V, the verdict, crossings per line, time held), the onset brackets and η (from output/summary.json when the
run wrote one, otherwise from the rungs), and the figures of figures/ with what each one shows (figures/README.txt).
Numbers are copied, not recomputed, except the brackets of a ladder without summary.json: the last silent rung below the first
flowing one, and η = (I+ − |I−|)/(I+ + |I−|) at the bracket centres with its range from the bracket ends.
"""
import argparse, csv, json, math, sys
from pathlib import Path

try:
    import tomllib
except ImportError:                                  # Python < 3.11
    tomllib = None

FLOW = ("V", "N", "D")


def rungs(dir: Path, label: str):
    p = dir / "output" / f"rungs_{label}.csv"
    if not p.is_file():
        return []
    rows = [l for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(rows))


def bracket(rows):
    """(lo, hi) of |J|: the last silent rung below the first flowing one; lo None when the ladder starts flowing."""
    any_band = bool(rows and "onset_class" in rows[0])
    if any_band:
        pts = [(abs(float(r["J"])), r["onset_class"]) for r in rows if abs(float(r["J"])) > 1e-12]
        flowing, silent = ("D",), "S"
    else:
        pts = [(abs(float(r["J"])), r["conv"]) for r in rows]
        flowing, silent = FLOW, "F"
    pts.sort(key=lambda t: t[0])
    iv = next((i for i, (_, c) in enumerate(pts) if c in flowing), None)
    if iv is None:
        return None
    lo = next((pts[i][0] for i in range(iv - 1, -1, -1) if pts[i][1] == silent), None)
    return (lo, pts[iv][0])


def eta(bp, bn):
    if not bp or not bn or any(x is None or not math.isfinite(x) for x in (*bp, *bn)):
        return None
    c = lambda b: (b[0] + b[1]) / 2
    f = lambda a, b: 100 * (a - b) / (a + b)
    if min(c(bp) + c(bn), bp[0] + bn[1], bp[1] + bn[0]) <= 0:
        return None
    return (f(c(bp), c(bn)), f(bp[0], bn[1]), f(bp[1], bn[0]))


def fmt_b(b):
    if not b:
        return "not reached"
    lo = '?' if b[0] is None else f'{b[0]:.4g}'
    hi = '∞' if b[1] is None else f'{b[1]:.4g}'
    return f"({lo}, {hi}]"


def finite_eta(e):
    return e is not None and len(e) == 3 and all(x is not None and math.isfinite(x) for x in e)


def read_summary(dir: Path):
    try:
        data = json.loads((dir / "output" / "summary.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "the rungs (no summary.json)"
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "the rungs (unreadable or incomplete summary.json)"
    if not isinstance(data, dict):
        return None, "the rungs (incomplete summary.json)"
    if not isinstance(data.get("result"), dict):
        return data, "the rungs (incomplete summary.json)"
    return data, "output/summary.json"


def summary_of(dir: Path, loaded=None):
    """Use the finished summary when available, otherwise reconstruct the brackets from the saved rungs."""
    data, source = read_summary(dir) if loaded is None else loaded
    if data is not None and isinstance(data.get("result"), dict):
        r = data["result"]
        bp, bn = r.get("bracket_pos"), r.get("bracket_neg")
        return dict(source="output/summary.json", bp=tuple(bp) if bp else None, bn=tuple(bn) if bn else None,
                    eta=tuple(r["eta_percent"]) if r.get("eta_percent") else None,
                    dbp=r.get("delay_bracket_pos"), dbn=r.get("delay_bracket_neg"),
                    deta=r.get("delay_eta_percent"), undecided=r.get("undecided", []))
    pos, neg = rungs(dir, "J+"), rungs(dir, "J-")
    bp, bn = bracket(pos), bracket(neg)
    undecided = []
    for rows, bounds in ((pos, bp), (neg, bn)):
        lo, hi = bounds or (None, math.inf)
        undecided.extend(float(row["J"]) for row in rows if row.get("onset_class") == "U"
                         and (lo or 0) < abs(float(row["J"])) < hi)
    return dict(source=source, bp=bp, bn=bn, eta=eta(bp, bn),
                dbp=None, dbn=None, deta=None, undecided=undecided)


def options(dir: Path, loaded=None):
    p = dir / "run.toml"
    if tomllib is None or not p.is_file():
        return None
    c = tomllib.loads(p.read_text())
    m, me, sc, g, r = (c.get(k, {}) for k in ("material", "mesh", "scheme", "geometry", "run"))
    bands = m.get("band", [])
    kappa = m.get("kappa")
    if kappa is None:
        data, _ = read_summary(dir) if loaded is None else loaded
        material = (data or {}).get("material")
        if isinstance(material, dict):
            kappa = material.get("kappa")
    if kappa is None:
        kappa = "from material file" if "file" in m else "unrecorded"
    lines = [f"- material: {m.get('file', 'inline')}, κ = {kappa}, " + (f"{len(bands)} band(s)" if bands else "the bands of the file")
             + (", ".join([""] + [f"{b.get('name', '?')}: KWT γ̃ = {b.get('gamma_kwt', 0)}" for b in bands]) if bands else ""),
             f"- mesh: {me.get('nx')} × {me.get('ny')} × {me.get('nz')} cells, dx = {me.get('dx')}, buffer {me.get('buf', 1)}",
             f"- geometry: {g.get('GEOM_MODE', '?')}" + (f" ({g['geom_file']})" if g.get("geom_file") else ""),
             f"- field H = {r.get('H')} Hc2; currents J = {r.get('J')}"]
    # material per region (release 2): the [materials.<name>] tables, what each changes, and its barrier
    for n, t in sorted(c.get("materials", {}).items()):
        tb = t.get("band", [])
        what = ", ".join(f"{b.get('name', '?')}: " + ", ".join(f"{k} = {v}" for k, v in b.items() if k != "name") for b in tb)
        tr = t.get("transparency", {})
        lines.append(f"- material per region: {n}" + (f" ({t['name']})" if t.get("name") else "") + (f"; {what}" if what else "")
                     + ("; barrier transparency " + ", ".join(f"to {o} {v}" for o, v in tr.items()) if tr else ""))
    if me.get("ghost_links") is False:
        lines.append("- ghost_links = false (the face links off)")
    keys = [k for k in ("rkl", "pcg_tol", "selffield_bc", "sigma_vac", "qp_exchange", "qp_split", "noise", "noise_field", "drag",
                        "dt_scale") if k in sc]
    # the defaults the folder started with (scheme_defaults.toml; a folder without it is from before 26-oct-2026: RKL, 1e-11)
    sd = dir / "scheme_defaults.toml"
    dflt = tomllib.loads(sd.read_text()) if sd.is_file() else None
    base = (f"rkl = {dflt.get('rkl')}, pcg_tol = {dflt.get('pcg_tol')} by default" if dflt else
            "the defaults of before 26-oct-2026 (rkl = true, pcg_tol = 1e-11)") + ", bar boundary, metal buffer unless given"
    lines.append("- scheme: " + ", ".join(f"{k} = {sc[k]}" for k in keys) + ("; " if keys else "") + base)
    if "heat" in c:
        lines.append("- heat: " + ", ".join(f"{k} = {v}" for k, v in c["heat"].items()))
    if "protocol" in c:
        lines.append("- protocol: " + ", ".join(f"{k} = {v}" for k, v in c["protocol"].items()))
    return lines


def report(dir: Path) -> str:
    out = [f"# {dir.resolve().name}", ""]
    loaded = read_summary(dir)
    o = options(dir, loaded)
    out += ["## What was run", ""] + (o if o else ["(no run.toml in the folder, or Python < 3.11)"]) + [""]
    s = summary_of(dir, loaded)
    out += ["## Onsets and efficiency", "", f"From {s['source']}; J in J0, η in %.", "",
            "| | bracket | by the delay |", "|---|---|---|",
            f"| J+ | {fmt_b(s['bp'])} | {fmt_b(tuple(s['dbp'])) if s['dbp'] else '—'} |",
            f"| J− | {fmt_b(s['bn'])} | {fmt_b(tuple(s['dbn'])) if s['dbn'] else '—'} |", ""]
    e = s["eta"]
    line = (f"η = {e[0]:.2f} % [{e[1]:.2f}, {e[2]:.2f}]" if finite_eta(e) else "η: two finite brackets are needed (a '?' means the silent "
            "rung below is not in this folder: a fine ladder started from another run's state).")
    if finite_eta(s["deta"]):
        line += f"; by the delay {s['deta'][0]:.2f} % [{s['deta'][1]:.2f}, {s['deta'][2]:.2f}]"
    out += [line, ""]
    if s["undecided"]:
        out += ["Undecided rungs: " + ", ".join(f"{j:+.4g}" for j in s["undecided"]), ""]
    for lab in ("J+", "J-"):
        rows = rungs(dir, lab)
        if not rows:
            continue
        any_band = "onset_class" in rows[0]
        heading = "| J | V | closure | crossings per line | time held (t_GL) |"
        separator = "|---|---|---|---|---|"
        if any_band:
            heading = heading.replace("| V |", "| V (band 1) |") + " window verdict | slip band |"
            separator += "---|---|"
        out += [f"## Ladder {lab.replace('-', '−')}", "", heading, separator]
        for r in rows:
            line = (f"| {float(r['J']):+.4f} | {float(r['V']):+.3e} | {r['conv'] or '(not run)'} | "
                    f"{float(r.get('crossings_per_line') or 0):.3g} | {float(r.get('t_int') or 0):.0f} |")
            if any_band:
                line += f" {r['onset_class']} | {r['slip_band']} |"
            out.append(line)
        out.append("")
    out.append("Verdicts: F silent (fixed point), V flowing, N a band went normal, D flowing found by the delay confirmation; "
               "T stopped at the thermal cutoff, * reached mMax without closure; an empty verdict is a rung the ladder did not run (it stopped after the flowing ones).")
    rd = dir / "figures" / "README.txt"
    if rd.is_file():
        out += ["", "## Figures", ""]
        for l in rd.read_text().splitlines()[1:]:
            name, _, what = l.partition(": ")
            out.append(f"- `{name}`: {what}" if what else f"- {l}")
    out += ["", "Written by gtdgl/tools/run_report.py from the files of the folder; it does not touch the run."]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir"); ap.add_argument("-o", "--out", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    if not (d / "output").is_dir():
        print(f"{d} has no output/: not the folder of a release-2 run"); sys.exit(1)
    o = Path(a.out) if a.out else d / "figures" / "REPORT.md"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(report(d))
    print(f"report in {o}")


if __name__ == "__main__":
    main()
