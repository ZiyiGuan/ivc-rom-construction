"""Series and pgfplots templates for the two implementation figures."""

def series_points(groups, config, metric, scale=1.0, per_hash=False):
    pts = {}
    for g in groups:
        if g["config"] != config or metric not in g:
            continue
        v = g[metric] * scale
        if per_hash:
            v = v / g["n"]
        pts[g["n"]] = v
    return [[n, pts[n]] for n in sorted(pts)]

MEM_TICKS = ("64,256,1024,4096,16384,65536", "64 MiB,256 MiB,1 GiB,4 GiB,16 GiB,64 GiB")
PROOF_TICKS = ("250,500,1000,2000,4000,8000", "250 kB,500 kB,1 MB,2 MB,4 MB,8 MB")

def tradeoff(groups):
    # Colours follow the entity across both figures: the capped prover (cap 8,192) is blue/orange here and in "systems".
    # Uncapped first, so that where the schedules coincide (up to 2^14) the capped series is drawn on top.
    S = [("uncapped, cached", "ours", "aqua", "triangle*"),
         ("uncapped, low-memory", "ours-lowmem", "yellow", "diamond*"),
         ("cap 8{,}192, cached", "ours-cap8192", "blue", "*"),
         ("cap 8{,}192, low-memory", "ours-cap8192-lowmem", "orange", "square*")]
    time_s = [{"name": n, "slot": sl, "marker": mk, "points": series_points(groups, c, "prover_s", 1000.0, True)}
              for n, c, sl, mk in S]
    mem_s = [{"name": n, "slot": sl, "marker": mk, "points": series_points(groups, c, "rss_mib")} for n, c, sl, mk in S]
    proof_s = [{"name": "uncapped", "short": "uncapped", "label_at_end": True, "slot": "aqua", "marker": "triangle*",
                "points": series_points(groups, "ours", "final_bytes", 1e-3)},
               {"name": "cap 8{,}192", "short": "cap 8{,}192", "label_at_end": True, "slot": "blue", "marker": "*",
                "points": series_points(groups, "ours-cap8192", "final_bytes", 1e-3)}]
    return {"name": "tradeoff", "legend": True, "legend_name": "tradeoffleg", "legend_columns": 4,
            "width": "5.75cm", "height": "4.8cm", "hsep": "1.45cm",
            "panels": [
                {"title": "(a) prover time per hash", "ylabel": "ms", "ymode": "linear", "ymin": 0, "series": time_s},
                {"title": "(b) peak memory", "ytick": MEM_TICKS[0], "yticklabels": MEM_TICKS[1], "ymin": 48, "series": mem_s},
                {"title": "(c) final proof", "ytick": PROOF_TICKS[0], "yticklabels": PROOF_TICKS[1], "series": proof_s}]}

TIME_TICKS = ("0.1,1,10,100,1000", "0.1 ms,1 ms,10 ms,100 ms,1 s")
SIZE_TICKS = ("10,100,1000,10000", "10 kB,100 kB,1 MB,10 MB")

def systems(groups):
    """Proof after every publication for each system."""
    S = [("ours, cap 8{,}192, cached", "blue", "*"), ("ours, cap 8{,}192, low-memory", "orange", "square*"),
         ("Flock in our compiler", "violet", "triangle*"), ("Flock, re-proving", "magenta", "diamond*"),
         ("Nova, BN254", "green", "pentagon*"), ("Plonky2", "red", "otimes*")]
    def six(o1, o2, f1, f2, b1, b2):
        return [{"name": n, "slot": sl, "marker": mk, "points": pts} for (n, sl, mk), pts in zip(S, [o1, o2, f1, f2, b1, b2])]
    time_s = six(series_points(groups, "ours-cap8192", "prover_s", 1000.0, True),
                 series_points(groups, "ours-cap8192-lowmem", "prover_s", 1000.0, True),
                 series_points(groups, "flock-binary", "prover_s", 1000.0, True), series_points(groups, "flock-naive", "prover_s", 1000.0, True),
                 series_points(groups, "nova-bn254-every", "prover_s", 1000.0, True), series_points(groups, "plonky2-std", "prover_s", 1000.0, True))
    mem_s = six(series_points(groups, "ours-cap8192", "rss_mib"), series_points(groups, "ours-cap8192-lowmem", "rss_mib"),
                series_points(groups, "flock-binary", "rss_mib"), series_points(groups, "flock-naive", "rss_mib"),
                series_points(groups, "nova-bn254-every", "rss_mib"), series_points(groups, "plonky2-std", "rss_mib"))
    proof_s = six(series_points(groups, "ours-cap8192", "final_bytes", 1e-3), [],
                  series_points(groups, "flock-binary", "final_bytes", 1e-3), series_points(groups, "flock-naive", "final_bytes", 1e-3),
                  series_points(groups, "nova-bn254-every", "final_bytes", 1e-3), series_points(groups, "plonky2-std", "final_bytes", 1e-3))
    proof_s = [x for x in proof_s if x["points"]]
    proof_s[0]["name"] = "ours, cap 8{,}192"
    return {"name": "systems", "legend": True, "legend_name": "systemsleg", "legend_columns": 3,
            "width": "5.75cm", "height": "4.8cm", "hsep": "1.45cm",
            "panels": [
                {"title": "(a) prover time per hash", "ytick": TIME_TICKS[0], "yticklabels": TIME_TICKS[1], "series": time_s},
                {"title": "(b) peak memory", "ytick": MEM_TICKS[0], "yticklabels": MEM_TICKS[1], "ymin": 48, "series": mem_s},
                {"title": "(c) final proof", "ytick": SIZE_TICKS[0], "yticklabels": SIZE_TICKS[1], "series": proof_s}]}

SLOTS = {"blue": "257de0", "orange": "f47230", "aqua": "00b894", "yellow": "f2a600",
         "magenta": "ee7fac", "green": "008a17", "violet": "6a4ce2", "red": "ec4647"}
HEAD = r"""%% Generated by reproduce.py.
\documentclass[11pt]{standalone}
\usepackage{times}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
%s
\begin{document}
\begin{tikzpicture}
"""

def color_defs():
    return "\n".join(r"\definecolor{s%s}{HTML}{%s}" % (k, v) for k, v in SLOTS.items())

def fmt_coords(pts):
    return " ".join("(%d,%.6g)" % (n, y) for n, y in pts if y is not None)

def figure(fig):
    out = [HEAD % color_defs()]
    npan = len(fig["panels"])
    width = fig.get("width", "4.6cm"); height = fig.get("height", "4.4cm")
    out.append(r"""\begin{groupplot}[group style={group size=%d by 1, horizontal sep=%s},
  width=%s, height=%s, xmode=log, ymode=log, log basis x=2,
  xtick={1024,4096,16384,65536,262144}, xticklabels={$2^{10}$,$2^{12}$,$2^{14}$,$2^{16}$,$2^{18}$},
  xmin=%s, xmax=%s, xlabel={hashes}, tick label style={font=\scriptsize}, label style={font=\footnotesize},
  title style={font=\footnotesize, yshift=-0.6ex}, grid=major, grid style={line width=0.3pt, draw=black!12},
  axis line style={draw=black!45}, tick style={draw=black!45}, every axis plot/.append style={line width=1pt, mark size=2.2pt},
  clip=false, legend style={font=\scriptsize, draw=none, fill=none}, legend cell align=left]""" % (
        npan, fig.get("hsep", "1.25cm"), width, height, fig.get("xmin", 700), fig.get("xmax", 380000)))
    legend_done = False
    for i, p in enumerate(fig["panels"]):
        opts = ["title={%s}" % p["title"]]
        if p.get("ymode") == "linear": opts.append("ymode=normal")
        if p.get("yextra"): opts.append(p["yextra"])
        if p.get("ylabel"): opts.append("ylabel={%s}" % p["ylabel"])
        if p.get("ymin") is not None: opts.append("ymin=%s" % p["ymin"])
        if p.get("ymax") is not None: opts.append("ymax=%s" % p["ymax"])
        if p.get("ytick"): opts.append("ytick={%s}" % p["ytick"])
        if p.get("yticklabels"): opts.append("yticklabels={%s}" % p["yticklabels"])
        if i == fig.get("legend_panel", 0) and fig.get("legend"):
            opts.append("legend to name=%s, legend columns=%d" % (fig["legend_name"], fig.get("legend_columns", 3)))
        out.append(r"\nextgroupplot[%s]" % ", ".join(opts))
        for g in p.get("guides", []):
            out.append(r"\addplot[draw=black!35, dashed, line width=0.6pt, mark=none, forget plot] coordinates {%s};" % fmt_coords(g["points"]))
            if g.get("label"):
                n, y = g["points"][-1]
                out.append(r"\node[anchor=%s, font=\scriptsize, text=black!55, inner sep=1pt] at (axis cs:%d,%.6g) {%s};" % (
                    g.get("anchor", "south east"), n, y, g["label"]))
        for s in p["series"]:
            style = "solid, color=s%s, mark=%s, mark options={solid, fill=s%s}%s" % (
                s["slot"], s["marker"], s["slot"], ", " + s["style"] if s.get("style") else "")
            out.append(r"\addplot+[%s] coordinates {%s};" % (style, fmt_coords(s["points"])))
            if i == fig.get("legend_panel", 0) and fig.get("legend"):
                out.append(r"\addlegendentry{%s}" % s["name"])
            if s.get("label_at_end"):
                pts = [q for q in s["points"] if q[1] is not None]
                n, y = pts[-1]
                out.append(r"\node[anchor=west, font=\scriptsize, text=black!80, inner sep=1pt%s] at (axis cs:%d,%.6g) {%s};" % (
                    ", " + s["label_style"] if s.get("label_style") else "", n * 1.25, y * s.get("label_dy", 1.0), s["short"]))
    out.append(r"\end{groupplot}")
    if fig.get("legend"):
        out.append(r"\node[anchor=south] at ($(group c1r1.north west)!0.5!(group c%dr1.north east)+(0,0.55cm)$) {\pgfplotslegendfromname{%s}};" % (
            npan, fig["legend_name"]))
    out.append(r"\end{tikzpicture}")
    out.append(r"\end{document}")
    return "\n".join(out) + "\n"
