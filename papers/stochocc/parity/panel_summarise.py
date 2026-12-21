"""
Compare the panel results of the two sides (ashvini_panel_side.py, stochocc_panel_side.py).
    python panel_summarise.py A.json[,A2.json..] S.json[,S2.json..]
Per configuration: the smooth-control ratio Ashvini/stochocc for M_star and for the stellar metallicity Z_star = M_Z,star / M_star (median and range over
the trees where both have stars), and, if both have stochastic realisations, the offset Delta = <M_star> / M_star,smooth - 1 on each side (median over trees).
"""
import json, sys
import numpy as np


def load(arg):
    d = {}
    for f in arg.split(","): d.update(json.load(open(f)))
    return d


A, S = load(sys.argv[1]), load(sys.argv[2])
names = list(next(iter(S.values())))
print(f"{'config':15} {'n':>3} {'M* ctrl A/S med [min,max]':>30} {'Z* ctrl A/S med [min,max]':>30} {'Delta S':>8} {'Delta A':>8}")
for nm in names:
    r, rz, dS, dA = [], [], [], []
    for k in S:
        a, s = A.get(k, {}).get(nm), S[k].get(nm)
        if not a or not s or s["ctrl"][0] <= 0 or a["ctrl"][0] <= 0: continue
        r.append(a["ctrl"][0] / s["ctrl"][0])
        if s["ctrl"][1] > 0 and a["ctrl"][1] > 0: rz.append((a["ctrl"][1] / a["ctrl"][0]) / (s["ctrl"][1] / s["ctrl"][0]))
        if a["stoch"] and s["stoch"]:
            dA.append(np.mean([x[0] for x in a["stoch"]]) / a["ctrl"][0] - 1); dS.append(np.mean([x[0] for x in s["stoch"]]) / s["ctrl"][0] - 1)
    if not r: print(f"{nm:15} {0:3d}   (no cell with stars on both sides, or switch missing in Ashvini)"); continue
    f = lambda x: f"{np.median(x):.4f} [{np.min(x):.3f},{np.max(x):.3f}]" if x else "-"
    print(f"{nm:15} {len(r):3d} {f(r):>30} {f(rz):>30} {100*np.median(dS) if dS else float('nan'):7.1f}% {100*np.median(dA) if dA else float('nan'):7.1f}%")
