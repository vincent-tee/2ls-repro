"""Aggregate reproduction + hybrid results over seeds and score the pre-registered predictions."""
import os
import sys
import json
import glob
import numpy as np

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
C, D = 1024, 100
SD_FLOPS = C * D + C * D * D


def load(noise="gaussian"):
    out = {}
    for kind in ["balanced", "unbalanced"]:
        hs = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/hybrid_{kind}_{noise}_s*.json"))]
        if hs:
            out[kind] = hs
    return out


def seed_means(hs, tau, key, m=None):
    vals = []
    for h in hs:
        r = h["by_tau"][tau][key]
        vals.append(np.mean(r[str(m)] if m is not None else r))
    return np.array(vals)


def matched_m(hs, tau):
    """Largest m whose mean head FLOPs keep H-S-2LS within SD-2LS's budget."""
    ms = hs[0]["ms"]
    ok = [m for m in ms if np.mean([C * D + h["by_tau"][tau]["head_flops"][str(m)] for h in hs]) <= SD_FLOPS]
    return max(ok)


def main(noise="gaussian"):
    data = load(noise)
    report = {"noise": noise, "cells": []}
    p1_wins, p1_overlap = 0, 0
    print(f"\n=== {noise} clusters ===")
    print(f"{'data':10s} {'tau':>5s} {'m*':>4s} | {'S-2LS':>16s} {'SD-2LS':>16s} {'H-S-2LS(m*)':>16s} {'H-SD-2LS(m*)':>16s} {'Trunc(m*)':>16s}")
    for kind, hs in data.items():
        for tau in ["0.05", "0.1", "0.2"]:
            m = matched_m(hs, tau)
            s = seed_means(hs, tau, "s2ls"); sd = seed_means(hs, tau, "sd2ls")
            h = seed_means(hs, tau, "h_s2ls", m); hsd = seed_means(hs, tau, "h_sd2ls", m)
            tr = seed_means(hs, tau, "trunc", m)
            f = lambda a: f"{a.mean():.4f}[{a.min():.4f},{a.max():.4f}]"[:16]
            print(f"{kind:10s} {tau:>5s} {m:>4d} | {a2s(s)} {a2s(sd)} {a2s(h)} {a2s(hsd)} {a2s(tr)}")
            win = h.mean() < sd.mean()
            overlap = not (h.max() < sd.min() or sd.max() < h.min())
            p1_wins += win; p1_overlap += overlap
            ms = hs[0]["ms"]
            curve = {k: {mm: float(seed_means(hs, tau, k, mm).mean()) for mm in ms}
                     for k in ["h_s2ls", "h_sd2ls", "trunc"]}
            p2 = all(curve["h_s2ls"][mm] < curve["trunc"][mm] for mm in ms if mm <= 64)
            ratio = {mm: curve["h_s2ls"][mm] / curve["h_sd2ls"][mm] for mm in ms}
            report["cells"].append(dict(kind=kind, tau=tau, m_star=int(m),
                s2ls=s.tolist(), sd2ls=sd.tolist(), h_s2ls=h.tolist(), h_sd2ls=hsd.tolist(),
                trunc=tr.tolist(), p1_win=bool(win), p1_overlap=bool(overlap), p2=bool(p2),
                p3_ratio_HS_over_HSD=ratio, curves=curve,
                head_flops={mm: float(np.mean([hh["by_tau"][tau]["head_flops"][str(mm)] for hh in hs])) for mm in ms}))
    n = len(report["cells"])
    report["P1"] = dict(wins=int(p1_wins), overlapping=int(p1_overlap), cells=n,
                        passed=bool(p1_wins >= n - 1 and p1_overlap <= 1))
    report["P2_all_cells"] = all(c["p2"] for c in report["cells"])
    print(f"\nP1: H-S-2LS beats SD-2LS at matched FLOPs in {p1_wins}/{n} cells; seed ranges overlap in {p1_overlap}. "
          f"PASSED={report['P1']['passed']}")
    print(f"P2: hybrid < truncation at every m<=64 in all cells: {report['P2_all_cells']} "
          f"({sum(c['p2'] for c in report['cells'])}/{n})")
    print("P3: KL(H-S-2LS)/KL(H-SD-2LS) by m")
    for c in report["cells"]:
        print(f"   {c['kind']:10s} tau={c['tau']:>4s} " + " ".join(f"{k}:{v:.2f}" for k, v in c["p3_ratio_HS_over_HSD"].items()))
    with open(f"{R}/summary_{noise}.json", "w") as fh:
        json.dump(report, fh, indent=1)


def a2s(a):
    return f"{a.mean():.4f}±{a.std():.4f}".rjust(16)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
