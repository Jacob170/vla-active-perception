#!/usr/bin/env python3
"""EXPLORATORY follow-up to early_warning_t8.py (LIBERO-10 task 8). CPU only. NOT a test.

Written 2026-11-29 AFTER the locked rule ran (H10: 5/6 early but 11/14 false alarms; H50: alarms 4-14 steps after
onset, 3/14 false alarms). Everything here is chosen after seeing that, on the same 20 episodes, so any setting that
looks good is a candidate for a confirmation run on NEW episodes, never a result. The locked script is not changed;
the band/alarm/scoring functions are imported from it.

Family (fixed in this file before running it, reported in full, no setting dropped):
  horizons: stored se_h10 (eps 0.01), se_h50 (eps 0.03)
  signals : raw SE; EMA of SE (span 10, alpha = 2/11); slope = EMA(t) - EMA(t-10)
  centre/width: mean + k*SD and median + k*1.4826*MAD, k in 1, 1.5, 2, 2.5, 3, 4
  alarm   : 3 consecutive readings above the band (as in the locked rule); LOO for successes; >= 5 references
  scoring : as locked (EARLY / LATE / NONE / NO_COVERAGE; FALSE_ALARM / CLEAN), plus EARLY excluding ep04
            (Jacob judges ep04 a real success).
Phase check (Jacob's "SE always rises before the failing step"): mean EMA of successes and of failures in steps
150-199 and 230-279, and a figure with every episode's EMA (successes grey, failures red, onsets marked).
Usage: python early_warning_t8_explore.py --onsets .../libero_10/onsets.csv
"""
import argparse, json, os
import numpy as np
import early_warning_t8 as W

SPAN = 10
SLOPE_LAG = 10
KS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
CENTRES = ("mean_sd", "median_mad")
SIGNALS = ("raw", "ema", "slope")


def ema(x, span=SPAN):
    a = 2.0 / (span + 1)
    y = np.empty_like(x)
    y[0] = x[0]
    for t in range(1, len(x)):
        y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y


def signal(x, kind):
    if kind == "raw":
        return x
    e = ema(x)
    if kind == "ema":
        return e
    s = np.full_like(e, np.nan)
    s[SLOPE_LAG:] = e[SLOPE_LAG:] - e[:-SLOPE_LAG]
    return s


def band(refs, T, centre, k):
    b = np.full(T, np.nan)
    for t in range(T):
        v = np.array([r[t] for r in refs if len(r) > t and not np.isnan(r[t])])
        if len(v) < W.MIN_REF:
            continue
        if centre == "mean_sd":
            b[t] = v.mean() + k * v.std(ddof=1)
        else:
            med = np.median(v)
            b[t] = med + k * 1.4826 * np.median(np.abs(v - med))
    return b


def score(E, onsets, H, kind, centre, k):
    sig = {e["ep"]: signal(e["se"][H], kind) for e in E}
    succ = [e for e in E if e["success"]]
    out = {"EARLY": 0, "LATE": 0, "NONE": 0, "NO_COVERAGE": 0, "FALSE_ALARM": 0, "CLEAN": 0}
    leads, early_ex4 = [], 0
    for e in E:
        refs = [sig[r["ep"]] for r in succ if r is not e]
        x = sig[e["ep"]]
        b = band(refs, len(x), centre, k)
        a = W.first_alarm(np.nan_to_num(x, nan=-np.inf), b)
        if e["success"]:
            out["FALSE_ALARM" if a is not None else "CLEAN"] += 1
            continue
        on = onsets[e["ep"]]["onset_step"]
        if a is not None and a <= on:
            out["EARLY"] += 1
            leads.append(on - a)
            early_ex4 += e["ep"] != 4
        elif a is not None:
            out["LATE"] += 1
        elif on > W.last_defined(b):
            out["NO_COVERAGE"] += 1
        else:
            out["NONE"] += 1
    return {"H": H, "signal": kind, "centre": centre, "k": k, **out,
            "early_excl_ep04": early_ex4, "median_lead": float(np.median(leads)) if leads else None}


def phase(E, H):
    def m(es, lo, hi):
        v = [ema(e["se"][H])[lo:hi].mean() for e in es if len(e["se"][H]) >= hi]
        return float(np.mean(v)) if v else None
    S = [e for e in E if e["success"]]
    F = [e for e in E if not e["success"]]
    res = {grp: {"steps_150_199": m(es, 150, 200), "steps_230_279": m(es, 230, 280), "n": len(es)}
           for grp, es in (("success", S), ("failure", F))}
    # 10-step bins 150-350, mean EMA per group (successes still running only)
    res["bins_10"] = {f"{lo}-{lo + 9}": {"success": m(S, lo, lo + 10), "failure": m(F, lo, lo + 10)}
                      for lo in range(150, 350, 10)}
    return res


def figure(E, onsets, run):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:
        print(f"[plot] skipped: {ex}")
        return
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, H in zip(axs, W.HS):
        for e in E:
            y = ema(e["se"][H])
            if e["success"]:
                ax.plot(y, color="0.6", lw=0.8)
            else:
                ax.plot(y, color="tab:red", lw=1.0)
                on = onsets[e["ep"]]["onset_step"]
                ax.plot([on], [y[on]], "kv", ms=6)
                ax.annotate(f"{e['ep']}", (on, y[on]), fontsize=7, xytext=(3, 4), textcoords="offset points")
        ax.set_ylabel(f"EMA(SE) H{H}")
    axs[0].set_title("LIBERO-10 task 8: EMA span 10 of SE, grey = 14 successes, red = 6 failures, v = onset")
    axs[1].set_xlabel("step")
    fig.tight_layout()
    out = os.path.join(run, "early_warning_t8_explore_ema.png")
    fig.savefig(out, dpi=110)
    print(f"[plot] {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=W.RUN)
    ap.add_argument("--onsets", required=True)
    a = ap.parse_args()
    E, onsets = W.load(a.run), W.read_onsets(a.onsets)
    rows = [score(E, onsets, H, s, c, k) for H in W.HS for s in SIGNALS for c in CENTRES for k in KS]
    res = {"note": __doc__, "rows": rows, "phase": {f"H{H}": phase(E, H) for H in W.HS}}
    out = os.path.join(a.run, "early_warning_t8_explore.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print("H  signal centre     k    early/6 excl04/5 late none nocov false/14 median_lead")
    for r in rows:
        print(f"{r['H']:<3}{r['signal']:<7}{r['centre']:<11}{r['k']:<5}{r['EARLY']:>6} {r['early_excl_ep04']:>8} "
              f"{r['LATE']:>5}{r['NONE']:>5}{r['NO_COVERAGE']:>6}{r['FALSE_ALARM']:>9}  {r['median_lead']}")
    for H, ph in res["phase"].items():
        print(f"phase {H}: " + "; ".join(f"{g} 150-199 {ph[g]['steps_150_199']:.3f} 230-279 {ph[g]['steps_230_279']:.3f}"
                                         for g in ("success", "failure")))
        print(f"  bins {H} (success/failure): " + ", ".join(
            f"{b} {v['success']:.2f}/{v['failure']:.2f}" for b, v in ph["bins_10"].items()
            if v["success"] is not None and v["failure"] is not None))
    print(f"written {out}")
    figure(E, onsets, a.run)


if __name__ == "__main__":
    main()
