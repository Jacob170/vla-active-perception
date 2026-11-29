#!/usr/bin/env python3
"""Per-task classic-LIBERO SE baseline on the 8 LIBERO-Pro2.0 evaluation tasks. CPU only.

Rule fixed before any number was seen (coordinator note 2026-11-29):
  * New runs (se_logs of libero_object, libero_goal, libero_10, libero_spatial_extra10_offset10): use the stored
    se_h10 / se_h50 (they were written with eps_h10 = 0.01, eps_h50 = 0.03; the scalar 'eps' = 0.02 is NOT used).
  * Old Spatial tasks 0 and 8 (pi05_a13b_v2_full, stored eps 0.02): recompute V1 SE (se_lib.variant_se
    'V1_endpoint_g0') from the stored plans at H10 eps 0.01 and H50 eps 0.03, as se_triple.py does. Gate: recompute at
    the STORED eps must equal the stored SE on >= 98% of readings (|diff| < 1e-9), else stop.
  * Per task: n, successes, failures, success lengths (median/min/max), K = shortest success length in that task,
    episode feature = mean SE over the first K readings (H10, H50): mean, SD (ddof = 1), min, max, for successes and
    for failures. Fraction of readings at the SE ceiling (>= 2.7526 - 1e-9) over ALL readings of the task.
    Spatial 0 and 8: old 10 (init states 0-9) and new 10 (init states 10-19) pooled, and also printed separately
    (same K, the pooled one).
  * Only success-vs-failure statistic: libero_10 task 8, H10 primary and H50 secondary: AUROC (failure higher =
    positive), exact permutation p (two-sided: share of all C(n, k) label arrangements with |AUROC - 0.5| >=
    observed |AUROC - 0.5|), bootstrap 95% CI (2000 resamples of episodes, seed 0, se_lib.bootstrap_ci).
    libero_goal task 3 and libero_10 task 5: AUROC only, no p-value.
Usage: python baseline_pro2tasks.py [--runs DIR] [--old DIR]
"""
import argparse, csv, glob, os, sys
import numpy as np
import se_lib as L

RUNS = os.path.expanduser("~/runs/pi05_classic_se_baseline_pro2tasks")
OLD = os.path.expanduser("~/runs/pi05_a13b_v2_full")
SUITES = ["libero_object", "libero_goal", "libero_10", "libero_spatial_extra10_offset10"]
OLD_TASKS = (0, 8)
GATE = 0.98
CEIL = L.SE_CEIL
PRIMARY = ("libero_10", 8)
DESCRIPTIVE = [("libero_goal", 3), ("libero_10", 5)]


def load_new(runs):
    out = []
    for s in SUITES:
        for f in L.episode_files(os.path.join(runs, s)):
            z = np.load(f)
            assert abs(float(z["eps_h10"]) - 0.01) < 1e-12 and abs(float(z["eps_h50"]) - 0.03) < 1e-12, f
            out.append({"suite": "libero_spatial" if s.startswith("libero_spatial") else s,
                        "source": "new", "task": int(z["task_id"]), "ep": int(z["episode_in_task"]),
                        "success": bool(z["success"]), "steps": int(z["plans"].shape[0]),
                        "se": {H: np.asarray(z[f"se_h{H}"], float) for H in L.HORIZONS}})
    return out


def load_old(old):
    out, tot, ident = [], {10: 0, 50: 0}, {10: 0, 50: 0}
    for f in L.episode_files(old):
        e = L.load(f)
        if e["task"] not in OLD_TASKS:
            continue
        T = e["steps"]
        se = {H: np.zeros(T) for H in L.HORIZONS}
        chk = {H: np.zeros(T) for H in L.HORIZONS}
        for t in range(T):
            P, R, G = L.step_poses(e["plans"][t], e["eef_pos"][t], e["eef_mat"][t], e["ps"], e["rs"])
            gaps = L.pose_gaps(P, R)
            g_ref = L.gripper_ref(e["actions"], t)
            for H in L.HORIZONS:
                pc = L.condensed(gaps[H - 1])
                se[H][t], _ = L.variant_se("V1_endpoint_g0", pc, G, g_ref, H, L.FROZEN_EPS[H])
                chk[H][t], _ = L.variant_se("V1_endpoint_g0", pc, G, g_ref, H, e["eps_stored"])
        for H in L.HORIZONS:
            d = np.abs(chk[H] - e["se_stored"][H])
            tot[H] += len(d)
            ident[H] += int((d < 1e-9).sum())
        out.append({"suite": "libero_spatial", "source": "old", "task": e["task"], "ep": e["ep"],
                    "success": e["success"], "steps": T, "se": se, "eps_stored": e["eps_stored"]})
        print(f"[old] {e['file']} done", flush=True)
    match = {H: ident[H] / tot[H] for H in L.HORIZONS}
    return out, match, tot


def stats(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max())}


def lens(v):
    return {"n": len(v), "median": float(np.median(v)), "min": int(min(v)), "max": int(max(v))} if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--old", default=OLD)
    a = ap.parse_args()

    old, match, nread = load_old(a.old)
    res = {"rule": __doc__, "old_recompute_vs_stored_at_stored_eps": {
        f"H{H}": {"share_identical": match[H], "readings": nread[H]} for H in L.HORIZONS},
        "old_stored_eps": sorted({round(e["eps_stored"], 6) for e in old})}
    print("[gate] old Spatial 0/8 recompute at stored eps vs stored SE (|diff|<1e-9): "
          + ", ".join(f"H{H} {100 * match[H]:.2f}% of {nread[H]}" for H in L.HORIZONS))
    if min(match.values()) < GATE:
        res["verdict"] = "GATE FAILED"
        L.write_json(os.path.join(a.runs, "baseline_summary.json"), res)
        sys.exit("GATE FAILED (< 98%) - stop")

    E = [e for e in load_new(a.runs)] + old
    keys = sorted({(e["suite"], e["task"]) for e in E},
                  key=lambda k: (["libero_object", "libero_goal", "libero_10", "libero_spatial"].index(k[0]), k[1]))
    res["tasks"] = {}
    for (s, t) in keys:
        ee = [e for e in E if e["suite"] == s and e["task"] == t]
        succ = [e for e in ee if e["success"]]
        fail = [e for e in ee if not e["success"]]
        K = min(e["steps"] for e in succ)
        for e in ee:
            e["K"] = K
            e["feat"] = {H: float(e["se"][H][:K].mean()) for H in L.HORIZONS}
        cell = {"n": len(ee), "successes": len(succ), "failures": len(fail), "K": K,
                "success_length": lens([e["steps"] for e in succ]),
                "failure_length": lens([e["steps"] for e in fail]),
                "feature": {f"H{H}": {"success": stats([e["feat"][H] for e in succ]),
                                      "failure": stats([e["feat"][H] for e in fail])} for H in L.HORIZONS},
                "frac_at_ceiling_all_readings": {
                    f"H{H}": float(np.mean(np.concatenate([e["se"][H] for e in ee]) >= CEIL - 1e-9)) for H in L.HORIZONS},
                "n_readings": int(sum(e["steps"] for e in ee))}
        if s == "libero_spatial":
            cell["by_source"] = {}
            for src in ("old", "new"):
                es = [e for e in ee if e["source"] == src]
                ss = [e for e in es if e["success"]]
                ff = [e for e in es if not e["success"]]
                cell["by_source"][src] = {
                    "n": len(es), "successes": len(ss), "failures": len(ff),
                    "success_length": lens([e["steps"] for e in ss]),
                    "feature": {f"H{H}": {"success": stats([e["feat"][H] for e in ss]),
                                          "failure": stats([e["feat"][H] for e in ff])} for H in L.HORIZONS},
                    "frac_at_ceiling_all_readings": {
                        f"H{H}": float(np.mean(np.concatenate([e["se"][H] for e in es]) >= CEIL - 1e-9)) for H in L.HORIZONS}}
        res["tasks"][f"{s}/task{t}"] = cell

    # the only success-vs-failure statistic
    def auc_for(s, t, H):
        ee = [{"task": t, "success": e["success"], "f": e["feat"][H]} for e in E if e["suite"] == s and e["task"] == t]
        f = [e["f"] for e in ee if not e["success"]]
        g = [e["f"] for e in ee if e["success"]]
        return ee, L.auroc(f, g), len(f), len(g)

    res["auroc"] = {}
    s, t = PRIMARY
    for H, role in ((10, "primary"), (50, "secondary")):
        ee, au, nf, ns = auc_for(s, t, H)
        key = lambda e: e["f"]
        perm = L.WithinTaskPerm(ee)
        assert perm.exact, "permutation not exact"
        pv = perm.perm_values([key(e) for e in ee])
        p2 = float((np.abs(pv - 0.5) >= abs(au - 0.5) - 1e-12).mean())
        ci = L.bootstrap_ci(ee, key, 2000, 0)
        res["auroc"][f"{s}/task{t}/H{H}"] = {"role": role, "failures": nf, "successes": ns, "auroc": au,
                                             "perm_p_two_sided_exact": p2, "n_arrangements": int(len(pv)),
                                             "bootstrap_ci95": list(ci), "n_boot": 2000, "seed": 0}
    for s, t in DESCRIPTIVE:
        for H in L.HORIZONS:
            _, au, nf, ns = auc_for(s, t, H)
            res["auroc"][f"{s}/task{t}/H{H}"] = {"role": "descriptive, no p-value", "failures": nf,
                                                 "successes": ns, "auroc": au}

    L.write_json(os.path.join(a.runs, "baseline_summary.json"), res)
    with open(os.path.join(a.runs, "baseline_features.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["suite", "task", "episode", "success", "length", "K", "feat_h10", "feat_h50", "source"])
        for e in sorted(E, key=lambda e: (keys.index((e["suite"], e["task"])), e["source"], e["ep"])):
            w.writerow([e["suite"], e["task"], e["ep"], int(e["success"]), e["steps"], e["K"],
                        f"{e['feat'][10]:.6f}", f"{e['feat'][50]:.6f}", e["source"]])
    print("BASELINE DONE")


if __name__ == "__main__":
    main()
