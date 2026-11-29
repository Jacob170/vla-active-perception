#!/usr/bin/env python3
"""Early-warning check on LIBERO-10 task 8 (classic baseline run). CPU only, no GPU.

Question: does per-step SE rise above the normal range of successful episodes BEFORE the robot starts to fail?
This is a hint, not a test: 6 failures in one task. No p-value is computed.

RULE, fixed 2026-11-29 before any per-step SE of these 20 episodes was looked at and before the failure onsets
were marked (Jacob proposed band / 3-in-a-row / leave-one-out in the thread; Claude fixed the details below):
  * Data: ~/runs/pi05_classic_se_baseline_pro2tasks/libero_10/se_logs/task08_ep*.npz (14 successes, 6 failures).
    Stored se_h10 (eps 0.01) is PRIMARY; stored se_h50 (eps 0.03) is SECONDARY and reported the same way.
    One reading per env step; reading index t = the "step" number printed on the video frame.
  * Band at step t: mean + 2 * SD (ddof = 1) of the reference successes that are still running at t
    (episode length > t). Defined only where >= MIN_REF = 5 reference successes are running; elsewhere undefined.
  * Leave-one-out: a success is scored against a band built from the other 13 successes; a failure against all 14.
  * Alarm: the first step t at which SE > band at t-2, t-1 and t (three consecutive readings, band defined at all
    three). alarm_step = t (the third reading).
  * Failure onset: marked by Jacob from the video BEFORE seeing any SE curve, as the frame step where things start to
    go wrong (missed grasp, dropped object, arm starts repeating). File onsets.csv: episode,onset_step,onset_sec,note
    (give onset_step, or onset_sec = seconds into the video; step = round(sec * 20), one frame per env step).
  * Failure outcomes: EARLY if alarm_step <= onset_step (lead = onset_step - alarm_step); LATE if the alarm comes
    after onset; NONE if no alarm. NO_COVERAGE if onset_step is past the last step where the band is defined and no
    alarm came before it (cannot be judged).
  * Success outcome: FALSE_ALARM if an alarm fires anywhere in the steps where its band is defined, else CLEAN.
  * Report: counts per outcome, leads, false-alarm count, last band-defined step. Nothing else is decided after.
Modes:
  blind   write copies of the videos with the SE text on each frame blacked out (step number kept) -> videos_blind/
  analyze needs --onsets; writes early_warning_t8.json next to the run
"""
import argparse, csv, glob, json, os, re, sys
import numpy as np

RUN = os.path.expanduser("~/runs/pi05_classic_se_baseline_pro2tasks/libero_10")
TASK = 8
MIN_REF = 5
K_SD = 2.0
RUNLEN = 3
HS = (10, 50)
BAND_H = 28        # height of the black text band written by a13b_own_loop._video_frame
VIDEO_FPS = 20     # a13b_own_loop.VIDEO_FPS
KEEP_X = 235       # "task08 ep00 step 123" ends before this x at font 0.55; SE text comes after


def load(run):
    files = sorted(glob.glob(os.path.join(run, "se_logs", f"task{TASK:02d}_ep*.npz")))
    if not files:
        sys.exit(f"no npz for task {TASK} in {run}/se_logs")
    E = []
    for f in files:
        z = np.load(f)
        assert int(z["task_id"]) == TASK, f
        assert abs(float(z["eps_h10"]) - 0.01) < 1e-12 and abs(float(z["eps_h50"]) - 0.03) < 1e-12, f
        E.append({"ep": int(z["episode_in_task"]), "success": bool(z["success"]),
                  "se": {H: np.asarray(z[f"se_h{H}"], float) for H in HS}})
    return E


def band(refs, H, T):
    """mean + K_SD * SD over reference episodes running at each t < T; nan where fewer than MIN_REF run."""
    b = np.full(T, np.nan)
    for t in range(T):
        v = [r["se"][H][t] for r in refs if len(r["se"][H]) > t]
        if len(v) >= MIN_REF:
            b[t] = np.mean(v) + K_SD * np.std(v, ddof=1)
    return b


def first_alarm(se, b):
    above = (se > b) & ~np.isnan(b)
    for t in range(RUNLEN - 1, len(se)):
        if above[t - RUNLEN + 1:t + 1].all():
            return t
    return None


def last_defined(b):
    d = np.where(~np.isnan(b))[0]
    return int(d[-1]) if len(d) else -1


def analyze(E, onsets):
    succ = [e for e in E if e["success"]]
    fail = [e for e in E if not e["success"]]
    missing = [e["ep"] for e in fail if e["ep"] not in onsets]
    if missing:
        sys.exit(f"onset missing for failure episodes {missing}")
    out = {"n_success": len(succ), "n_failure": len(fail), "horizons": {}}
    for H in HS:
        rows, cnt = [], {}
        for e in E:
            refs = [r for r in succ if r is not e]
            T = len(e["se"][H])
            b = band(refs, H, T)
            a = first_alarm(e["se"][H], b)
            ld = last_defined(b)
            r = {"episode": e["ep"], "success": e["success"], "length": T, "alarm_step": a,
                 "last_band_step": ld}
            if e["success"]:
                r["outcome"] = "FALSE_ALARM" if a is not None else "CLEAN"
            else:
                on = onsets[e["ep"]]["onset_step"]
                r["onset_step"] = on
                r["onset_note"] = onsets[e["ep"]]["note"]
                if a is not None and a <= on:
                    r["outcome"], r["lead_steps"] = "EARLY", on - a
                elif a is not None:
                    r["outcome"], r["lag_steps"] = "LATE", a - on
                elif on > ld:
                    r["outcome"] = "NO_COVERAGE"
                else:
                    r["outcome"] = "NONE"
            cnt[r["outcome"]] = cnt.get(r["outcome"], 0) + 1
            rows.append(r)
        leads = [r["lead_steps"] for r in rows if r.get("outcome") == "EARLY"]
        out["horizons"][f"H{H}"] = {
            "role": "primary" if H == 10 else "secondary", "counts": cnt, "episodes": rows,
            "lead_steps": {"values": leads, "median": float(np.median(leads)) if leads else None},
            "failures_warned_early": f"{cnt.get('EARLY', 0)} of {len(fail)}",
            "successes_false_alarm": f"{cnt.get('FALSE_ALARM', 0)} of {len(succ)}"}
    return out


def plot(E, onsets, run):
    """Descriptive figure, made only after the rule ran: SE per step of each failure with the band (all 14
    successes), the onset and the alarm. Not part of the decision."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:
        print(f"[plot] skipped: {ex}")
        return
    succ = [e for e in E if e["success"]]
    fail = sorted([e for e in E if not e["success"]], key=lambda e: e["ep"])
    for H in HS:
        fig, axs = plt.subplots(len(fail), 1, figsize=(10, 2.2 * len(fail)), sharex=True, squeeze=False)
        for ax, e in zip(axs[:, 0], fail):
            T = len(e["se"][H])
            b = band(succ, H, T)
            a = first_alarm(e["se"][H], b)
            ax.plot(e["se"][H], lw=0.8, color="tab:red", label="SE (failure)")
            ax.plot(b, lw=1.2, color="tab:gray", label="band: success mean + 2 SD")
            on = onsets[e["ep"]]["onset_step"]
            ax.axvline(on, color="k", ls="--", lw=1, label="onset (video)")
            if a is not None:
                ax.axvline(a, color="tab:orange", lw=1.5, label="alarm")
            ax.set_ylabel(f"ep {e['ep']}")
        axs[0, 0].legend(loc="upper left", fontsize=7, ncol=4)
        axs[-1, 0].set_xlabel("step")
        fig.suptitle(f"LIBERO-10 task 8 failures, SE H{H}")
        fig.tight_layout()
        out = os.path.join(run, f"early_warning_t8_H{H}.png")
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"[plot] {out}")


def read_onsets(path):
    o = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("episode", "").strip():
                continue
            if (row.get("onset_step") or "").strip():
                step = int(row["onset_step"])
            else:  # seconds into the video: one frame per env step at VIDEO_FPS, frame k = step k
                step = int(round(float(row["onset_sec"]) * VIDEO_FPS))
            o[int(row["episode"])] = {"onset_step": step, "note": row.get("note", ""),
                                      "onset_sec": (row.get("onset_sec") or "").strip()}
    return o


def blind(run):
    import imageio.v2 as imageio
    src = sorted(glob.glob(os.path.join(run, "videos", f"task{TASK:02d}_ep*.mp4")))
    dst = os.path.join(run, "videos_blind")
    os.makedirs(dst, exist_ok=True)
    for f in src:
        rd = imageio.get_reader(f)
        fps = rd.get_meta_data().get("fps", 20)
        frames = []
        for fr in rd:
            fr = np.array(fr)
            fr[:BAND_H, KEEP_X:] = 0
            frames.append(fr)
        rd.close()
        out = os.path.join(dst, os.path.basename(f))
        imageio.mimwrite(out, frames, fps=fps, macro_block_size=1)
        print(f"[blind] {out} frames={len(frames)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["blind", "analyze"])
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--onsets")
    a = ap.parse_args()
    if a.mode == "blind":
        return blind(a.run)
    if not a.onsets:
        sys.exit("analyze needs --onsets (marked from the videos first)")
    E, onsets = load(a.run), read_onsets(a.onsets)
    res = {"rule": __doc__, "onsets": {str(k): v for k, v in sorted(onsets.items())}, "result": analyze(E, onsets)}
    out = os.path.join(a.run, "early_warning_t8.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for H, v in res["result"]["horizons"].items():
        print(f"{H} ({v['role']}): failures warned early {v['failures_warned_early']}, "
              f"median lead {v['lead_steps']['median']}, counts {v['counts']}, "
              f"successes with false alarm {v['successes_false_alarm']}")
    print(f"written {out}")
    plot(E, onsets, a.run)


if __name__ == "__main__":
    main()
