"""A.1.3b-A.1.5: lerobot-eval's own episode loop, plus semantic entropy (SE) at every step.

Version 2 (2026-10-09): the robot is driven by LeRobot's stock select_action.
Version 1 (a13b_own_loop_v1.py) executed plan 1 of the batched SE draw; that used up
the random numbers differently from stock, so its episodes could not be compared one
to one with lerobot-eval (A.1.3b: 26/30 vs the stock control's 28/30 on the same states).

What it does
------------
Runs lerobot-eval unchanged (same env, same init states, same pre/post-processing,
same success check). Inside PI05Policy.select_action, every env step:

  1. Robot: the stock select_action runs exactly as in lerobot-eval. When its queue is
     empty (every n_action_steps = 10 steps) it draws one plan (50 x 7) from the global
     random stream and queues its first 10 actions. Nothing else touches that stream,
     so with the same --seed the robot does what stock lerobot-eval would do.
  2. SE: N more plans are drawn for the same observation, from a private random
     generator (SE_SEED), so they never change the robot's random numbers.
     At a refill step the SE set is [the plan the robot just took] + N-1 private plans;
     at the other steps it is N private plans (the robot is still walking the
     plan from the last refill, drawn at an earlier state).
  3. Each plan is pose-integrated to an end pose for H = 10 and H = 50, the poses are
     clustered (eps), and SE is computed with the Miller-Madow correction.

So A.1.3b = "the run matches stock lerobot-eval", A.1.4 = the logged SE, and
A.1.5 = the sanity summary printed at the end (bounds, not all zero, not constant).

Usage (batch_size must be 1):
    python scripts/pi_0.5_fintuned/a13b_own_loop.py \
        --policy.path=lerobot/pi05_libero_finetuned_v044 --policy.n_action_steps=10 \
        --policy.device=cuda --env.type=libero --env.task=libero_spatial \
        --eval.n_episodes=10 --eval.batch_size=1 --seed=0 \
        --output_dir=/gpfs0/bgu-ashapiro/users/yaacubov/runs/pi05_a14_se100

--eval.n_episodes is per task: 10 -> 100 episodes over the 10 tasks, using init
states 0-9 of each task (the same ones A.1.2 used). Add --env.task_ids='[4,5]' to
run only some tasks.

Env vars:
    LIBERO_VARIANT classic (default) or pro_swap. Checked before any model is loaded: the BDDL and
                   init folders that libero_spatial resolves to must be hf-libero's own (classic) or
                   LIBERO-PRO's libero_spatial_swap (pro_swap, via LIBERO_CONFIG_PATH), else exit.
                   Add --check_libero_only to run only this check (no GPU).
    SE_N           plans per reading (default 10)
    SE_HORIZONS    comma list of H (default "10,50")
    SE_EPS         clustering radius (default 0.02)
    SE_EPS_BY_H    per-horizon radius, e.g. "10:0.01,50:0.03". Horizons not listed use SE_EPS. Unset = stock.
    INIT_STATE_OFFSET  first init state used by every task (default 0). Episode k uses init state
                   OFFSET + k. Use with a different --seed to add episodes that do not repeat earlier ones.
    SE_SEED        seed of the private SE generator (default 1234)
    SE_VIDEO       1 = save one mp4 per episode, videos/task{T}_ep{E}_{OK|FAIL}.mp4: agentview and
                   wrist side by side (upright, as the model sees them), with step and SE written on
                   every frame. Same tag as se_logs/, so a video matches its npz. Default 0.

Outputs in --output_dir:
    se_logs/task{T}_ep{E}.npz   per-step SE, cluster counts, eef pose, raw plans (float16),
                                executed actions; at refill steps plans[t, 0] is the executed plan
    a13b_summary.json           per-episode success and SE stats, plus A.1.5 checks
    videos/task{T}_ep{E}_{OK|FAIL}.mp4   only with SE_VIDEO=1
    eval_info.json              lerobot-eval's own metrics
Plans are saved raw, so EPS, the lambdas, H and the action scale can be recomputed offline.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lerobot.scripts.lerobot_eval as ev
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

# Two compiled shapes are used (stock batch 1, SE batch N). Keep them as two static graphs, as in
# stock lerobot-eval, instead of letting torch.compile recompile one shape-generic graph.
try:
    import torch._dynamo
    torch._dynamo.config.automatic_dynamic_shapes = False
except (ImportError, AttributeError):
    pass

N_SAMPLES = int(os.environ.get("SE_N", "10"))
HORIZONS = tuple(int(h) for h in os.environ.get("SE_HORIZONS", "10,50").split(","))
EPS = float(os.environ.get("SE_EPS", "0.02"))
EPS_BY_H = {H: EPS for H in HORIZONS}
for _kv in filter(None, os.environ.get("SE_EPS_BY_H", "").split(",")):
    _h, _e = _kv.split(":")
    assert int(_h) in EPS_BY_H, f"SE_EPS_BY_H names horizon {_h} not in SE_HORIZONS"
    EPS_BY_H[int(_h)] = float(_e)
INIT_STATE_OFFSET = int(os.environ.get("INIT_STATE_OFFSET", "0"))
SE_SEED = int(os.environ.get("SE_SEED", "1234"))
SE_VIDEO = os.environ.get("SE_VIDEO", "0") == "1"
VIDEO_FPS = 20  # LIBERO control frequency
LAMBDA_R = 0.1   # metres per radian of rotation distance
LAMBDA_G = 10.0  # gripper disagreement always splits a cluster
CLUSTER_SHUFFLE_SEED = 0
# Fallback action scale ([Likely] robosuite OSC_POSE defaults). Replaced at runtime
# by the controller's own output_max / input_max when they can be read.
POS_SCALE, ROT_SCALE = 0.05, 0.5


# ---------------- pose integration and SE (same maths as the ablation server) ----------------

def axisangle_to_mat(v):
    theta = np.linalg.norm(v)
    if theta < 1e-12:
        return np.eye(3)
    k = v / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def integrate_chunk(chunk, p0, R0, H):
    """End pose after the first H actions of one plan (env action units).
    Position: running sum. Orientation: composed on SO(3). Gripper: sign of the last value."""
    p, R = p0.copy(), R0.copy()
    for a in np.clip(chunk[:H], -1.0, 1.0):
        p = p + a[:3] * POS_SCALE
        R = axisangle_to_mat(a[3:6] * ROT_SCALE) @ R
    return p, R, float(np.sign(chunk[H - 1, 6]))


def pose_distance(A, B):
    pa, Ra, ga = A
    pb, Rb, gb = B
    cos = np.clip((np.trace(Ra @ Rb.T) - 1.0) / 2.0, -1.0, 1.0)
    return np.linalg.norm(pa - pb) + LAMBDA_R * np.arccos(cos) + LAMBDA_G * abs(ga - gb)


def semantic_entropy(poses, eps=None):
    """Greedy eps-clustering, then SE = -sum p ln p + (C - 1) / (2N) (Miller-Madow)."""
    eps = EPS if eps is None else eps
    n = len(poses)
    order = np.random.default_rng(CLUSTER_SHUFFLE_SEED).permutation(n)
    reps, labels = [], np.full(n, -1)
    for i in order:
        for c, r in enumerate(reps):
            if pose_distance(poses[i], poses[r]) <= eps:
                labels[i] = c
                break
        else:
            labels[i] = len(reps)
            reps.append(i)
    p = np.bincount(labels) / n
    C = len(reps)
    return float(-(p * np.log(p)).sum() + (C - 1) / (2 * n)), C


# ---------------- run state shared by the hooks ----------------

class _Run:
    postprocessor = None
    task_id = None
    episode_in_task = 0
    eef_pos = None
    eef_mat = None
    steps = []          # per-step dicts for the current episode
    episodes = []       # summary rows
    out_dir = None
    scale_source = "fallback"
    se_gen = None       # private generator for the SE plans' noise
    capture = False     # True while the stock select_action runs, to keep its full plan
    captured = None     # (1, 50, 7) plan the stock select_action just drew
    rng_restores = 0    # times an SE call moved the global RNG and it was put back
    libero_source = None  # variant and resolved BDDL / init folders, from _check_libero_source
    frame = None        # this step's camera images (raw renders), kept only with SE_VIDEO
    frames = []         # annotated video frames of the current episode


R = _Run()


def _repeat_batch(batch, n):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == 1:
            out[k] = v.repeat(n, *([1] * (v.ndim - 1)))
        elif isinstance(v, list) and len(v) == 1:
            out[k] = v * n
        else:
            out[k] = v
    return out


# ---------------- hooks ----------------

_orig_preprocess = ev.preprocess_observation


def _preprocess(observation):
    """Grab the end-effector pose of this step before LeRobot reformats the observation."""
    eef = observation["robot_state"]["eef"]
    R.eef_pos = np.asarray(eef["pos"], dtype=np.float64).reshape(-1, 3)[0]
    R.eef_mat = np.asarray(eef["mat"], dtype=np.float64).reshape(-1, 3, 3)[0]
    if SE_VIDEO:
        R.frame = [np.asarray(observation["pixels"][k])[0] for k in sorted(observation["pixels"])]
    return _orig_preprocess(observation)


def _video_frame(images, text):
    """Raw renders are upside down (LeRobot flips them for the model): flip, put side by side,
    scale x2 and write the text in a black band on top."""
    import cv2
    row = np.concatenate([np.ascontiguousarray(im[::-1, ::-1]) for im in images], axis=1)
    row = cv2.resize(row, (row.shape[1] * 2, row.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    band = np.zeros((28, row.shape[1], 3), dtype=np.uint8)
    cv2.putText(band, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([band, row], axis=0)


def _write_video(tag, success, frames):
    import imageio.v2 as imageio
    path = R.out_dir / "videos" / f"{tag}_{'OK' if success else 'FAIL'}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=VIDEO_FPS, macro_block_size=1)
    return path


_stock_predict_action_chunk = PI05Policy.predict_action_chunk
_stock_select_action = PI05Policy.select_action


def _predict_action_chunk(self, batch, **kwargs):
    # The checkpoint runs under torch.compile with CUDA graphs, which reuse their output buffers.
    # We call two graphs (stock plan, SE plans) in one step, so mark a new graph step before each
    # call and clone the output. Clone and mark change no values and no random numbers.
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()
    out = _stock_predict_action_chunk(self, batch, **kwargs).clone()
    if R.capture:
        R.captured = out
    return out


def _rng_states():
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    return cpu, cuda


def _draw_se_plans(self, batch):
    """N plans for this observation, from the private generator only. The global RNG (the one the
    robot's plans come from) is checked before and after, and put back if anything moved it."""
    cfg = self.config
    device = batch["observation.state"].device
    if R.se_gen is None:
        R.se_gen = torch.Generator(device=device)
        R.se_gen.manual_seed(SE_SEED)
    noise = torch.randn((N_SAMPLES, cfg.chunk_size, cfg.max_action_dim), generator=R.se_gen,
                        device=device, dtype=torch.float32)  # same N(0, 1) as LeRobot's sample_noise
    before = _rng_states()
    chunks = self.predict_action_chunk(_repeat_batch(batch, N_SAMPLES), noise=noise)  # (N, 50, 7)
    after = _rng_states()
    if not torch.equal(before[0], after[0]) or (before[1] is not None and not torch.equal(before[1], after[1])):
        torch.set_rng_state(before[0])
        if before[1] is not None:
            torch.cuda.set_rng_state(before[1])
        R.rng_restores += 1
    return chunks


@torch.no_grad()
def _select_action(self, batch):
    cfg = self.config
    assert not (cfg.use_visual_memory or cfg.use_proprioceptive_memory), "memory modes not supported"

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # 1. Robot: LeRobot's own select_action, unchanged. It draws a new plan only when its queue is empty.
    refilled = len(self._action_queue) == 0
    R.capture, R.captured = refilled, None
    try:
        action = _stock_select_action(self, batch)
    finally:
        R.capture = False

    # 2. SE plans for the same observation. At a refill step the plan the robot just took is plan 0.
    se_chunks = _draw_se_plans(self, batch)
    if refilled:
        assert R.captured is not None and R.captured.shape[0] == 1
        chunks = torch.cat([R.captured, se_chunks[: N_SAMPLES - 1]], dim=0)
    else:
        chunks = se_chunks
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    flat = chunks.reshape(-1, chunks.shape[-1])
    plans = R.postprocessor(flat).reshape(chunks.shape).float().cpu().numpy()  # env action units
    row = {"infer_s": infer_s, "refilled": refilled, "plans": plans.astype(np.float16),
           "action": R.postprocessor(action.clone()).float().cpu().numpy().reshape(-1),
           "eef_pos": R.eef_pos.copy(), "eef_mat": R.eef_mat.copy()}
    for H in HORIZONS:
        poses = [integrate_chunk(c, R.eef_pos, R.eef_mat, H) for c in plans]
        row[f"se_h{H}"], row[f"ncl_h{H}"] = semantic_entropy(poses, EPS_BY_H[H])
    R.steps.append(row)
    if SE_VIDEO:
        t = len(R.steps) - 1
        text = (f"task{R.task_id:02d} ep{R.episode_in_task:02d} step {t:3d}  "
                + "  ".join(f"SE_h{H}={row[f'se_h{H}']:.2f} C={row[f'ncl_h{H}']}" for H in HORIZONS))
        R.frames.append(_video_frame(R.frame, text))
    return action


_orig_run_one = ev.run_one


def _run_one(task_group, task_id, env, **kwargs):
    R.task_id, R.episode_in_task = task_id, 0
    if INIT_STATE_OFFSET:
        sub = env.envs[0]
        while not hasattr(sub, "init_state_id") and hasattr(sub, "env"):
            sub = sub.env
        sub.init_state_id = INIT_STATE_OFFSET
        print(f"[a13b] task {task_id}: init_state_id starts at {sub.init_state_id}", flush=True)
    return _orig_run_one(task_group, task_id, env, **kwargs)


def _read_action_scale(env):
    """Use the controller's real scale instead of the fallback, if it can be read."""
    global POS_SCALE, ROT_SCALE
    try:
        sub = env.envs[0]
        while not hasattr(sub, "_env") and hasattr(sub, "env"):
            sub = sub.env
        ctrl = sub._env.robots[0].controller
        out_max = np.asarray(ctrl.output_max, dtype=float).ravel()
        in_max = np.asarray(ctrl.input_max, dtype=float).ravel()
        scale = out_max / in_max
        POS_SCALE, ROT_SCALE = float(scale[0]), float(scale[3])
        R.scale_source = f"controller {type(ctrl).__name__}"
    except Exception as e:
        R.scale_source = f"fallback ({type(e).__name__})"


_orig_rollout = ev.rollout


def _rollout(env, policy, *args, **kwargs):
    assert env.num_envs == 1, "run with --eval.batch_size=1"
    R.postprocessor = kwargs["postprocessor"] if "postprocessor" in kwargs else args[3]
    if R.scale_source == "fallback":
        _read_action_scale(env)
    R.steps, R.frames = [], []
    t0 = time.perf_counter()
    data = _orig_rollout(env, policy, *args, **kwargs)
    success = bool(data["success"][0].any())
    _save_episode(success, time.perf_counter() - t0)
    R.episode_in_task += 1
    return data


def _save_episode(success, wall_s):
    steps = R.steps
    tag = f"task{R.task_id:02d}_ep{R.episode_in_task:02d}"
    arrays = {
        "success": np.array(success), "task_id": np.array(R.task_id),
        "episode_in_task": np.array(R.episode_in_task),
        "plans": np.stack([s["plans"] for s in steps]),           # (T, N, 50, 7)
        "eef_pos": np.stack([s["eef_pos"] for s in steps]),       # (T, 3)
        "eef_mat": np.stack([s["eef_mat"] for s in steps]),       # (T, 3, 3)
        "refilled": np.array([s["refilled"] for s in steps]),
        "actions": np.stack([s["action"] for s in steps]),        # (T, 7) executed, env units
        "infer_s": np.array([s["infer_s"] for s in steps]),
        "pos_scale": np.array(POS_SCALE), "rot_scale": np.array(ROT_SCALE), "eps": np.array(EPS),
        "init_state_offset": np.array(INIT_STATE_OFFSET),
    }
    row = {"task_id": R.task_id, "episode_in_task": R.episode_in_task, "success": success,
           "steps": len(steps), "wall_s": round(wall_s, 1),
           "infer_s_mean": round(float(arrays["infer_s"].mean()), 3)}
    for H in HORIZONS:
        se = np.array([s[f"se_h{H}"] for s in steps])
        ncl = np.array([s[f"ncl_h{H}"] for s in steps])
        arrays[f"se_h{H}"], arrays[f"ncl_h{H}"] = se, ncl
        if os.environ.get("SE_EPS_BY_H"):
            arrays[f"eps_h{H}"] = np.array(EPS_BY_H[H])
        row[f"se_h{H}"] = {"mean": round(float(se.mean()), 4), "max": round(float(se.max()), 4),
                           "frac_zero": round(float((se == 0).mean()), 3),
                           "clusters_max": int(ncl.max())}
    np.savez_compressed(R.out_dir / "se_logs" / f"{tag}.npz", **arrays)
    if SE_VIDEO and R.frames:
        row["video"] = str(_write_video(tag, success, R.frames).relative_to(R.out_dir))
        R.frames = []
    R.episodes.append(row)
    print(f"[a13b] {tag} success={success} steps={len(steps)} wall={wall_s:.0f}s "
          + " ".join(f"SE_h{H} mean={row[f'se_h{H}']['mean']} max={row[f'se_h{H}']['max']}" for H in HORIZONS),
          flush=True)
    _write_summary()


def _write_summary():
    eps = R.episodes
    bound = float(np.log(N_SAMPLES) + (N_SAMPLES - 1) / (2 * N_SAMPLES))
    checks = {}
    for H in HORIZONS:
        maxes = [e[f"se_h{H}"]["max"] for e in eps]
        means = [e[f"se_h{H}"]["mean"] for e in eps]
        checks[f"h{H}"] = {
            "within_bound": all(m <= bound + 1e-3 for m in maxes),  # summary values are rounded
            "not_all_zero": any(m > 0 for m in maxes),
            "not_constant": len(set(means)) > 1,
        }
    summary = {
        "n_episodes": len(eps),
        "success_rate": round(100.0 * sum(e["success"] for e in eps) / max(len(eps), 1), 1),
        "reference_A12": "98.0% (lerobot-eval, 100 episodes)",
        "design": "stock select_action drives the robot; SE plans use a private generator; "
                  "at refill steps plan 0 of the SE set is the executed plan",
        "rng_restores": R.rng_restores,
        "libero_source": R.libero_source,
        "settings": {"video": SE_VIDEO, "N": N_SAMPLES, "horizons": HORIZONS, "eps": EPS, "eps_by_h": EPS_BY_H, "init_state_offset": INIT_STATE_OFFSET, "se_seed": SE_SEED, "lambda_r": LAMBDA_R,
                     "lambda_g": LAMBDA_G, "pos_scale": POS_SCALE, "rot_scale": ROT_SCALE,
                     "scale_source": R.scale_source},
        "se_upper_bound": round(bound, 4),
        "A15_checks": checks,
        "episodes": eps,
    }
    (R.out_dir / "a13b_summary.json").write_text(json.dumps(summary, indent=2))


def _check_libero_source():
    """Stop unless libero_spatial resolves to the files LIBERO_VARIANT asks for (classic or PRO swap)."""
    import libero
    from libero.libero import get_libero_path
    assert "site-packages" in libero.__file__, f"libero is not hf-libero: {libero.__file__} (run under env -u PYTHONPATH)"
    variant = os.environ.get("LIBERO_VARIANT", "classic")
    suite = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--env.task=")), "libero_spatial")
    bddl = os.path.realpath(os.path.join(get_libero_path("bddl_files"), suite))
    init = os.path.realpath(os.path.join(get_libero_path("init_states"), suite))
    hf_root = os.path.realpath(os.path.dirname(libero.__file__))
    if variant == "classic":
        ok = bddl.startswith(hf_root) and init.startswith(hf_root)
    elif variant == "pro_swap":
        ok = bddl.endswith("bddl_files/libero_spatial_swap") and init.endswith("init_files/libero_spatial_swap")
    else:
        sys.exit(f"LIBERO_VARIANT must be classic or pro_swap, got {variant!r}")
    print(f"[a13b] LIBERO_VARIANT={variant} config={os.environ.get('LIBERO_CONFIG_PATH', '~/.libero')}\n"
          f"[a13b]   bddl -> {bddl}\n[a13b]   init -> {init}", flush=True)
    if not ok:
        sys.exit(f"[a13b] libero_spatial files do not match LIBERO_VARIANT={variant}; check LIBERO_CONFIG_PATH")
    R.libero_source = {"variant": variant, "bddl_dir": bddl, "init_dir": init}


_orig_eval_all = ev.eval_policy_all


def _no_video(*args, **kwargs):
    kwargs["max_episodes_rendered"] = 0
    kwargs["videos_dir"] = None
    return _orig_eval_all(*args, **kwargs)


ev.preprocess_observation = _preprocess
ev.run_one = _run_one
ev.rollout = _rollout
ev.eval_policy_all = _no_video
PI05Policy.predict_action_chunk = _predict_action_chunk
PI05Policy.select_action = _select_action

if __name__ == "__main__":
    _check_libero_source()
    if "--check_libero_only" in sys.argv:
        sys.exit(0)
    args = sys.argv[1:]
    bs = [a for a in args if a.startswith("--eval.batch_size=")]
    if not bs:
        sys.argv.append("--eval.batch_size=1")
    elif bs[-1].split("=", 1)[1] != "1":
        sys.exit("a13b_own_loop.py needs --eval.batch_size=1")
    out = [a.split("=", 1)[1] for a in args if a.startswith("--output_dir=")]
    if not out:
        sys.exit("pass --output_dir=...")
    R.out_dir = Path(out[-1]).expanduser()
    (R.out_dir / "se_logs").mkdir(parents=True, exist_ok=True)
    print(f"[a13b] v2 (stock robot) N={N_SAMPLES} H={HORIZONS} EPS={EPS} SE_SEED={SE_SEED} -> {R.out_dir}",
          flush=True)
    ev.main()
    s = json.loads((R.out_dir / "a13b_summary.json").read_text())
    print(f"[a13b] DONE: success {s['success_rate']}% over {s['n_episodes']} episodes "
          f"(A.1.2 reference 98.0%). A.1.5 checks: {s['A15_checks']}. "
          f"RNG restores: {s['rng_restores']}", flush=True)
