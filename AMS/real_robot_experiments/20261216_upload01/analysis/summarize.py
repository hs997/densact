"""Recompute descriptive statistics of ground_008. Standard library only, no ROS."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "runs/ground_guard_008"
POLICY = ROOT / "runs/ground_policy_008"
MOCAP = ROOT / "runs/mocap_delay_20261216_171452"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rate(samples):
    span = float(samples[-1]["monotonic_time"]) - float(samples[0]["monotonic_time"])
    return (len(samples) - 1) / span


def reference(x, path):
    u = min(1.0, max(0.0, (x - path["start_x"]) / path["length_m"]))
    dy = path["end_y"] - path["start_y"]
    y = path["start_y"] + dy * (10*u**3 - 15*u**4 + 6*u**5)
    slope = dy * 30 * u**2 * (1 - u)**2 / path["length_m"]
    return u, y, math.atan(slope)


def errors(row, path):
    u, y, heading = reference(float(row["x"]), path)
    angle = float(row["yaw"]) - heading
    return u, float(row["y"]) - y, math.atan2(math.sin(angle), math.cos(angle))


def rms(values):
    return math.sqrt(sum(x*x for x in values) / len(values))


def local_time(row):
    return datetime.fromtimestamp(float(row["wall_time"]), timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def summarize():
    session = read_json(GUARD / "session.json")
    policy_session = read_json(POLICY / "session.json")
    cfg = read_json(ROOT / "config/tx2_car.json")
    model = session["model"]
    pair = {"config": cfg, "model": model}
    identity = "ams_clean_" + hashlib.sha256(json.dumps(pair, sort_keys=True, allow_nan=False).encode()).hexdigest()
    for record in (session, policy_session):
        if record["config"] != cfg or record["model"] != model or record["runtime_identity"] != identity:
            raise ValueError("Session config, model or runtime identity mismatch")
    guard = rows(GUARD / "samples.csv")
    policy = rows(POLICY / "samples.csv")
    candidate = [r for r in policy if r["mode"] == "CANDIDATE_ONLY"]
    run = [r for r in guard if (r["mode"], r["reason"]) == ("ARMED", "running")]
    stop = next(r for r in guard if r["mode"] == "STOPPED")
    end = read_json(GUARD / "result.json")
    path = model["profile"]["path"]
    u, lateral, heading = zip(*(errors(r, path) for r in run))
    hw = cfg["hardware"]
    if hw["command_mode"] != "speed_yaw_rate":
        raise ValueError("Unexpected chassis convention")
    discrepancy = [abs(float(r["angular_z"]) - hw["steering_sign"] * float(r["speed"]) *
                       math.tan(float(r["steering"])) / hw["wheelbase_m"]) for r in run]
    delay = read_json(MOCAP / "summary.json")
    poses = rows(MOCAP / "pose_intervals.csv")
    intervals = [float(r["receive_dt_ms"]) for r in poses if r["receive_dt_ms"]]
    if len(poses) != delay["message_count"] or len({r["header_stamp_s"] for r in poses}) != delay["unique_header_stamps"]:
        raise ValueError("Pose count mismatch")
    if max(intervals) != delay["receive_dt"]["max_ms"] or sum(t > 60 for t in intervals) != delay["receive_dt"]["gt_60ms"]:
        raise ValueError("Pose interval summary mismatch")
    return {
        "run": "ground_008",
        "ros": session["ros"],
        "attack": cfg["attack"],
        "runtime_identity": identity,
        "actor_weights_sha256_from_session": model["weights_sha256"],
        "config": "config/tx2_car.json",
        "policy": {
            "rows": len(policy), "candidate_count": len(candidate),
            "waiting_rows": sum(r["mode"] == "WAITING" for r in policy),
            "observation_dimensions": sorted({len(json.loads(r["observation"])) for r in candidate}),
            "candidate_rate_hz_first_to_last": rate(candidate),
            "candidate_speed_range_mps": [op(float(r["speed"]) for r in candidate) for op in (min, max)]
        },
        "guard": {
            "execute": session["execute"], "rows": len(guard),
            "counts_by_mode_reason": dict(Counter(r["mode"] + "/" + r["reason"] for r in guard)),
            "first_stop_utc_plus_8": local_time(stop),
            "final_reason": end["final_guard_reason"], "single_vehicle_completed": end["single_vehicle_completed"],
            "max_path_progress_including_post_stop": max(reference(float(r["x"]), path)[0] for r in guard if r["x"])
        },
        "guard_running_rows_only": {
            "rows": len(run), "unique_source_stamps": len({r["source_stamp"] for r in run}),
            "first_utc_plus_8": local_time(run[0]), "last_utc_plus_8": local_time(run[-1]),
            "span_s": float(run[-1]["monotonic_time"]) - float(run[0]["monotonic_time"]),
            "rate_hz_first_to_last": rate(run),
            "limited_rows": sum(r["limited"] == "True" for r in run),
            "max_command_speed_mps": max(float(r["speed"]) for r in run),
            "max_abs_angular_z_command_rad_s": max(abs(float(r["angular_z"])) for r in run),
            "max_abs_yaw_rate_formula_residual_rad_s": max(discrepancy),
            "first_model_xy_m": [float(run[0][k]) for k in ("x","y")],
            "last_model_xy_m": [float(run[-1][k]) for k in ("x","y")],
            "max_path_progress": max(u),
            "lateral_rmse_m": rms(lateral), "heading_rmse_rad": rms(heading),
            "max_abs_lateral_error_m": max(map(abs, lateral)),
            "max_abs_heading_error_rad": max(map(abs, heading))
        },
        "completion_thresholds_from_session": model["profile"]["completion"],
        "separate_mocap_trial": {
            "message_count": len(poses), "recorded_span_s": delay["recorded_span_s"],
            "avg_rate_hz": delay["avg_rate_hz"], "max_receive_interval_ms": max(intervals),
            "receive_intervals_over_60ms": sum(t > 60 for t in intervals),
            "local_age_median_ms": delay["local_age"]["median_ms"],
            "simulated_50hz_ticks": delay["simulated_50hz_ticks"],
            "simulated_50hz_new_stamps": delay["simulated_50hz_new_stamps"],
            "simulated_50hz_new_stamp_rate_hz": delay["simulated_50hz_new_stamp_rate_hz"]
        }
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
