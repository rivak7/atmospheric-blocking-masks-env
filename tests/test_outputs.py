"""Standalone verifier for atmospheric-blocking-masks.

Reporting contract (harbor reads these from /logs/verifier/):
  reward.txt          scalar reward, single line — REQUIRED
  reward.json         FLAT numeric map only, e.g. {"reward": 0.83}. Harbor parses
                      this file AS the rewards dict; nested/string values break
                      the run with a ValidationError.
  ctrf.json           CTRF test report (summary + per-case outcomes)
  reward-details.json free-form diagnostics — put anything rich here
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd
import xarray as xr

PRED_DIR = Path("/app/output")
LOG_DIR = Path("/logs/verifier")
TRUTH_DIR = Path("/tests/data")
TEST_WINTERS = ["2018-2019", "2019-2020", "2020-2021"]
CUTOFFS = np.round(np.arange(0.02, 0.62, 0.02), 2)
FILE_TIMEOUT_S = 180

CASES: list[dict] = []
_RUN_START = time.time()


def _utcnow(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _add_case(name: str, ok: bool, detail: str, duration_ms: float) -> None:
    CASES.append(
        {
            "name": name,
            "status": "passed" if ok else "failed",
            "duration_ms": round(duration_ms, 3),
            "detail": detail,
        }
    )


def case(name: str, fn) -> None:
    """Run one named check; fn() returns truthy for pass. Never raises."""
    t0 = time.time()
    try:
        ok, detail = bool(fn()), ""
    except Exception as exc:  # noqa: BLE001 — a crashing check is a failing check
        ok, detail = False, repr(exc)
    _add_case(name, ok, detail, (time.time() - t0) * 1000.0)


def write_reports(reward: float, details: dict) -> float:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "reward.txt").write_text(f"{reward:.4f}\n")
    # flat mapping only — harbor parses this file as the rewards dict itself
    (LOG_DIR / "reward.json").write_text(json.dumps({"reward": reward}) + "\n")
    summary = {
        "tests": len(CASES),
        "passed": sum(1 for c in CASES if c["status"] == "passed"),
        "failed": sum(1 for c in CASES if c["status"] == "failed"),
        "skipped": 0,
        "other": 0,
        "start": _utcnow(_RUN_START),
        "stop": _utcnow(time.time()),
    }
    (LOG_DIR / "ctrf.json").write_text(
        json.dumps(
            {
                "results": {
                    "tool": {"name": "standalone-verifier"},
                    "summary": summary,
                    "tests": [
                        {
                            "name": c["name"],
                            "status": c["status"],
                            "duration": c["duration_ms"],
                        }
                        for c in CASES
                    ],
                }
            },
            indent=2,
        )
        + "\n"
    )
    payload = dict(details)
    payload.update(
        {
            "cases": CASES,
            "started_at": _utcnow(_RUN_START),
            "finished_at": _utcnow(time.time()),
        }
    )
    (LOG_DIR / "reward-details.json").write_text(json.dumps(payload, indent=2) + "\n")
    return reward


def _child_load(path_str: str, queue, exp_lat, exp_lon, exp_dates) -> None:
    try:
        path = Path(path_str)
        if not path.is_file():
            queue.put(("error", f"missing file: {path}"))
            return
        with xr.open_dataset(path) as ds:
            if "mask" not in ds.variables:
                queue.put(
                    ("error", f"variable 'mask' not found; got {sorted(ds.data_vars)}")
                )
                return
            da = ds["mask"]
            if set(da.dims) != {"time", "latitude", "longitude"}:
                queue.put(("error", f"wrong dims: {tuple(da.dims)}"))
                return
            da = da.transpose("time", "latitude", "longitude")
            if "latitude" not in da.coords or "longitude" not in da.coords:
                queue.put(("error", "missing latitude/longitude coordinates"))
                return
            lat = np.asarray(da["latitude"].values, dtype=np.float64)
            lon = np.asarray(da["longitude"].values, dtype=np.float64)
            exp_lat = np.asarray(exp_lat, dtype=np.float64)
            exp_lon = np.asarray(exp_lon, dtype=np.float64)
            if lat.shape != exp_lat.shape or not np.allclose(lat, exp_lat, atol=1e-3):
                queue.put(("error", "latitude values do not match the truth grid"))
                return
            if lon.shape != exp_lon.shape or not np.allclose(lon, exp_lon, atol=1e-3):
                queue.put(("error", "longitude values do not match the truth grid"))
                return
            try:
                got_time = pd.DatetimeIndex(
                    pd.to_datetime(da["time"].values)
                ).normalize()
            except Exception as exc:  # noqa: BLE001
                queue.put(("error", f"unreadable time coordinate: {exc!r}"))
                return
            exp_time = pd.DatetimeIndex(exp_dates).normalize()
            if len(got_time) != len(exp_time) or not np.array_equal(
                got_time.values, exp_time.values
            ):
                queue.put(
                    (
                        "error",
                        f"wrong days: got {len(got_time)}, expected {len(exp_time)}",
                    )
                )
                return
            values = np.asarray(da.values)
            if not np.all(np.isfinite(values)):
                queue.put(("error", "mask contains non-finite values"))
                return
            if not np.all((values == 0) | (values == 1)):
                queue.put(("error", "mask contains values other than 0 and 1"))
                return
            queue.put(("ok", values.astype(np.uint8)))
    except Exception as exc:  # noqa: BLE001
        queue.put(("error", repr(exc)))


def load_prediction(
    pred_dir: Path, winter: str, exp_lat, exp_lon, exp_dates
) -> tuple[np.ndarray | None, str | None]:
    name = f"format_{winter}"
    filename = f"{winter}.nc"
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(
        target=_child_load,
        args=(str(Path(pred_dir) / filename), queue, exp_lat, exp_lon, exp_dates),
    )
    t0 = time.time()
    process.start()
    deadline = t0 + FILE_TIMEOUT_S
    result = None
    while time.time() < deadline:
        try:
            result = queue.get(timeout=0.5)
            break
        except Empty:
            if not process.is_alive():
                try:
                    result = queue.get(timeout=0.5)
                except Empty:
                    pass
                break
    process.join(5)
    if process.is_alive():
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
    duration = (time.time() - t0) * 1000.0
    if result is None:
        if process.exitcode not in (0, None):
            detail = f"child exited with code {process.exitcode}"
        elif time.time() >= deadline:
            detail = f"timed out after {FILE_TIMEOUT_S}s"
        else:
            detail = "child produced no result"
        _add_case(name, False, detail, duration)
        queue.close()
        queue.join_thread()
        return None, detail
    queue.close()
    queue.join_thread()
    status, payload = result
    if status == "ok":
        _add_case(name, True, "", duration)
        return payload, None
    _add_case(name, False, str(payload), duration)
    return None, str(payload)


def _read_truth_file(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{path}: could not read truth file: {exc!r}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path}: expected a JSON object at the top level")

    for key in ("winter", "latitude", "longitude", "dates", "runs"):
        if key not in payload:
            raise RuntimeError(f"{path}: missing key '{key}'")
    for key in ("latitude", "longitude", "dates", "runs"):
        if not isinstance(payload[key], list):
            raise RuntimeError(f"{path}: key '{key}' must be a list")

    try:
        lat = np.asarray(payload["latitude"], dtype=np.float64)
        lon = np.asarray(payload["longitude"], dtype=np.float64)
        dates = pd.DatetimeIndex(
            pd.to_datetime(payload["dates"], format="%Y-%m-%d")
        ).normalize()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"{path}: unreadable latitude, longitude or dates: {exc!r}"
        ) from exc
    if lat.ndim != 1 or lon.ndim != 1:
        raise RuntimeError(f"{path}: latitude and longitude must be one-dimensional")

    runs = payload["runs"]
    if len(runs) != len(dates):
        raise RuntimeError(
            f"{path}: runs has {len(runs)} entries but dates has {len(dates)}"
        )

    nlat = lat.shape[0]
    nlon = lon.shape[0]
    values = np.zeros((len(dates), nlat, nlon), dtype=np.uint8)
    for day_index, day_runs in enumerate(runs):
        if not isinstance(day_runs, list):
            raise RuntimeError(f"{path}: runs[{day_index}] must be a list")
        for run in day_runs:
            if not isinstance(run, list) or len(run) != 3:
                raise RuntimeError(
                    f"{path}: runs[{day_index}] entry must be "
                    "[latitude index, longitude index, length]"
                )
            i, j, length = run
            if not (
                isinstance(i, int) and isinstance(j, int) and isinstance(length, int)
            ):
                raise RuntimeError(
                    f"{path}: runs[{day_index}] run values must be whole numbers"
                )
            if not 0 <= i < nlat:
                raise RuntimeError(
                    f"{path}: runs[{day_index}] latitude index {i} is outside the grid"
                )
            if not 0 <= j < nlon:
                raise RuntimeError(
                    f"{path}: runs[{day_index}] longitude index {j} is outside the grid"
                )
            if length < 1 or j + length > nlon:
                raise RuntimeError(
                    f"{path}: runs[{day_index}] run of {length} cells at longitude "
                    f"index {j} falls outside the grid"
                )
            values[day_index, i, j : j + length] = 1

    return {
        "values": values,
        "latitude": lat,
        "longitude": lon,
        "dates": dates,
    }


def load_truth(truth_dir: Path):
    masks_dir = Path(truth_dir) / "masks"
    test_truth = {}
    labeled_truth = {}
    for path in sorted(masks_dir.glob("mask_*.json")):
        try:
            winter = json.loads(path.read_text())["winter"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"{path}: could not read truth file: {exc!r}") from exc
        if not isinstance(winter, str):
            raise RuntimeError(f"{path}: key 'winter' must be a string")
        if path.name != f"mask_{winter}.json":
            raise RuntimeError(
                f"{path}: 'winter' key {winter!r} does not match the file name; "
                f"the file must be named mask_{winter}.json"
            )
        record = _read_truth_file(path)
        if winter in TEST_WINTERS:
            test_truth[winter] = record
        else:
            labeled_truth[winter] = record

    missing = [winter for winter in TEST_WINTERS if winter not in test_truth]
    if missing:
        raise RuntimeError(f"missing test truth masks for: {', '.join(missing)}")
    return test_truth, labeled_truth


def day_index(ts) -> int:
    month = int(ts.month)
    day = int(ts.day)
    if month == 12:
        return day - 1
    if month == 1:
        return 30 + day
    if month == 2:
        return 61 + min(day, 28)
    raise ValueError(f"date outside Dec-Feb: {ts}")


def _counts(pred: np.ndarray, truth: np.ndarray, lat: np.ndarray):
    w = np.cos(np.deg2rad(lat))[None, :, None]
    p = pred.astype(np.float64)
    t = truth.astype(np.float64)
    tp = float(np.sum(w * p * t))
    fp = float(np.sum(w * p * (1.0 - t)))
    fn = float(np.sum(w * (1.0 - p) * t))
    return tp, fp, fn


def _f1(tp: float, fp: float, fn: float) -> float:
    denom = 2.0 * tp + fp + fn
    return 0.0 if denom == 0 else 2.0 * tp / denom


def main(argv: list[str] | None = None) -> None:
    global LOG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=PRED_DIR)
    parser.add_argument("--truth", type=Path, default=TRUTH_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    args = parser.parse_args(argv)
    pred_dir = Path(args.pred)
    truth_dir = Path(args.truth)
    LOG_DIR = Path(args.log_dir)

    F1_REF = float(json.load(open(Path(__file__).resolve().parent / "reference.json"))["f1_ref"])

    test_truth, labeled_truth = load_truth(truth_dir)
    labeled_winters = sorted(labeled_truth)
    if not labeled_winters:
        raise RuntimeError(f"no labeled truth masks found under {truth_dir}")

    base_details = {
        "truth_dir": str(truth_dir),
        "labeled_winters": labeled_winters,
        "test_winters": TEST_WINTERS,
        "F1_REF": F1_REF,
    }

    pred = {}
    errors = []
    for winter in TEST_WINTERS:
        record = test_truth[winter]
        arr, err = load_prediction(
            pred_dir,
            winter,
            record["latitude"],
            record["longitude"],
            record["dates"].values,
        )
        if arr is None:
            errors.append(f"{winter}: {err}")
        else:
            pred[winter] = arr

    if errors:
        details = {
            "f1": None,
            "f1_clim": None,
            "cutoff": None,
            "per_winter_f1": {},
            "errors": errors,
        }
        details.update(base_details)
        reward = write_reports(0.0, details)
        print(f"F1=None F1_clim=None reward={reward:.4f}")
        return

    tp = fp = fn = 0.0
    per_winter = {}
    for winter in TEST_WINTERS:
        record = test_truth[winter]
        a, b, c = _counts(pred[winter], record["values"], record["latitude"])
        per_winter[winter] = _f1(a, b, c)
        tp += a
        fp += b
        fn += c
    f1 = _f1(tp, fp, fn)

    base_record = labeled_truth[labeled_winters[0]]
    nlat, nlon = len(base_record["latitude"]), len(base_record["longitude"])
    freq_sum = np.zeros((90, nlat, nlon), dtype=np.float64)
    freq_cnt = np.zeros(90, dtype=np.float64)
    lab_truth = []
    lab_idx = []
    for winter in labeled_winters:
        record = labeled_truth[winter]
        arr = record["values"].astype(np.float64)
        idx = np.array([day_index(ts) for ts in record["dates"]], dtype=np.int64)
        np.add.at(freq_sum, idx, arr)
        freq_cnt += np.bincount(idx, minlength=90)
        lab_truth.append(arr)
        lab_idx.append(idx)
    freq = freq_sum / np.maximum(freq_cnt, 1.0)[:, None, None]

    lab_freq = np.concatenate([freq[idx] for idx in lab_idx], axis=0)
    lab_truth_arr = np.concatenate(lab_truth, axis=0)

    best_cutoff = float(CUTOFFS[0])
    best_f1 = -1.0
    for c in CUTOFFS:
        a, b, d = _counts(
            (lab_freq >= c).astype(np.uint8),
            lab_truth_arr,
            base_record["latitude"],
        )
        score = _f1(a, b, d)
        if score > best_f1:
            best_f1 = score
            best_cutoff = float(c)

    test_freq = []
    test_truth_arr = []
    for winter in TEST_WINTERS:
        record = test_truth[winter]
        idx = np.array([day_index(ts) for ts in record["dates"]], dtype=np.int64)
        test_freq.append(freq[idx])
        test_truth_arr.append(record["values"])
    test_freq_arr = np.concatenate(test_freq, axis=0)
    test_truth_pooled = np.concatenate(test_truth_arr, axis=0)
    a, b, d = _counts(
        (test_freq_arr >= best_cutoff).astype(np.uint8),
        test_truth_pooled,
        test_truth[TEST_WINTERS[0]]["latitude"],
    )
    f1_clim = _f1(a, b, d)

    if F1_REF <= f1_clim:
        raise RuntimeError(
            f"reference F1 ({F1_REF}) is not above the climatology baseline ({f1_clim})"
        )

    reward = round(float(np.clip((f1 - f1_clim) / (F1_REF - f1_clim), 0.0, 1.0)), 4)

    _add_case(
        "score_above_climatology",
        f1 > f1_clim,
        f"F1={f1:.6f} F1_clim={f1_clim:.6f}",
        0.0,
    )

    details = {
        "f1": f1,
        "f1_clim": f1_clim,
        "cutoff": best_cutoff,
        "per_winter_f1": per_winter,
        "errors": errors,
    }
    details.update(base_details)
    write_reports(reward, details)
    print(f"F1={f1:.6f} F1_clim={f1_clim:.6f} reward={reward:.4f}")


if __name__ == "__main__":
    main()
