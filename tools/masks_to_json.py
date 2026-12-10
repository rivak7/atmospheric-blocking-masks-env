from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


class ConversionError(Exception):
    pass


def fail(path: Path, message: str) -> None:
    raise ConversionError(f"{path}: {message}")


def load_mask(path: Path):
    try:
        with xr.open_dataset(path) as ds:
            if "mask" not in ds.variables:
                fail(path, f"variable 'mask' not found; got {sorted(ds.data_vars)}")
            da = ds["mask"]
            if da.dtype != np.uint8:
                fail(path, f"'mask' has dtype {da.dtype}, expected uint8")
            if da.dims != ("time", "latitude", "longitude"):
                fail(
                    path,
                    f"'mask' has dimensions {tuple(da.dims)}, expected "
                    "('time', 'latitude', 'longitude')",
                )
            if "latitude" not in da.coords or "longitude" not in da.coords:
                fail(path, "missing 'latitude' or 'longitude' coordinate")
            da = da.transpose("time", "latitude", "longitude")
            values = np.asarray(da.values)
            if not np.all((values == 0) | (values == 1)):
                fail(path, "'mask' contains values other than 0 and 1")
            lat = np.asarray(da["latitude"].values, dtype=np.float64)
            lon = np.asarray(da["longitude"].values, dtype=np.float64)
            times = pd.DatetimeIndex(pd.to_datetime(da["time"].values)).normalize()
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"{path}: could not read input: {exc!r}") from exc

    if not times.is_monotonic_increasing:
        fail(path, "'time' is not in increasing order")
    if times.has_duplicates:
        fail(path, "'time' contains duplicate entries")
    if not np.array_equal(times.values, times.normalize().values):
        fail(path, "'time' entries are not all at 00:00")
    return times, lat, lon, values


def day_runs(mask_day: np.ndarray) -> list[list[int]]:
    runs = []
    for lat_index in range(mask_day.shape[0]):
        row = np.flatnonzero(mask_day[lat_index])
        if row.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(row) != 1)
        starts = np.concatenate(([row[0]], row[breaks + 1]))
        ends = np.concatenate((row[breaks], [row[-1]]))
        for start, end in zip(starts, ends):
            runs.append([lat_index, int(start), int(end - start + 1)])
    return runs


def rebuild(runs: list[list[list[int]]], values: np.ndarray) -> np.ndarray:
    rebuilt = np.zeros_like(values, dtype=np.uint8)
    for day_index, day in enumerate(runs):
        for lat_index, lon_start, length in day:
            rebuilt[day_index, lat_index, lon_start : lon_start + length] = 1
    return rebuilt


def render_json(winter: str, lat: np.ndarray, lon: np.ndarray, dates: pd.DatetimeIndex, runs: list[list[list[int]]]) -> str:
    compact = (",", ":")
    lines = [
        "{",
        f'"winter": {json.dumps(winter)},',
        f'"latitude": {json.dumps([float(v) for v in lat], separators=compact)},',
        f'"longitude": {json.dumps([float(v) for v in lon], separators=compact)},',
        f'"dates": {json.dumps([ts.strftime("%Y-%m-%d") for ts in dates], separators=compact)},',
        '"runs": [',
    ]
    lines.append(",\n".join(json.dumps(day, separators=compact) for day in runs))
    lines.append("]\n}\n")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--winters", required=True, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    masks_dir = args.masks
    out_dir = args.out

    if not masks_dir.is_dir():
        print(f"{masks_dir}: not a directory", file=sys.stderr)
        return 1

    converted: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, list]] = {}
    try:
        for winter in args.winters:
            source = masks_dir / f"{winter}.nc"
            if not source.is_file():
                fail(source, "input mask file not found")
            times, lat, lon, values = load_mask(source)
            runs = [day_runs(values[day]) for day in range(values.shape[0])]
            if not np.array_equal(rebuild(runs, values), values):
                fail(source, "rebuilt mask differs from the input mask")
            converted[winter] = (times, lat, lon, values, runs)
    except ConversionError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    for winter in args.winters:
        target = out_dir / f"mask_{winter}.json"
        if target.exists() and not args.overwrite:
            print(
                f"{target}: already exists (use --overwrite to replace it)",
                file=sys.stderr,
            )
            return 1

    try:
        if converted:
            out_dir.mkdir(parents=True, exist_ok=True)
        for winter in args.winters:
            times, lat, lon, values, runs = converted[winter]
            target = out_dir / f"mask_{winter}.json"
            target.write_text(render_json(winter, lat, lon, times, runs))
            json.loads(target.read_text())
    except Exception as exc:
        print(f"{out_dir}: failed to write output: {exc!r}", file=sys.stderr)
        return 1

    for winter in args.winters:
        times, _, _, values, _ = converted[winter]
        print(f"{winter}.json days={len(times)} blocked={int(values.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
