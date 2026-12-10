from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

VARIABLES = ("msl", "t2m", "u10", "v10")
ATTRIBUTES = {
    "msl": ("Pa", "Mean sea level pressure"),
    "t2m": ("K", "2 metre temperature"),
    "u10": ("m s**-1", "10 metre U wind component"),
    "v10": ("m s**-1", "10 metre V wind component"),
}
RANGES = {
    "msl": (85000.0, 110000.0),
    "t2m": (180.0, 340.0),
    "u10": (-60.0, 60.0),
    "v10": (-60.0, 60.0),
}


class ConversionError(Exception):
    pass


def winter_name(year: int) -> str:
    return f"{year}-{year + 1}"


def window_dates(year: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(f"{year}-11-16")
    end = pd.Timestamp(f"{year + 1}-03-05")
    return pd.date_range(start, end, freq="D")


def expected_lat() -> np.ndarray:
    return np.arange(90.0, -2.5, -2.5, dtype=np.float64)


def expected_lon() -> np.ndarray:
    return np.arange(0.0, 360.0, 2.5, dtype=np.float64)


def fail(path: Path, message: str) -> None:
    raise ConversionError(f"{path}: {message}")


def validate_input(ds: xr.Dataset, path: Path) -> pd.DatetimeIndex:
    if set(ds.data_vars) != set(VARIABLES):
        fail(path, f"expected data variables {sorted(VARIABLES)}, found {sorted(ds.data_vars)}")

    for name in VARIABLES:
        data = ds[name]
        if data.dtype != np.float32:
            fail(path, f"'{name}' has dtype {data.dtype}, expected float32")
        if data.dims != ("valid_time", "latitude", "longitude"):
            fail(
                path,
                f"'{name}' has dimensions {data.dims}, "
                "expected ('valid_time', 'latitude', 'longitude')",
            )

    if "valid_time" not in ds.coords:
        fail(path, "missing 'valid_time' coordinate")
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        fail(path, "missing 'latitude' or 'longitude' coordinate")
    if "number" not in ds.coords or "expver" not in ds.coords:
        fail(path, "missing 'number' or 'expver' coordinate")
    if ds["valid_time"].dims != ("valid_time",):
        fail(path, f"'valid_time' has dimensions {ds['valid_time'].dims}, expected ('valid_time',)")
    if ds["latitude"].dims != ("latitude",):
        fail(path, f"'latitude' has dimensions {ds['latitude'].dims}, expected ('latitude',)")
    if ds["longitude"].dims != ("longitude",):
        fail(path, f"'longitude' has dimensions {ds['longitude'].dims}, expected ('longitude',)")

    lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds["longitude"].values, dtype=np.float64)
    if lat.shape != (37,) or not np.allclose(lat, expected_lat(), atol=1e-6):
        fail(path, "latitude must be 37 values from 90.0 down to 0.0 in steps of 2.5")
    if lon.shape != (144,) or not np.allclose(lon, expected_lon(), atol=1e-6):
        fail(path, "longitude must be 144 values from 0.0 up to 357.5 in steps of 2.5")

    times = pd.DatetimeIndex(pd.to_datetime(ds["valid_time"].values))
    if times.hasnans:
        fail(path, "'valid_time' contains missing values")
    if not times.is_monotonic_increasing:
        fail(path, "'valid_time' is not in increasing order")
    if times.has_duplicates:
        fail(path, "'valid_time' contains duplicate entries")
    if not np.array_equal(times.values, times.normalize().values):
        fail(path, "'valid_time' entries are not all at 00:00")
    if not set(int(month) for month in times.month) <= {1, 2, 3, 11, 12}:
        fail(path, "'valid_time' contains months other than January, February, March, November and December")

    return times


def load_file(path: Path):
    try:
        with xr.open_dataset(path) as ds:
            times = validate_input(ds, path)
            fields = {name: np.asarray(ds[name].values) for name in VARIABLES}
            lat_in = np.asarray(ds["latitude"].values, dtype=np.float32)
            lon_in = np.asarray(ds["longitude"].values, dtype=np.float32)
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"{path}: could not read input: {exc!r}") from exc

    return times, fields, lat_in, lon_in


def extract_winter(
    path: Path,
    times: pd.DatetimeIndex,
    fields: dict[str, np.ndarray],
    year: int,
):
    dates = window_dates(year)
    time_position = {ts: i for i, ts in enumerate(times)}
    missing = [ts for ts in dates if ts not in time_position]
    if missing:
        fail(path, f"{winter_name(year)} is missing day {missing[0].date()}")

    row_index = np.array([time_position[ts] for ts in dates], dtype=np.int64)
    selected_times = times[row_index]
    if not np.array_equal(selected_times.values, dates.values):
        fail(path, f"{winter_name(year)} does not contain exactly the expected days")

    selected = {}
    for name in VARIABLES:
        values = fields[name][row_index]
        if not np.array_equal(values, fields[name][row_index]):
            fail(path, f"{winter_name(year)} '{name}' does not match the input slice")
        if not np.all(np.isfinite(values)):
            fail(path, f"{winter_name(year)} '{name}' contains missing or non-finite values")
        low, high = RANGES[name]
        if np.any(values < low) or np.any(values > high):
            fail(
                path,
                f"{winter_name(year)} '{name}' has values outside the plausible "
                f"range [{low}, {high}]",
            )
        selected[name] = values

    return dates, selected


def write_output(
    path: Path,
    dates: pd.DatetimeIndex,
    lat: np.ndarray,
    lon: np.ndarray,
    fields: dict[str, np.ndarray],
) -> None:
    ds = xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), fields[name])
            for name in VARIABLES
        },
        coords={
            "time": dates.values,
            "latitude": lat.astype(np.float32),
            "longitude": lon.astype(np.float32),
        },
    )
    ds["latitude"].attrs = {"units": "degrees_north"}
    ds["longitude"].attrs = {"units": "degrees_east"}
    ds.attrs = {}
    for name in VARIABLES:
        units, long_name = ATTRIBUTES[name]
        ds[name].attrs = {"units": units, "long_name": long_name}

    encoding = {
        name: {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
            "_FillValue": None,
        }
        for name in VARIABLES
    }
    encoding["time"] = {"units": "days since 1900-01-01"}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfc", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    out_dir = args.out
    paths = sorted(args.sfc)

    eligible: dict[int, tuple[Path, pd.DatetimeIndex, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
    missing_by_winter: dict[int, tuple[Path, pd.Timestamp]] = {}
    excluded: list[int] = []

    try:
        for path in paths:
            times, fields, lat_in, lon_in = load_file(path)
            available = set(times)
            min_year = int(times.min().year)
            max_year = int(times.max().year)

            for year in range(min_year - 1, max_year + 1):
                if year == 2025:
                    if year not in excluded:
                        excluded.append(year)
                    continue

                window = window_dates(year)
                missing = next((ts for ts in window if ts not in available), None)
                if missing is not None:
                    missing_by_winter.setdefault(year, (path, missing))
                    continue

                dates, selected = extract_winter(path, times, fields, year)

                if year in eligible:
                    old_path, _, _, _, old_fields = eligible[year]
                    if any(
                        not np.array_equal(old_fields[name], selected[name])
                        for name in VARIABLES
                    ):
                        raise ConversionError(
                            f"winter {winter_name(year)} differs between "
                            f"{old_path} and {path}"
                        )
                    continue

                eligible[year] = (path, dates, lat_in, lon_in, selected)
    except ConversionError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    written_years = sorted(eligible)
    for year in written_years:
        target = out_dir / f"{winter_name(year)}.nc"
        if target.exists() and not args.overwrite:
            print(
                f"{target}: already exists (use --overwrite to replace it)",
                file=sys.stderr,
            )
            return 1

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        for year in written_years:
            _, dates, lat, lon, fields = eligible[year]
            write_output(
                out_dir / f"{winter_name(year)}.nc",
                dates,
                lat,
                lon,
                fields,
            )
    except Exception as exc:
        print(f"{out_dir}: failed to write output: {exc!r}", file=sys.stderr)
        return 1

    for year in written_years:
        _, dates, _, _, _ = eligible[year]
        print(f"{winter_name(year)}.nc days={len(dates)}")

    for year in sorted(missing_by_winter):
        if year in eligible:
            continue
        path, missing = missing_by_winter[year]
        print(
            f"skipped {winter_name(year)}: missing {missing.date()} in {path.name}"
        )

    for year in excluded:
        if year in eligible:
            continue
        print(f"excluded {winter_name(year)} by rule")

    print(f"files written: {len(written_years)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
