from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


class ConversionError(Exception):
    pass


def winter_name(year: int) -> str:
    return f"{year}-{year + 1}"


def winter_dates(year: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(f"{year}-12-01")
    end = pd.Timestamp(f"{year + 1}-03-01") - pd.Timedelta(days=1)
    return pd.date_range(start, end, freq="D")


def window_dates(year: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(f"{year}-11-01")
    end = pd.Timestamp(f"{year + 1}-03-05")
    return pd.date_range(start, end, freq="D")


def expected_lat() -> np.ndarray:
    return np.arange(90.0, -2.5, -2.5, dtype=np.float64)


def expected_lon() -> np.ndarray:
    return np.arange(-180.0, 180.0, 2.5, dtype=np.float64)


def fail(path: Path, message: str) -> None:
    raise ConversionError(f"{path}: {message}")


def validate_input(ds: xr.Dataset, path: Path) -> pd.DatetimeIndex:
    if len(ds.data_vars) != 1:
        fail(path, f"expected exactly one data variable, found {sorted(ds.data_vars)}")
    if "Structs" not in ds.data_vars:
        fail(path, f"data variable 'Structs' not found; got {sorted(ds.data_vars)}")

    structs = ds["Structs"]
    if structs.dtype != np.float32:
        fail(path, f"'Structs' has dtype {structs.dtype}, expected float32")
    if structs.dims != ("time", "lat", "lon"):
        fail(path, f"'Structs' has dimensions {structs.dims}, expected ('time', 'lat', 'lon')")

    if "lat" not in ds.coords or "lon" not in ds.coords:
        fail(path, "missing 'lat' or 'lon' coordinate")
    if ds["lat"].dims != ("lat",):
        fail(path, f"'lat' has dimensions {ds['lat'].dims}, expected ('lat',)")
    if ds["lon"].dims != ("lon",):
        fail(path, f"'lon' has dimensions {ds['lon'].dims}, expected ('lon',)")

    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    if lat.shape != (37,) or not np.allclose(lat, expected_lat(), atol=1e-6):
        fail(path, "latitude must be 37 values from 90.0 down to 0.0 in steps of 2.5")
    if lon.shape != (144,) or not np.allclose(lon, expected_lon(), atol=1e-6):
        fail(path, "longitude must be 144 values from -180.0 up to 177.5 in steps of 2.5")

    if "description" not in ds.attrs:
        fail(path, "missing global attribute 'description'")
    description = ds.attrs["description"]
    if not isinstance(description, str) or not description.strip():
        fail(path, "global attribute 'description' must be a non-empty string")

    times = pd.DatetimeIndex(pd.to_datetime(ds["time"].values))
    if times.hasnans:
        fail(path, "'time' contains missing values")
    if not times.is_monotonic_increasing:
        fail(path, "'time' is not in increasing order")
    if times.has_duplicates:
        fail(path, "'time' contains duplicate entries")
    if not np.array_equal(times.values, times.normalize().values):
        fail(path, "'time' entries are not all at 00:00")

    values = np.asarray(structs.values)
    if not np.all(np.isfinite(values)):
        fail(path, "'Structs' contains missing or non-finite values")

    return times


def load_file(path: Path):
    try:
        with xr.open_dataset(path) as ds:
            times = validate_input(ds, path)
            structs = np.asarray(ds["Structs"].values)
            lat_in = np.asarray(ds["lat"].values, dtype=np.float32)
            lon_in = np.asarray(ds["lon"].values, dtype=np.float64)
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError(f"{path}: could not read input: {exc!r}") from exc

    lon_out = np.mod(lon_in, 360.0).astype(np.float32)
    order = np.argsort(lon_out, kind="stable")
    lon_out = lon_out[order]
    lon_in_f32 = lon_in.astype(np.float32)
    return times, structs, lat_in, lon_in_f32, lon_out, order


def convert_winter(
    path: Path,
    times: pd.DatetimeIndex,
    structs: np.ndarray,
    lat_in: np.ndarray,
    lon_in: np.ndarray,
    lon_out: np.ndarray,
    order: np.ndarray,
    year: int,
):
    dates = winter_dates(year)
    time_position = {ts: i for i, ts in enumerate(times)}
    missing = [ts for ts in dates if ts not in time_position]
    if missing:
        fail(path, f"{winter_name(year)} is missing day {missing[0].date()}")

    row_index = np.array([time_position[ts] for ts in dates], dtype=np.int64)
    selected = structs[row_index]
    selected_times = times[row_index]
    if not np.array_equal(selected_times.values, dates.values):
        fail(path, f"{winter_name(year)} does not contain exactly the expected days")

    mask_before = (selected != 0).astype(np.uint8)
    mask = np.ascontiguousarray(mask_before[:, :, order])

    if mask.dtype != np.uint8:
        fail(path, f"{winter_name(year)} converted mask is not uint8")
    if not np.all((mask == 0) | (mask == 1)):
        fail(path, f"{winter_name(year)} converted mask contains values other than 0 and 1")

    input_ones = np.count_nonzero(selected, axis=(1, 2))
    output_ones = mask.sum(axis=(1, 2))
    if not np.array_equal(input_ones, output_ones):
        fail(path, f"{winter_name(year)} daily nonzero counts do not match the input")

    target_lon = np.where(lon_out < 180.0, lon_out, lon_out - 360.0)
    for j, target in enumerate(target_lon):
        matches = np.where(np.isclose(lon_in, target, atol=1e-4))[0]
        if len(matches) != 1:
            fail(path, f"{winter_name(year)} cannot locate input longitude {target}")
        source = matches[0]
        if not np.array_equal(mask[:, :, j], mask_before[:, :, source]):
            fail(path, f"{winter_name(year)} longitude conversion is wrong at {lon_out[j]}")

    return dates, lat_in, lon_out, mask


def write_output(path: Path, dates: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray, mask: np.ndarray) -> None:
    ds = xr.Dataset(
        {"mask": (("time", "latitude", "longitude"), mask)},
        coords={
            "time": dates.values,
            "latitude": lat.astype(np.float32),
            "longitude": lon.astype(np.float32),
        },
    )
    ds["latitude"].attrs = {"units": "degrees_north"}
    ds["longitude"].attrs = {"units": "degrees_east"}
    ds.attrs = {}
    ds["mask"].attrs = {}
    encoding = {
        "mask": {"zlib": True, "complevel": 4, "dtype": "uint8"},
        "time": {"units": "days since 1900-01-01"},
    }
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable-out", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    stable_out = args.stable_out
    out_dir = args.out

    if not stable_out.is_dir():
        print(f"{stable_out}: not a directory", file=sys.stderr)
        return 1

    paths = sorted(
        path
        for path in stable_out.iterdir()
        if path.is_file() and fnmatch.fnmatch(path.name, "03-CatalogueMasks_*_NH.nc")
    )
    if not paths:
        print(f"{stable_out}: no 03-CatalogueMasks_*_NH.nc files found", file=sys.stderr)
        return 1

    eligible: dict[int, tuple[Path, pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]] = {}
    missing_by_winter: dict[int, tuple[Path, pd.Timestamp]] = {}
    excluded: list[int] = []

    try:
        for path in paths:
            times, structs, lat_in, lon_in, lon_out, order = load_file(path)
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

                result = convert_winter(
                    path,
                    times,
                    structs,
                    lat_in,
                    lon_in,
                    lon_out,
                    order,
                    year,
                )
                dates, lat, lon, mask = result

                if year in eligible:
                    old_path, _, _, _, old_mask = eligible[year]
                    if not np.array_equal(old_mask, mask):
                        raise ConversionError(
                            f"winter {winter_name(year)} differs between "
                            f"{old_path} and {path}"
                        )
                    continue

                eligible[year] = (path, dates, lat, lon, mask)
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
        if written_years:
            out_dir.mkdir(parents=True, exist_ok=True)
        for year in written_years:
            _, dates, lat, lon, mask = eligible[year]
            write_output(
                out_dir / f"{winter_name(year)}.nc",
                dates,
                lat,
                lon,
                mask,
            )
    except Exception as exc:
        print(f"{out_dir}: failed to write output: {exc!r}", file=sys.stderr)
        return 1

    for year in written_years:
        _, dates, _, _, mask = eligible[year]
        print(
            f"{winter_name(year)}.nc days={len(dates)} ones={int(mask.sum())}"
        )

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
