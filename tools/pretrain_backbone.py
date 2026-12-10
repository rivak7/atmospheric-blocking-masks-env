from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

if __package__:
    from .blocking_net import (
        LATITUDE,
        LONGITUDE,
        N_LATITUDE,
        N_LONGITUDE,
        VARIABLES,
        SurfaceToZ500,
        area_weighted_rmse,
        eddy_correlation,
        position_channels,
        resolve_device,
        save_checkpoint,
        standardize,
    )
else:
    from blocking_net import (
        LATITUDE,
        LONGITUDE,
        N_LATITUDE,
        N_LONGITUDE,
        VARIABLES,
        SurfaceToZ500,
        area_weighted_rmse,
        eddy_correlation,
        position_channels,
        resolve_device,
        save_checkpoint,
        standardize,
    )

GRAVITY = 9.80665
SURFACE_DIMS = ("valid_time", "latitude", "longitude")
PRESSURE_DIMS = ("valid_time", "pressure_level", "latitude", "longitude")


class TrainingError(Exception):
    pass


def fail(path: Path, message: str) -> None:
    raise TrainingError(f"{path}: {message}")


def check_grid(ds: xr.Dataset, path: Path) -> None:
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        fail(path, "missing 'latitude' or 'longitude' coordinate")

    lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds["longitude"].values, dtype=np.float64)
    if lat.shape != LATITUDE.shape or not np.allclose(lat, LATITUDE, atol=1e-6):
        fail(path, "latitude must be 37 values from 90.0 down to 0.0 in steps of 2.5")
    if lon.shape != LONGITUDE.shape or not np.allclose(lon, LONGITUDE, atol=1e-6):
        fail(path, "longitude must be 144 values from 0.0 up to 357.5 in steps of 2.5")


def read_times(ds: xr.Dataset, path: Path) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(pd.to_datetime(ds["valid_time"].values))
    if times.hasnans:
        fail(path, "'valid_time' contains missing values")
    if not times.is_monotonic_increasing:
        fail(path, "'valid_time' is not in increasing order")
    if times.has_duplicates:
        fail(path, "'valid_time' contains duplicate entries")
    if not np.array_equal(times.values, times.normalize().values):
        fail(path, "'valid_time' entries are not all at 00:00")
    return times


def load_surface(path: Path):
    try:
        with xr.open_dataset(path) as ds:
            if set(ds.data_vars) != set(VARIABLES):
                fail(
                    path,
                    f"expected data variables {sorted(VARIABLES)}, "
                    f"found {sorted(ds.data_vars)}",
                )
            for name in VARIABLES:
                data = ds[name]
                if data.dtype != np.float32:
                    fail(path, f"'{name}' has dtype {data.dtype}, expected float32")
                if data.dims != SURFACE_DIMS:
                    fail(
                        path,
                        f"'{name}' has dimensions {data.dims}, "
                        f"expected {SURFACE_DIMS}",
                    )
            check_grid(ds, path)
            times = read_times(ds, path)
            fields = np.stack(
                [np.asarray(ds[name].values, dtype=np.float32) for name in VARIABLES],
                axis=1,
            )
    except TrainingError:
        raise
    except Exception as exc:
        raise TrainingError(f"{path}: could not read input: {exc!r}") from exc
    return times, fields


def load_pressure(path: Path):
    try:
        with xr.open_dataset(path) as ds:
            if set(ds.data_vars) != {"z"}:
                fail(path, f"expected data variable ['z'], found {sorted(ds.data_vars)}")
            z = ds["z"]
            if z.dtype != np.float32:
                fail(path, f"'z' has dtype {z.dtype}, expected float32")
            if z.dims != PRESSURE_DIMS:
                fail(
                    path,
                    f"'z' has dimensions {z.dims}, expected {PRESSURE_DIMS}",
                )
            if "pressure_level" not in ds.coords:
                fail(path, "missing 'pressure_level' coordinate")
            levels = np.asarray(ds["pressure_level"].values, dtype=np.float64)
            if levels.shape != (1,) or not np.isclose(levels[0], 500.0):
                fail(path, "pressure_level must contain the single value 500")
            check_grid(ds, path)
            times = read_times(ds, path)
            z500 = np.asarray(z.values, dtype=np.float32)[:, 0] / np.float32(GRAVITY)
    except TrainingError:
        raise
    except Exception as exc:
        raise TrainingError(f"{path}: could not read input: {exc!r}") from exc
    return times, z500


def load_kind(paths, loader):
    all_times = []
    all_data = []
    seen: dict[pd.Timestamp, Path] = {}
    for path in sorted(Path(item) for item in paths):
        if not path.is_file():
            raise TrainingError(f"{path}: not a file")
        times, data = loader(path)
        for ts in times:
            stamp = pd.Timestamp(ts)
            if stamp in seen:
                raise TrainingError(
                    f"{path}: date {stamp.date()} also appears in {seen[stamp]}"
                )
            seen[stamp] = path
        all_times.append(times)
        all_data.append(data)

    times = pd.DatetimeIndex(
        np.concatenate([item.values for item in all_times])
    )
    data = np.concatenate(all_data, axis=0)
    order = np.argsort(times.values, kind="stable")
    return times[order], data[order]


def parse_range(values, name: str):
    try:
        start = pd.Timestamp(values[0])
        end = pd.Timestamp(values[1])
    except Exception as exc:
        raise TrainingError(f"{name}: invalid date range {values!r}: {exc!r}") from exc
    if start > end:
        raise TrainingError(
            f"{name}: start {start.date()} is after end {end.date()}"
        )
    return start, end


def surface_batch(surface_std: np.ndarray, device) -> torch.Tensor:
    fields = torch.from_numpy(np.ascontiguousarray(surface_std)).to(device)
    pos = position_channels(device=device, dtype=fields.dtype)
    return torch.cat((fields, pos.unsqueeze(0).expand(len(fields), -1, -1, -1)), dim=1)


def predict(model, surface_std: np.ndarray, device, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(surface_std), batch_size):
            stop = min(start + batch_size, len(surface_std))
            outputs.append(model(surface_batch(surface_std[start:stop], device)).cpu())
    if not outputs:
        return np.empty((0, N_LATITUDE, N_LONGITUDE), dtype=np.float32)
    return torch.cat(outputs, dim=0)[:, 0].numpy()


def mean_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.sum(weights * (pred - target) ** 2) / pred.shape[0]


def score_range(
    model,
    surface_std: np.ndarray,
    truth_m: np.ndarray,
    climatology: np.ndarray,
    device,
    batch_size: int,
    z_mean: float,
    z_std: float,
) -> dict:
    if len(truth_m) == 0:
        return {
            "dates": 0,
            "rmse": None,
            "rmse_north": None,
            "clim_rmse": None,
            "eddy_correlation": None,
        }

    predicted = predict(model, surface_std, device, batch_size) * z_std + z_mean
    north = np.broadcast_to(
        (np.asarray(LATITUDE) >= 37.5)[:, None], (N_LATITUDE, N_LONGITUDE)
    )
    return {
        "dates": int(len(truth_m)),
        "rmse": area_weighted_rmse(predicted, truth_m, LATITUDE),
        "rmse_north": area_weighted_rmse(predicted, truth_m, LATITUDE, north),
        "clim_rmse": area_weighted_rmse(
            np.broadcast_to(climatology, truth_m.shape), truth_m, LATITUDE
        ),
        "eddy_correlation": eddy_correlation(predicted, truth_m, LATITUDE),
    }


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def run(args) -> int:
    started = time.time()

    out_path = Path(args.out)
    report_path = Path(args.report)
    if not args.overwrite:
        for target in (out_path, report_path):
            if target.exists():
                raise TrainingError(
                    f"{target}: already exists (use --overwrite to replace it)"
                )

    if args.epochs < 1:
        raise TrainingError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise TrainingError("--batch-size must be at least 1")
    if args.width < 1:
        raise TrainingError("--width must be at least 1")
    if args.blocks < 0:
        raise TrainingError("--blocks must not be negative")
    if args.max_train_days is not None and args.max_train_days < 1:
        raise TrainingError("--max-train-days must be at least 1")

    val_start, val_end = parse_range(args.val_range, "--val-range")
    exclude_ranges = [
        parse_range(values, "--exclude-range") for values in args.exclude_range
    ]

    for start, end in exclude_ranges:
        if max(start, val_start) <= min(end, val_end):
            raise TrainingError(
                "a date is in both --val-range and an --exclude-range "
                f"({start.date()} to {end.date()})"
            )

    sfc_times, sfc = load_kind(args.sfc, load_surface)
    plev_times, z500 = load_kind(args.plev, load_pressure)

    plev_position = {pd.Timestamp(ts): index for index, ts in enumerate(plev_times)}
    common = [pd.Timestamp(ts) for ts in sfc_times if pd.Timestamp(ts) in plev_position]
    dates = pd.DatetimeIndex(common)
    sfc_position = {pd.Timestamp(ts): index for index, ts in enumerate(sfc_times)}
    sfc = sfc[[sfc_position[ts] for ts in dates]]
    z500 = z500[[plev_position[ts] for ts in dates]]

    val_mask = (dates >= val_start) & (dates <= val_end)
    excluded_masks = [
        (dates >= start) & (dates <= end) for start, end in exclude_ranges
    ]
    excluded_any = np.zeros(len(dates), dtype=bool)
    for mask in excluded_masks:
        excluded_any |= mask
    train_mask = ~(val_mask | excluded_any)

    available_train_index = np.flatnonzero(train_mask)
    train_index = available_train_index
    if args.max_train_days is not None:
        train_index = train_index[: args.max_train_days]
    if len(train_index) == 0:
        raise TrainingError("no training dates remain after applying the ranges")

    train_surface = sfc[train_index]
    train_z = z500[train_index]

    sfc_mean = train_surface.mean(axis=(0, 2, 3), dtype=np.float64)
    sfc_std = train_surface.std(axis=(0, 2, 3), dtype=np.float64)
    z_mean = float(train_z.mean(dtype=np.float64))
    z_std = float(train_z.std(dtype=np.float64))
    if not np.all(np.isfinite(sfc_mean)) or not np.all(np.isfinite(sfc_std)):
        raise TrainingError("surface statistics are not finite")
    if not np.isfinite(z_mean) or not np.isfinite(z_std):
        raise TrainingError("Z500 statistics are not finite")
    if np.any(sfc_std <= 0) or z_std <= 0:
        raise TrainingError("training data has zero standard deviation")

    norm = {
        "mean": {
            **{name: float(value) for name, value in zip(VARIABLES, sfc_mean)},
            "z500": z_mean,
        },
        "std": {
            **{name: float(value) for name, value in zip(VARIABLES, sfc_std)},
            "z500": z_std,
        },
    }

    val_index = np.flatnonzero(val_mask)
    excluded_indices = [np.flatnonzero(mask) for mask in excluded_masks]

    train_surface_std = standardize(train_surface, sfc_mean, sfc_std).astype(np.float32)
    train_z_std = ((train_z - z_mean) / z_std).astype(np.float32)
    val_surface_std = standardize(sfc[val_index], sfc_mean, sfc_std).astype(np.float32)
    val_z_m = z500[val_index]
    excluded_surface_std = [
        standardize(sfc[index], sfc_mean, sfc_std).astype(np.float32)
        for index in excluded_indices
    ]
    excluded_z_m = [z500[index] for index in excluded_indices]

    climatology = train_z.mean(axis=0, dtype=np.float64)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)

    model = SurfaceToZ500(width=args.width, blocks=args.blocks).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.0001
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)

    lat = torch.as_tensor(LATITUDE, dtype=torch.float32, device=device)
    cell_weights = torch.cos(torch.deg2rad(lat)).view(1, 1, -1, 1)
    cell_weights = cell_weights.expand(1, 1, N_LATITUDE, N_LONGITUDE)
    cell_weights = cell_weights / cell_weights.sum()

    print(
        f"dates total={len(dates)} "
        f"training={len(available_train_index)} (used={len(train_index)}) "
        f"validation={len(val_index)} "
        f"excluded={[len(index) for index in excluded_indices]}"
    )

    best_rmse = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_index), generator=generator).numpy()
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch_index = order[start : start + args.batch_size]
            inputs = surface_batch(train_surface_std[batch_index], device)
            targets = torch.from_numpy(
                np.ascontiguousarray(train_z_std[batch_index])
            ).to(device)
            targets = targets.unsqueeze(1)

            optimizer.zero_grad(set_to_none=True)
            predicted = model(inputs)
            loss = mean_loss(predicted, targets, cell_weights)
            if not torch.isfinite(loss):
                raise TrainingError(
                    f"training loss became non-finite at epoch {epoch}"
                )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_index)

        train_loss = total_loss / len(order)
        val_predicted = (
            predict(model, val_surface_std, device, args.batch_size) * z_std + z_mean
        )
        val_rmse = area_weighted_rmse(val_predicted, val_z_m, LATITUDE)
        if not np.isfinite(val_rmse):
            raise TrainingError(
                f"validation error became non-finite at epoch {epoch}"
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_rmse": float(val_rmse),
            }
        )
        print(f"epoch {epoch} train_loss={train_loss:.6f} val_rmse={val_rmse:.6f}")

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise TrainingError("no epoch produced a finite validation error")
    model.load_state_dict(best_state)
    model.eval()

    scores = {
        "validation": score_range(
            model,
            val_surface_std,
            val_z_m,
            climatology,
            device,
            args.batch_size,
            z_mean,
            z_std,
        ),
        "excluded": [
            {
                "start": str(start.date()),
                "end": str(end.date()),
                **score_range(
                    model,
                    surface_std,
                    truth_m,
                    climatology,
                    device,
                    args.batch_size,
                    z_mean,
                    z_std,
                ),
            }
            for (start, end), surface_std, truth_m in zip(
                exclude_ranges, excluded_surface_std, excluded_z_m
            )
        ],
    }

    config = {
        "width": args.width,
        "blocks": args.blocks,
        "variables": list(VARIABLES),
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": 0.0001,
            "seed": args.seed,
            "max_train_days": args.max_train_days,
            "val_range": [str(val_start.date()), str(val_end.date())],
            "exclude_ranges": [
                [str(start.date()), str(end.date())]
                for start, end in exclude_ranges
            ],
            "training_dates": int(len(train_index)),
            "best_epoch": best_epoch,
            "best_val_rmse": float(best_rmse),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, model, norm, config)

    report = {
        "training_dates": int(len(train_index)),
        "available_training_dates": int(len(available_train_index)),
        "best_epoch": best_epoch,
        "epochs": history,
        "scores": scores,
        "arguments": jsonable(vars(args)),
        "device": str(device),
        "seconds": float(time.time() - started),
        "torch_version": torch.__version__,
    }
    with report_path.open("w") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print("range dates rmse rmse_north clim_rmse eddy_correlation")
    validation = scores["validation"]
    print(
        f"validation {validation['dates']} {validation['rmse']:.4f} "
        f"{validation['rmse_north']:.4f} {validation['clim_rmse']:.4f} "
        f"{validation['eddy_correlation']:.4f}"
    )
    for item in scores["excluded"]:
        print(
            f"{item['start']}..{item['end']} {item['dates']} {item['rmse']:.4f} "
            f"{item['rmse_north']:.4f} {item['clim_rmse']:.4f} "
            f"{item['eddy_correlation']:.4f}"
        )

    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sfc", required=True, nargs="+", type=Path)
    parser.add_argument("--plev", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--val-range", required=True, nargs=2)
    parser.add_argument("--exclude-range", action="append", nargs=2, default=[])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-days", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        return run(args)
    except TrainingError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
