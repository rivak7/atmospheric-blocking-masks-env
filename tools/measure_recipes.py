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
from torch.nn import functional as F

try:
    from .blocking_net import (
        LATITUDE,
        LONGITUDE,
        N_LATITUDE,
        N_LONGITUDE,
        VARIABLES,
        SurfaceToMask,
        SurfaceToZ500,
        Z500ToMask,
        area_weighted_f1,
        area_weights,
        load_checkpoint,
        position_channels,
        resolve_device,
        standardize,
    )
    from .pretrain_backbone import load_kind, load_pressure
except ImportError:
    from blocking_net import (
        LATITUDE,
        LONGITUDE,
        N_LATITUDE,
        N_LONGITUDE,
        VARIABLES,
        SurfaceToMask,
        SurfaceToZ500,
        Z500ToMask,
        area_weighted_f1,
        area_weights,
        load_checkpoint,
        position_channels,
        resolve_device,
        standardize,
    )
    from pretrain_backbone import load_kind, load_pressure

RECIPES = ("scratch", "finetune", "frozen", "z500-input")
CUTOFFS = tuple(round(0.05 * step, 2) for step in range(1, 20))
SURFACE_DIMS = ("time", "latitude", "longitude")


class MeasureError(Exception):
    pass


def fail(path: Path, message: str) -> None:
    raise MeasureError(f"{path}: {message}")


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    return value


def check_grid(ds: xr.Dataset, path: Path) -> None:
    if "latitude" not in ds.coords or "longitude" not in ds.coords:
        fail(path, "missing 'latitude' or 'longitude' coordinate")
    lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds["longitude"].values, dtype=np.float64)
    if lat.shape != LATITUDE.shape or not np.allclose(lat, LATITUDE, atol=1e-6):
        fail(path, "latitude is not the task grid")
    if lon.shape != LONGITUDE.shape or not np.allclose(lon, LONGITUDE, atol=1e-6):
        fail(path, "longitude is not the task grid")


def read_times(ds: xr.Dataset, path: Path) -> pd.DatetimeIndex:
    try:
        times = pd.DatetimeIndex(pd.to_datetime(ds["time"].values))
    except Exception as exc:
        raise MeasureError(f"{path}: could not read 'time': {exc!r}") from exc
    if times.hasnans:
        fail(path, "'time' contains missing values")
    if not times.is_monotonic_increasing:
        fail(path, "'time' is not in increasing order")
    if times.has_duplicates:
        fail(path, "'time' contains duplicate entries")
    return times


def load_fields(path: Path, mean, std) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, np.ndarray]:
    if not path.is_file():
        fail(path, "not a file")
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
                        f"'{name}' has dimensions {data.dims}, expected {SURFACE_DIMS}",
                    )
            check_grid(ds, path)
            times = read_times(ds, path)
            raw = np.stack(
                [np.asarray(ds[name].values, dtype=np.float32) for name in VARIABLES],
                axis=1,
            )
            latitude = np.asarray(ds["latitude"].values, dtype=np.float32).copy()
            longitude = np.asarray(ds["longitude"].values, dtype=np.float32).copy()
    except MeasureError:
        raise
    except Exception as exc:
        raise MeasureError(f"{path}: could not read input: {exc!r}") from exc
    fields = standardize(raw, mean, std).astype(np.float32)
    if not np.all(np.isfinite(fields)):
        fail(path, "surface fields contain non-finite values")
    return fields, times, latitude, longitude


def load_masks(path: Path) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, np.ndarray]:
    if not path.is_file():
        fail(path, "not a file")
    try:
        with xr.open_dataset(path) as ds:
            if "mask" not in ds.variables:
                fail(path, f"'mask' not found; got {sorted(ds.data_vars)}")
            da = ds["mask"]
            if da.dtype != np.uint8:
                fail(path, f"'mask' has dtype {da.dtype}, expected uint8")
            if set(da.dims) != set(SURFACE_DIMS):
                fail(path, f"'mask' has dimensions {tuple(da.dims)}, expected {SURFACE_DIMS}")
            check_grid(ds, path)
            times = read_times(ds, path)
            mask = np.asarray(da.transpose(*SURFACE_DIMS).values, dtype=np.uint8)
            latitude = np.asarray(ds["latitude"].values, dtype=np.float32).copy()
            longitude = np.asarray(ds["longitude"].values, dtype=np.float32).copy()
    except MeasureError:
        raise
    except Exception as exc:
        raise MeasureError(f"{path}: could not read input: {exc!r}") from exc
    if not np.all((mask == 0) | (mask == 1)):
        fail(path, "'mask' contains values other than 0 and 1")
    return mask, times, latitude, longitude


class Winter:
    def __init__(self, year, fields, field_times, mask, mask_times, sample_indices, latitude, longitude):
        self.year = year
        self.name = f"{year}-{year + 1}"
        self.fields = fields
        self.field_times = field_times
        self.mask = mask
        self.mask_times = mask_times
        self.sample_indices = sample_indices
        self.latitude = latitude
        self.longitude = longitude
        self.backbone_z = None
        self.z500 = None

    def __len__(self) -> int:
        return len(self.mask_times)


def load_winter(year: int, fields_dir: Path, masks_dir: Path, mean, std) -> Winter:
    name = f"{year}-{year + 1}.nc"
    fields, field_times, latitude, longitude = load_fields(fields_dir / name, mean, std)
    mask, mask_times, mask_latitude, mask_longitude = load_masks(masks_dir / name)
    if not np.allclose(latitude, mask_latitude) or not np.allclose(longitude, mask_longitude):
        raise MeasureError(f"{masks_dir / name}: grid differs from {fields_dir / name}")

    field_position = {pd.Timestamp(ts): index for index, ts in enumerate(field_times)}
    rows = []
    for stamp in mask_times:
        days = [pd.Timestamp(stamp) + pd.Timedelta(days=lag) for lag in range(-3, 4)]
        indices = []
        for day in days:
            if day not in field_position:
                raise MeasureError(
                    f"{fields_dir / name}: missing field day {day.date()} "
                    f"needed for mask day {pd.Timestamp(stamp).date()}"
                )
            indices.append(field_position[day])
        rows.append(indices)
    sample_indices = np.asarray(rows, dtype=np.int64)
    return Winter(
        year,
        fields,
        field_times,
        mask,
        mask_times,
        sample_indices,
        latitude,
        longitude,
    )


def attach_z500(winters, paths, z_mean: float, z_std: float) -> None:
    times, z500 = load_kind(paths, load_pressure)
    position = {pd.Timestamp(ts): index for index, ts in enumerate(times)}
    z500 = np.asarray(z500, dtype=np.float32)
    for winter in winters:
        indices = []
        for stamp in winter.field_times:
            if pd.Timestamp(stamp) not in position:
                raise MeasureError(
                    f"Z500 is missing field day {pd.Timestamp(stamp).date()} "
                    f"for winter {winter.name}"
                )
            indices.append(position[pd.Timestamp(stamp)])
        selected = z500[np.asarray(indices, dtype=np.int64)]
        winter.z500 = ((selected - np.float32(z_mean)) / np.float32(z_std)).astype(np.float32)


def attach_backbone(winters, backbone, device, batch_size: int) -> None:
    backbone.eval()
    for winter in winters:
        outputs = []
        with torch.no_grad():
            for start in range(0, len(winter.field_times), batch_size):
                stop = min(start + batch_size, len(winter.field_times))
                fields = torch.from_numpy(
                    np.ascontiguousarray(winter.fields[start:stop])
                ).to(device)
                pos = position_channels(device=device, dtype=fields.dtype)
                inputs = torch.cat(
                    (fields, pos.unsqueeze(0).expand(len(fields), -1, -1, -1)), dim=1
                )
                outputs.append(backbone(inputs).squeeze(1).cpu().numpy().astype(np.float32))
        winter.backbone_z = np.concatenate(outputs, axis=0)


def flatten(winters):
    return [
        (winter, sample)
        for winter in winters
        for sample in range(len(winter))
    ]


def forward_logits(model, recipe: str, batch, device, shifts=None):
    if recipe in ("scratch", "finetune"):
        if shifts is None:
            surface = np.stack(
                [winter.fields[winter.sample_indices[sample]] for winter, sample in batch],
                axis=0,
            ).astype(np.float32)
        else:
            surface = np.stack(
                [
                    np.roll(
                        winter.fields[winter.sample_indices[sample]],
                        int(shift),
                        axis=-1,
                    )
                    for shift, (winter, sample) in zip(shifts, batch)
                ],
                axis=0,
            ).astype(np.float32)
        inputs = torch.from_numpy(np.ascontiguousarray(surface)).to(device)
        return model(inputs)

    pieces = []
    for index, (winter, sample) in enumerate(batch):
        indices = winter.sample_indices[sample]
        maps = winter.backbone_z if winter.backbone_z is not None else winter.z500
        values = maps[indices]
        if shifts is not None:
            values = np.roll(values, int(shifts[index]), axis=-1)
        pieces.append(np.ascontiguousarray(values))
    values = torch.from_numpy(np.stack(pieces, axis=0)).to(device)
    pos = position_channels(device=device, dtype=values.dtype)
    inputs = torch.cat((values, pos.unsqueeze(0).expand(len(values), -1, -1, -1)), dim=1)
    head = model.head if isinstance(model, SurfaceToMask) else model
    return head(inputs)


def shift_longitude(array, shifts):
    return np.stack(
        [np.roll(sample, int(shift), axis=-1) for sample, shift in zip(array, shifts)],
        axis=0,
    )


def target_batch(batch, device, shifts=None):
    raw = np.stack([winter.mask[sample] for winter, sample in batch], axis=0)
    if shifts is not None:
        raw = shift_longitude(raw, shifts)
    targets = raw.astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(targets)).to(device).unsqueeze(1)


def loss_weight_map(target, base_weights, pos_weight, shifts=None):
    blocked = torch.where(
        target > 0.5,
        torch.as_tensor(pos_weight, dtype=torch.float32, device=target.device),
        torch.as_tensor(1.0, dtype=torch.float32, device=target.device),
    )
    if shifts is None:
        return base_weights.expand_as(target) * blocked
    rolled = torch.cat(
        [torch.roll(base_weights, int(shift), dims=-1) for shift in shifts], dim=0
    )
    return rolled.expand_as(target) * blocked


def lon_cell_mask(lon_range):
    if lon_range is None:
        return None
    west, east = float(lon_range[0]), float(lon_range[1])
    if west > east:
        inside = (LONGITUDE >= west) | (LONGITUDE <= east)
    else:
        inside = (LONGITUDE >= west) & (LONGITUDE <= east)
    return np.broadcast_to(inside[None, :], (N_LATITUDE, N_LONGITUDE)).copy()


def lon_shift_self_test() -> None:
    rng = np.random.default_rng(0)
    target = (rng.random((N_LATITUDE, N_LONGITUDE)) > 0.8).astype(np.uint8)
    lon_mask = lon_cell_mask((270.0, 60.0)).astype(np.float32)
    cos_lat_map = (
        np.cos(np.deg2rad(LATITUDE)).reshape(N_LATITUDE, 1) * lon_mask
    ).astype(np.float32)
    pos_weight = 8.0
    shift = int(rng.integers(0, N_LONGITUDE))

    rolled_target = shift_longitude(np.asarray([target]), [shift])[0]
    expected_target = np.roll(target, shift, axis=-1)
    if not np.array_equal(rolled_target, expected_target):
        raise MeasureError(
            "longitude-shift self-test: rolled target differs from target roll"
        )

    base = torch.from_numpy(cos_lat_map).view(1, 1, N_LATITUDE, N_LONGITUDE)
    target_tensor = torch.from_numpy(target.astype(np.float32)).view(
        1, 1, N_LATITUDE, N_LONGITUDE
    )
    rolled_target_tensor = torch.from_numpy(rolled_target.astype(np.float32)).view(
        1, 1, N_LATITUDE, N_LONGITUDE
    )
    original_weights = loss_weight_map(target_tensor, base, pos_weight, None)
    rolled_weights = loss_weight_map(
        rolled_target_tensor, base, pos_weight, [shift]
    )
    expected_weights = torch.roll(original_weights, shift, dims=-1)
    if not torch.equal(rolled_weights, expected_weights):
        raise MeasureError(
            "longitude-shift self-test: rolled loss weights differ from weight roll"
        )
    if not torch.allclose(torch.sum(rolled_weights), torch.sum(original_weights)):
        raise MeasureError("longitude-shift self-test: loss weight sum changed")


def predict_winter(winter: Winter, model, recipe: str, device, batch_size: int) -> np.ndarray:
    if recipe in ("scratch", "finetune"):
        model.eval()
    else:
        head = model.head if isinstance(model, SurfaceToMask) else model
        head.eval()
    probabilities = np.empty(
        (len(winter), N_LATITUDE, N_LONGITUDE), dtype=np.float32
    )
    with torch.no_grad():
        for start in range(0, len(winter), batch_size):
            stop = min(start + batch_size, len(winter))
            batch = [(winter, sample) for sample in range(start, stop)]
            logits = forward_logits(model, recipe, batch, device)
            probabilities[start:stop] = (
                torch.sigmoid(logits[:, 0]).cpu().numpy().astype(np.float32)
            )
    return probabilities


def predict_group(winters, model, recipe: str, device, batch_size: int):
    return [predict_winter(w, model, recipe, device, batch_size) for w in winters]


def weighted_fraction(values) -> float:
    weights = area_weights(LATITUDE)
    array = np.asarray(values, dtype=np.float64)
    total = float(np.sum(np.broadcast_to(weights, array.shape)))
    if total == 0:
        return float("nan")
    return float(np.sum(weights * array) / total)


def band_mask(low: float, high: float) -> np.ndarray:
    band = (LATITUDE >= low) & (LATITUDE <= high)
    return np.broadcast_to(band[:, None], (N_LATITUDE, N_LONGITUDE)).copy()


def score_group(winters, probabilities, cutoff: float, lon_mask) -> dict:
    preds = [(p >= cutoff).astype(np.uint8) for p in probabilities]
    truths = [w.mask for w in winters]
    pooled_pred = np.concatenate(preds, axis=0)
    pooled_truth = np.concatenate(truths, axis=0)

    f1, precision, recall = area_weighted_f1(pooled_pred, pooled_truth, LATITUDE)
    per_winter = {
        winter.name: float(area_weighted_f1(pred, winter.mask, LATITUDE)[0])
        for winter, pred in zip(winters, preds)
    }
    bands = {
        "37.5-57.5": float(
            area_weighted_f1(pooled_pred, pooled_truth, LATITUDE, band_mask(37.5, 57.5))[0]
        ),
        "60.0-72.5": float(
            area_weighted_f1(pooled_pred, pooled_truth, LATITUDE, band_mask(60.0, 72.5))[0]
        ),
        "75.0-90.0": float(
            area_weighted_f1(pooled_pred, pooled_truth, LATITUDE, band_mask(75.0, 90.0))[0]
        ),
    }

    result = {
        "winters": [winter.name for winter in winters],
        "days": int(len(pooled_pred)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "per_winter_f1": per_winter,
        "latitude_bands": bands,
        "predicted_blocked_fraction": weighted_fraction(pooled_pred),
        "true_blocked_fraction": weighted_fraction(pooled_truth),
    }

    if lon_mask is not None:
        result["f1_inside_lon_range"] = float(
            area_weighted_f1(pooled_pred, pooled_truth, LATITUDE, lon_mask)[0]
        )
        result["f1_outside_lon_range"] = float(
            area_weighted_f1(pooled_pred, pooled_truth, LATITUDE, ~lon_mask)[0]
        )
    return result, preds


def states_equal(first, second) -> bool:
    return all(
        key in second
        and torch.equal(value.detach().cpu(), second[key].detach().cpu())
        for key, value in first.items()
    )


def validate_args(args) -> None:
    if args.recipe not in RECIPES:
        raise MeasureError(f"unknown recipe: {args.recipe}")
    if args.recipe == "z500-input" and not args.plev:
        raise MeasureError("--plev is required for the z500-input recipe")
    if args.recipe != "z500-input" and args.plev:
        raise MeasureError("--plev is only allowed for the z500-input recipe")
    if args.epochs < 1:
        raise MeasureError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise MeasureError("--batch-size must be at least 1")
    if args.head_width < 1:
        raise MeasureError("--head-width must be at least 1")
    if args.head_blocks < 0:
        raise MeasureError("--head-blocks must not be negative")
    if args.max_train_days is not None and args.max_train_days < 1:
        raise MeasureError("--max-train-days must be at least 1")
    if args.pos_weight < 0:
        raise MeasureError("--pos-weight must not be negative")

    groups = {
        "train": list(args.train_winters),
        "val": list(args.val_winters),
        "test": list(args.test_winters),
        "extra": list(args.extra_winters or []),
    }
    seen = {}
    for group, years in groups.items():
        for year in years:
            if year in seen:
                raise MeasureError(
                    f"winter {year} appears more than once "
                    f"({seen[year]} and {group})"
                )
            seen[year] = group


def run(args) -> int:
    started = time.time()
    validate_args(args)
    if args.lon_shift_augment:
        lon_shift_self_test()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise MeasureError(f"{out_path}: already exists (use --overwrite to replace it)")

    fields_dir = Path(args.fields)
    masks_dir = Path(args.masks)
    checkpoint_path = Path(args.checkpoint)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    backbone_loaded, norm, config = load_checkpoint(checkpoint_path, map_location="cpu")

    mean = np.asarray([norm["mean"][name] for name in VARIABLES], dtype=np.float64)
    std = np.asarray([norm["std"][name] for name in VARIABLES], dtype=np.float64)
    z_mean = float(norm["mean"]["z500"])
    z_std = float(norm["std"]["z500"])
    if z_std <= 0 or np.any(std <= 0):
        raise MeasureError(f"{checkpoint_path}: checkpoint has a non-positive standard deviation")

    train_years = list(args.train_winters)
    val_years = list(args.val_winters)
    test_years = list(args.test_winters)
    extra_years = list(args.extra_winters or [])
    all_years = train_years + val_years + test_years + extra_years

    winters = {}
    for year in all_years:
        winters[year] = load_winter(year, fields_dir, masks_dir, mean, std)
    all_winters = [winters[year] for year in all_years]

    if args.recipe == "z500-input":
        attach_z500(all_winters, args.plev, z_mean, z_std)

    if args.recipe == "scratch":
        backbone = SurfaceToZ500(
            width=int(config["width"]),
            blocks=int(config["blocks"]),
        )
    elif args.recipe in ("finetune", "frozen"):
        backbone = backbone_loaded
    else:
        backbone = None

    head = Z500ToMask(width=args.head_width, blocks=args.head_blocks)
    if backbone is None:
        model = head.to(device)
    else:
        model = SurfaceToMask(backbone, head).to(device)

    reference_backbone = None
    if args.recipe in ("finetune", "frozen"):
        reference_backbone = {
            name: value.detach().cpu().clone()
            for name, value in model.backbone.state_dict().items()
        }

    if args.recipe == "frozen":
        model.backbone.eval()
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        attach_backbone(all_winters, model.backbone, device, args.batch_size)

    if args.recipe in ("scratch", "finetune"):
        groups = [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": model.head.parameters(), "lr": args.lr},
        ]
    elif args.recipe == "frozen":
        groups = [{"params": model.head.parameters(), "lr": args.lr}]
    else:
        groups = [{"params": model.parameters(), "lr": args.lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0001)

    train_winters = [winters[year] for year in train_years]
    val_winters = [winters[year] for year in val_years]
    test_winters = [winters[year] for year in test_years]
    extra_winters = [winters[year] for year in extra_years]

    train_samples = flatten(train_winters)
    if args.max_train_days is not None:
        train_samples = train_samples[: args.max_train_days]
    if not train_samples:
        raise MeasureError("no training samples are available")

    cell_mask = lon_cell_mask(args.label_lon_range)
    cos_lat = torch.cos(
        torch.deg2rad(torch.as_tensor(LATITUDE, dtype=torch.float32, device=device))
    ).view(1, 1, N_LATITUDE, 1)
    if cell_mask is not None:
        mask_tensor = torch.as_tensor(
            cell_mask.astype(np.float32), dtype=torch.float32, device=device
        ).view(1, 1, N_LATITUDE, N_LONGITUDE)
        cos_lat = cos_lat * mask_tensor

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    shift_generator = None
    if args.lon_shift_augment:
        shift_generator = torch.Generator()
        shift_generator.manual_seed(args.seed)

    best_f1 = -1.0
    best_epoch = 0
    best_cutoff = CUTOFFS[0]
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        if args.recipe in ("scratch", "finetune"):
            model.train()
        else:
            train_head = model.head if isinstance(model, SurfaceToMask) else model
            train_head.train()

        order = torch.randperm(len(train_samples), generator=generator).tolist()
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = [train_samples[index] for index in order[start : start + args.batch_size]]
            shifts = None
            if shift_generator is not None:
                shifts = torch.randint(
                    0, N_LONGITUDE, (len(batch),), generator=shift_generator
                ).tolist()
            logits = forward_logits(model, args.recipe, batch, device, shifts)
            target = target_batch(batch, device, shifts)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            weights = loss_weight_map(target, cos_lat, args.pos_weight, shifts)
            loss = torch.sum(weights * bce) / torch.sum(weights)
            if not torch.isfinite(loss):
                raise MeasureError(f"training loss became non-finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)

        train_loss = total_loss / len(order)
        probabilities = predict_group(
            val_winters, model, args.recipe, device, args.batch_size
        )
        pooled_probabilities = np.concatenate(probabilities, axis=0)
        pooled_truth = np.concatenate([w.mask for w in val_winters], axis=0)

        epoch_f1 = -1.0
        epoch_cutoff = CUTOFFS[0]
        for cutoff in CUTOFFS:
            predicted = (pooled_probabilities >= cutoff).astype(np.uint8)
            score = area_weighted_f1(
                predicted, pooled_truth, LATITUDE, cell_mask
            )[0]
            if score > epoch_f1:
                epoch_f1 = float(score)
                epoch_cutoff = float(cutoff)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_f1": float(epoch_f1),
                "cutoff": float(epoch_cutoff),
            }
        )
        print(
            f"epoch {epoch} train_loss={train_loss:.6f} "
            f"val_f1={epoch_f1:.6f} cutoff={epoch_cutoff:.2f}"
        )

        if epoch_f1 > best_f1:
            best_f1 = float(epoch_f1)
            best_epoch = epoch
            best_cutoff = float(epoch_cutoff)
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise MeasureError("no epoch produced a finite validation F1")
    model.load_state_dict(best_state)

    backbone_check = None
    if args.recipe in ("finetune", "frozen"):
        unchanged = states_equal(reference_backbone, model.backbone.state_dict())
        backbone_check = unchanged
        print(f"check backbone_unchanged={unchanged}")
        if args.recipe == "frozen" and not unchanged:
            raise MeasureError("frozen recipe changed the backbone weights")
        if args.recipe == "finetune" and unchanged:
            raise MeasureError("finetune recipe did not change the backbone weights")

    test_probabilities = predict_group(
        test_winters, model, args.recipe, device, args.batch_size
    )
    test_scores, test_predictions = score_group(
        test_winters, test_probabilities, best_cutoff, cell_mask
    )

    extra_scores = None
    if extra_winters:
        extra_probabilities = predict_group(
            extra_winters, model, args.recipe, device, args.batch_size
        )
        extra_scores, _ = score_group(
            extra_winters, extra_probabilities, best_cutoff, cell_mask
        )

    if args.save_predictions:
        prediction_dir = Path(args.save_predictions)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        for winter, prediction in zip(test_winters, test_predictions):
            dataset = xr.Dataset(
                {
                    "mask": (
                        ("time", "latitude", "longitude"),
                        prediction.astype(np.uint8),
                    )
                },
                coords={
                    "time": winter.mask_times.values,
                    "latitude": winter.latitude,
                    "longitude": winter.longitude,
                },
            )
            dataset.to_netcdf(prediction_dir / f"{winter.name}.nc", engine="netcdf4")

    label_info = None
    if cell_mask is not None:
        label_info = {
            "west": float(args.label_lon_range[0]),
            "east": float(args.label_lon_range[1]),
            "n_longitudes_inside": int(np.sum(cell_mask[0])),
            "n_longitudes_outside": int(np.sum(~cell_mask[0])),
        }
        print(
            f"check label_longitudes_inside={label_info['n_longitudes_inside']} "
            f"outside={label_info['n_longitudes_outside']}"
        )

    result = {
        "recipe": args.recipe,
        "tag": args.tag,
        "arguments": jsonable(vars(args)),
        "device": str(device),
        "seconds": float(time.time() - started),
        "torch_version": torch.__version__,
        "backbone_width": int(config["width"]),
        "backbone_blocks": int(config["blocks"]),
        "training_samples": int(len(train_samples)),
        "best_epoch": int(best_epoch),
        "best_val_f1": float(best_f1),
        "cutoff": float(best_cutoff),
        "history": history,
        "backbone_unchanged": backbone_check,
        "label_lon_range": label_info,
        "test": test_scores,
        "extra": extra_scores,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")

    extra_text = "none" if extra_scores is None else f"{extra_scores['f1']:.3f}"
    print(
        f"recipe={args.recipe} seed={args.seed} "
        f"val_f1={best_f1:.3f} test_f1={test_scores['f1']:.3f} "
        f"test_precision={test_scores['precision']:.3f} "
        f"test_recall={test_scores['recall']:.3f} extra_f1={extra_text} "
        f"lon_shift_augment={str(args.lon_shift_augment).lower()}"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, choices=RECIPES)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--fields", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--train-winters", required=True, nargs="+", type=int)
    parser.add_argument("--val-winters", required=True, nargs="+", type=int)
    parser.add_argument("--test-winters", required=True, nargs="+", type=int)
    parser.add_argument("--extra-winters", nargs="+", type=int, default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--plev", nargs="+", type=Path, default=None)
    parser.add_argument("--label-lon-range", nargs=2, type=float, default=None)
    parser.add_argument("--lon-shift-augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-width", type=int, default=32)
    parser.add_argument("--head-blocks", type=int, default=3)
    parser.add_argument("--pos-weight", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-days", type=int, default=None)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.backbone_lr is None:
        args.backbone_lr = args.lr

    try:
        return run(args)
    except MeasureError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
