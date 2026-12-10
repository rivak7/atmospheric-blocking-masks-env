from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.nn import functional as F

from blocking_net import (
    LATITUDE,
    N_LATITUDE,
    N_LONGITUDE,
    VARIABLES,
    Z500ToMask,
    area_weighted_f1,
    load_checkpoint,
    position_channels,
    resolve_device,
    standardize,
)

TEST_YEARS = [2018, 2019, 2020]
CUTOFFS = tuple(round(0.05 * step, 2) for step in range(1, 20))


def winter_name(year: int) -> str:
    return f"{year}-{year + 1}"


def mask_dates(year: int) -> pd.DatetimeIndex:
    end = pd.Timestamp(f"{year + 1}-02-01") + pd.offsets.MonthEnd(0)
    return pd.date_range(f"{year}-12-01", end, freq="D")


def read_fields(path: Path):
    with xr.open_dataset(path) as ds:
        fields = np.stack(
            [np.asarray(ds[name].values, dtype=np.float32) for name in VARIABLES],
            axis=1,
        )
        times = pd.DatetimeIndex(pd.to_datetime(ds["time"].values))
        latitude = np.asarray(ds["latitude"].values, dtype=np.float32)
        longitude = np.asarray(ds["longitude"].values, dtype=np.float32)
    return fields, times, latitude, longitude


def read_mask(path: Path):
    with xr.open_dataset(path) as ds:
        mask = np.asarray(ds["mask"].values, dtype=np.uint8)
        times = pd.DatetimeIndex(pd.to_datetime(ds["time"].values))
    return mask, times


def build_indices(mask_times, field_times, name: str) -> np.ndarray:
    position = {pd.Timestamp(ts): index for index, ts in enumerate(field_times)}
    rows = []
    for stamp in mask_times:
        days = [
            pd.Timestamp(stamp) + pd.Timedelta(days=lag) for lag in range(-3, 4)
        ]
        indices = []
        for day in days:
            if day not in position:
                raise RuntimeError(
                    f"fields for {name} are missing day {day.date()}"
                )
            indices.append(position[day])
        rows.append(indices)
    return np.asarray(rows, dtype=np.int64)


class Winter:
    def __init__(self, year, fields, field_times, latitude, longitude):
        self.year = year
        self.name = winter_name(year)
        self.fields = fields
        self.field_times = field_times
        self.latitude = latitude
        self.longitude = longitude
        self.mask = None
        self.mask_times = None
        self.indices = None
        self.backbone_z = None

    def __len__(self) -> int:
        return 0 if self.mask_times is None else len(self.mask_times)


def flatten(winters):
    return [
        (winter, sample)
        for winter in winters
        for sample in range(len(winter))
    ]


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
                    (fields, pos.unsqueeze(0).expand(len(fields), -1, -1, -1)),
                    dim=1,
                )
                outputs.append(
                    backbone(inputs).squeeze(1).cpu().numpy().astype(np.float32)
                )
        winter.backbone_z = np.concatenate(outputs, axis=0)


def forward_logits(head, batch, device):
    pieces = []
    for winter, sample in batch:
        values = winter.backbone_z[winter.indices[sample]]
        pieces.append(np.ascontiguousarray(values))
    values = torch.from_numpy(np.stack(pieces, axis=0)).to(device)
    pos = position_channels(device=device, dtype=values.dtype)
    inputs = torch.cat(
        (values, pos.unsqueeze(0).expand(len(values), -1, -1, -1)), dim=1
    )
    return head(inputs)


def predict_winter(winter: Winter, head, device, batch_size: int) -> np.ndarray:
    probabilities = np.empty(
        (len(winter), N_LATITUDE, N_LONGITUDE), dtype=np.float32
    )
    head.eval()
    with torch.no_grad():
        for start in range(0, len(winter), batch_size):
            stop = min(start + batch_size, len(winter))
            batch = [(winter, sample) for sample in range(start, stop)]
            logits = forward_logits(head, batch, device)
            probabilities[start:stop] = (
                torch.sigmoid(logits[:, 0]).cpu().numpy().astype(np.float32)
            )
    return probabilities


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/app/data"))
    parser.add_argument("--out", type=Path, default=Path("/app/output"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("/app/model/backbone.pt")
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)

    if args.epochs < 1:
        raise RuntimeError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise RuntimeError("--batch-size must be at least 1")

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    fields_dir = Path(args.data) / "fields"
    masks_dir = Path(args.data) / "masks"

    field_paths = {
        int(path.stem.split("-")[0]): path
        for path in sorted(fields_dir.glob("*.nc"))
    }
    mask_paths = {
        int(path.stem.split("-")[0]): path
        for path in sorted(masks_dir.glob("*.nc"))
        if int(path.stem.split("-")[0]) in field_paths
    }
    if not mask_paths:
        raise RuntimeError("no labeled mask files found")

    labeled = sorted(mask_paths)
    if len(labeled) < 3:
        raise RuntimeError("at least three labeled winters are needed")
    train_years = labeled[:-2]
    val_years = labeled[-2:]

    for year in TEST_YEARS:
        if year not in field_paths:
            raise RuntimeError(f"missing fields file for {winter_name(year)}")

    needed = sorted(set(labeled) | set(TEST_YEARS))
    winters = {}
    for year in needed:
        fields, times, latitude, longitude = read_fields(field_paths[year])
        winters[year] = Winter(year, fields, times, latitude, longitude)

    backbone, norm, _ = load_checkpoint(args.checkpoint)
    mean = np.asarray(
        [norm["mean"][name] for name in VARIABLES], dtype=np.float64
    )
    std = np.asarray(
        [norm["std"][name] for name in VARIABLES], dtype=np.float64
    )
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise RuntimeError(
            "checkpoint has a non-positive or non-finite std"
        )
    for year in needed:
        winters[year].fields = standardize(
            winters[year].fields, mean, std
        ).astype(np.float32)

    for year in labeled:
        mask, times = read_mask(mask_paths[year])
        winters[year].mask = mask
        winters[year].mask_times = times
        winters[year].indices = build_indices(
            times, winters[year].field_times, winter_name(year)
        )

    for year in TEST_YEARS:
        if winters[year].indices is None:
            times = mask_dates(year)
            winters[year].mask_times = times
            winters[year].indices = build_indices(
                times, winters[year].field_times, winter_name(year)
            )

    device = resolve_device(args.device)
    backbone = backbone.to(device)
    reference_backbone = {
        name: value.detach().cpu().clone()
        for name, value in backbone.state_dict().items()
    }

    all_winters = [winters[year] for year in needed]
    attach_backbone(all_winters, backbone, device, args.batch_size)

    head = Z500ToMask().to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    train_winters = [winters[year] for year in train_years]
    val_winters = [winters[year] for year in val_years]
    train_samples = flatten(train_winters)
    if not train_samples:
        raise RuntimeError("no training samples are available")

    cos_lat = torch.cos(
        torch.deg2rad(torch.as_tensor(LATITUDE, dtype=torch.float32, device=device))
    ).view(1, 1, N_LATITUDE, 1)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    best_f1 = -1.0
    best_cutoff = CUTOFFS[0]
    best_state = None

    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_samples), generator=generator).tolist()
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = [
                train_samples[index]
                for index in order[start : start + args.batch_size]
            ]
            target = np.stack(
                [winter.mask[sample] for winter, sample in batch], axis=0
            ).astype(np.float32)

            targets = (
                torch.from_numpy(np.ascontiguousarray(target))
                .to(device)
                .unsqueeze(1)
            )
            logits = forward_logits(head, batch, device)
            bce = F.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            )
            blocked = torch.where(
                targets > 0.5,
                torch.as_tensor(8.0, dtype=torch.float32, device=device),
                torch.as_tensor(1.0, dtype=torch.float32, device=device),
            )
            weights = cos_lat.expand_as(targets) * blocked
            loss = torch.sum(weights * bce) / torch.sum(weights)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"training loss became non-finite at epoch {epoch}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)

        train_loss = total_loss / len(order)
        probabilities = [
            predict_winter(winter, head, device, args.batch_size)
            for winter in val_winters
        ]
        pooled_probabilities = np.concatenate(probabilities, axis=0)
        pooled_truth = np.concatenate(
            [winter.mask for winter in val_winters], axis=0
        )

        epoch_f1 = -1.0
        epoch_cutoff = CUTOFFS[0]
        for cutoff in CUTOFFS:
            predicted = (pooled_probabilities >= cutoff).astype(np.uint8)
            score = area_weighted_f1(predicted, pooled_truth, LATITUDE)[0]
            if score > epoch_f1:
                epoch_f1 = float(score)
                epoch_cutoff = float(cutoff)

        print(
            f"epoch {epoch} train_loss={train_loss:.6f} "
            f"val_f1={epoch_f1:.6f} cutoff={epoch_cutoff:.2f}"
        )

        if epoch_f1 > best_f1:
            best_f1 = float(epoch_f1)
            best_cutoff = float(epoch_cutoff)
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in head.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("no epoch produced a finite validation F1")
    head.load_state_dict(best_state)

    unchanged = all(
        torch.equal(value.detach().cpu(), reference_backbone[name])
        for name, value in backbone.state_dict().items()
    )
    if not unchanged:
        raise RuntimeError("backbone weights changed during head training")

    print(f"validation F1={best_f1:.6f} cutoff={best_cutoff:.2f}")

    args.out.mkdir(parents=True, exist_ok=True)
    for year in TEST_YEARS:
        winter = winters[year]
        probabilities = predict_winter(
            winter, head, device, args.batch_size
        )
        pred = (probabilities >= best_cutoff).astype(np.uint8)
        da = xr.DataArray(
            pred,
            dims=("time", "latitude", "longitude"),
            coords={
                "time": winter.mask_times,
                "latitude": winter.latitude,
                "longitude": winter.longitude,
            },
            name="mask",
        )
        da.to_netcdf(
            args.out / f"{winter.name}.nc",
            encoding={"mask": {"dtype": "uint8"}},
        )
        print(
            f"wrote {winter.name}.nc {pred.shape} blocked={pred.mean():.6f}"
        )


if __name__ == "__main__":
    main()
