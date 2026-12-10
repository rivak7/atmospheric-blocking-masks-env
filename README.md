# atmospheric-blocking-masks

This is a scientific machine-learning environment I built in the Harbor task format. The agent gets ERA5 surface fields for the Northern Hemisphere, blocking masks for seven winters, and a small pretrained checkpoint, and has to predict daily atmospheric blocking masks for three held-out winters. The verifier scores its predictions with a cosine-latitude-weighted F1 and rescales that score between a calendar-day climatology baseline and my reference solution.

## Layout

| path | mounted at | role |
|---|---|---|
| `environment/` | image build context | the world the agent works in (`/app`) |
| `tests/` | `/tests` | the verifier and the truth masks |
| `solution/` | `/solution` | my reference solution |
| `tools/` | not mounted | offline scripts I used to prepare the data and the checkpoint |

## What's in the image

- `/app/data/fields/<winter>.nc`: ERA5 surface fields for fifteen winters. The builder stage downloads them from `https://raw.githubusercontent.com/rivak7/era5-nh-winter-surface-2p5deg/afa82bcb8b825514790a4e488efb131868797387/fields/<winter>.nc` and checks them against `environment/data/fields.sha256`. I didn't store them in this repository because of their size.
- `/app/data/masks/<winter>.nc`: blocking masks for the seven labeled winters, from `environment/data/masks/`.
- `/app/model/blocking_net.py` and `/app/model/backbone.pt`: a small network and a checkpoint for its first part. I pretrained that part to estimate 500 hPa height from the surface fields, using only days outside the three test winters' windows.

## Truth masks

The truth masks in `tests/data/masks/` are JSON text files named `mask_<winter>.json`, which I made with `tools/masks_to_json.py`. They cover the seven labeled winters, which the climatology baseline is built from, and the three hidden test winters. Each file names the winter, lists the latitude and longitude values and the dates, and stores each day's blocked cells as runs of `latitude index, starting longitude index, length` along increasing longitude, sorted by latitude and then longitude. Every cell not covered by a run is 0. The grader only reads truth from `--truth DIR/masks/mask_*.json`, and the three test winters have to be there.

## Reference solution

`solution/oracle.py` loads the checkpoint, keeps the pretrained part fixed, trains the second part of the network on the labeled winters, and writes masks for the three test winters. It only reads `/app/data` and `/app/model`, which the agent can read too, so it doesn't use anything the agent couldn't. It runs on the CPU.

`tests/reference.json` holds F1_REF, the lowest graded F1 my reference solution got over seeds 0 to 4 on the current data, rounded down to three decimals. I measured it on my own machine, so it needs to be re-measured whenever the data, the checkpoint, or the reference solution changes.

## How I made the data

- Masks: I ran the STABLE detector offline on ERA5 500 hPa height and converted its output with `tools/convert_stable_masks.py`.
- Fields: I cut them from my ERA5 downloads with `tools/prepare_task_fields.py`.
- Checkpoint: I trained it with `tools/pretrain_backbone.py`, using the network in `tools/blocking_net.py`.
- `tools/measure_recipes.py` trains the network a few different ways and scores each one. I used it to choose the reference solution.

`CONCEPT.md` has more detail.

## Results

I ran the final version of the task on 17 November 2026. The traces are in `traces/`.

| run | agent | F1 | reward |
|---|---|---|---|
| `traces/nop/run-7809` | does nothing | none (no output files) | 0 |
| `traces/oracle/run-7808` | `solution/oracle.py` | 0.574 | 1.0 |
| `traces/gpt-6.1-sol/run-7810` | GPT-6.1 through Codex, three trials | 0.629, 0.629, 0.637 | 1.0 each |

The climatology baseline scores an F1 of 0.200, and F1_REF is 0.559. GPT-6.1 beat my reference solution in all three trials, so as built, the task is too easy. I go into why, and what I'd change, in `CONCEPT.md`. The other runs in `traces/` are from earlier versions of the task, which were scored against an F1_REF of 0.549.

## Data attribution

Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

The blocking masks come from STABLE (Lima et al., 2026), https://github.com/mamlima/STABLE, using only its published options.
