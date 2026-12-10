# atmospheric-blocking-masks: concept

## Status

The task runs on real data. The image holds real ERA5 surface fields and real STABLE masks, and there is no data generator. The reference solution, a do-nothing run and three trials of a frontier coding agent have been measured on the platform. See Difficulty.

## The task

The agent predicts daily Northern Hemisphere winter atmospheric blocking masks for three recent winters from surface weather fields.

The masks were produced by a published object-based blocking and ridge detection algorithm, STABLE, applied to 500 hPa geopotential height (Z500). The agent never gets Z500, so it cannot rerun the detector. It has masks for seven earlier winters to learn from, and a small checkpoint that estimates Z500 from the surface fields. It may build on the checkpoint or ignore it.

## Data

All inputs are ERA5 reanalysis from the Copernicus Climate Data Store, daily at 00 UTC, on a 2.5 degree grid covering 0 to 90 degrees north. That is 144 longitudes by 37 latitudes, 5,328 grid points per day.

**Input fields:** mean sea-level pressure, 2 m temperature, and the u and v components of 10 m wind. No pressure-level field ships.

**Season windows:** each fields file covers November 16 through March 5, so every labeled day has at least fifteen days of fields before it and five after it. Masks cover December 1 through the last day of February. February 29 occurs in the labeled winter 1995/96 and the test winter 2019/20.

**Splits:**

| Split | Winters | Masks given |
|---|---|---|
| Labeled | 1989/90, 1990/91, 1992/93, 1993/94, 1994/95, 1995/96, 1996/97 | Yes |
| Unlabeled | 1987/88, 1988/89, 1991/92, 1997/98, 1998/99 | No, fields only |
| Test | 2018/19, 2019/20, 2020/21 | No, hidden in `tests/` |

The labeled winters were chosen to avoid strong El Niño or La Niña events and major sudden stratospheric warmings (SSWs), and the test winters include major SSWs in early 2019 and early 2021. These classifications were made from memory and have not been checked against a published catalogue.

**In the image:**

- `/app/data/fields/<winter>.nc` for all fifteen winters
- `/app/data/masks/<winter>.nc` for the seven labeled winters
- `/app/model/blocking_net.py` and `/app/model/backbone.pt`

Each fields file holds the four variables on time, latitude and longitude. Each masks file holds one uint8 variable `mask` on the same grid, 1 for a detected feature and 0 otherwise. File names give only the winter, never the split. The files carry no attributes that say how they were made.

**Not in the image:** the test masks, Z500, and any detector output for the test winters.

## Labels

Masks are generated offline on the author's machine, never inside the container.

- **Detector:** STABLE, from the `bugfixes` branch of the author's fork at commit `3aa2b32`. That branch is upstream STABLE plus fixes for input handling. Only the published options are used. None of the author's unpublished research methods are used.
- **Settings:** 2.5 degree resolution, Northern Hemisphere, the published static southern boundary (`asymmetrical_LATmin 1`) computed from the previous 15 days, a minimum area of 500,000 square kilometres, a 0.5 overlap threshold for tracking, and a 4-day persistence rule.
- **Input:** ERA5 Z500 at 00 UTC on the same grid, converted from geopotential to metres.
- **Mask meaning:** 1 wherever any tracked event is present. Blocks and ridges are merged.
- **Run window:** the detector is run once over each download, which holds January to March and November to December of each year. Only December to February is kept. This matters in two ways. A run that starts on November 16 drops real events from the first days of December, because tracking only starts once the first 15 days have passed. And an input that stops at the end of February corrupts the last days of February, because the detector treats the next November 1 as the following day. With the windows used here, every kept day is at least a month from either problem.
- **Conversion:** `tools/convert_stable_masks.py` turns the detector output into the per-winter netCDF masks, and `tools/masks_to_json.py` turns those into the text files the verifier reads.

## The checkpoint

`/app/model/blocking_net.py` defines a small network in two parts. The first part, `SurfaceToZ500`, estimates standardized Z500 from the four surface fields of one day. The second part, `Z500ToMask`, turns seven consecutive days of Z500 into a mask for the middle day.

`/app/model/backbone.pt` is a checkpoint for the first part only, with the means and standard deviations used for standardization. The author trained it with `tools/pretrain_backbone.py` on real Z500 for every day in the downloads except the three test winters' November 16 to March 5 windows and the 1991/92 window, which was used for validation. The agent cannot reproduce it, because Z500 is not in the image, but it is given the result.

## What the agent produces

One netCDF file per test winter in `/app/output/`, with the same file name as the matching fields file. Each holds a uint8 variable `mask` with values 0 or 1, on the fields' latitude and longitude grid, for every day from December 1 through the end of February.

How the agent gets there is its choice: the model, the validation scheme, and whether to use the unlabeled winters or the checkpoint.

## Grading

The grader computes one F1 on blocked points, pooled over every day of the three test winters, with each grid point weighted by the cosine of its latitude.

$$
\text{reward} = \mathrm{clip}\left(\frac{F_1 - F_1^{\text{clim}}}{F_1^{\text{ref}} - F_1^{\text{clim}}},\ 0,\ 1\right)
$$

- $F_1^{\text{clim}}$ is the score of a climatology baseline on the test winters. For each grid point and calendar day it takes the blocked frequency across the labeled winters, and marks the point blocked when that frequency reaches a cutoff. The cutoff is the value from 0.02, 0.04, up to 0.60 that gives the best F1 on the labeled winters, taking the smallest on a tie. The grader computes this baseline each time it runs, from the labeled truth masks under `tests/`.
- $F_1^{\text{ref}}$ is stored in `tests/reference.json`. It is the reference solution's lowest score over seeds 0 to 4, rounded down to three decimals. The rule was fixed before the value was measured.

A solution at least as good as the reference solution's worst seed gets full credit. Climatology-level work earns 0.

**Failure cases:** a missing, unreadable or wrongly shaped file, a wrong set of days, or any value other than 0 or 1 scores 0 for the whole task.

**Determinism:** the grader reads fixed files and does fixed arithmetic. The starting environment has no predictions, so a do-nothing run scores 0.

## Reference solution

`solution/oracle.py` standardizes the surface fields with the checkpoint's numbers, runs the pretrained first part once over every day, and keeps it fixed. It then trains only the second part on the labeled winters, with a loss that weights blocked cells more heavily and weights every cell by the cosine of its latitude. The last two labeled winters select the best epoch and the probability cutoff. It runs on the CPU and reads only `/app/data` and `/app/model`, so it uses nothing the agent lacks.

## Platform settings

- **Resources:** one A100 GPU, 8 CPUs, 32 GB of memory, a 4-hour limit for the agent and a 20-minute limit for the verifier.
- **Network:** the environment uses `network_mode = "allowlist"` with no allowed hosts, and the verifier uses `"no-network"`. The image build downloads the field files, which happens before any run.
- **Dependencies:** installed in the Dockerfile only, all pinned: numpy, scipy, pandas, xarray, netCDF4, scikit-learn, LightGBM, PyTorch and pytest. `test.sh` and `solve.sh` never install anything.
- **Image:** one linux/amd64 container, no docker-compose, no ENTRYPOINT or CMD. `tests/` and `solution/` never go in the image.
- **Packaging:** keep `environment/` in the tar, and exclude macOS files with `--exclude='._*'`.
- **Code:** all environment code, including the data preparation scripts under `tools/`, is written by an open-weights model through OpenCode.

## Boundaries

- Labels come from STABLE's published options only. Nothing from the author's research fork goes into labels, features, the checkpoint or the reference solution.
- No outputs from the author's data-paper STABLE runs are reused, and winter 2025/26 stays out of every split.
- Data source: ERA5 from the Copernicus Climate Data Store. The README carries the attribution its licence requires.

## Difficulty

Measured on 17 November 2026 with GPT-6.1 (`gpt-6.1-sol`) running through Codex, three trials. Every trial scored full reward, with F1 of 0.629, 0.629 and 0.637, against 0.574 for the reference solution on the same platform and an F1_REF of 0.559. As built, the task is too easy for a frontier agent and gives no spread between trials, so it would not be useful as a training signal without changes.

The trials also exposed an environment bug: LightGBM, which the image advertises, could not be imported because the OpenMP runtime was missing. The agent worked around it by pointing the loader at the copy of the runtime bundled with PyTorch. This version of the image installs the runtime and checks every listed import when it is built.

In hindsight, there are two things I'd change. The reward stops increasing once an agent matches the reference solution, so a run that does much better than the reference gets the same 1.0 as one that barely clears it, which is why all three trials looked the same. I'd rescale it between climatology and a stronger reference so that better solutions earn more. The bigger issue is that the pretrained checkpoint basically gives away the hardest step, since blocking is defined from 500 hPa height and the checkpoint already estimates it from the surface fields. Taking the checkpoint out, or switching to the single-sector labels tested below, would make the agent figure that step out on its own.

Offline tests with `tools/measure_recipes.py` compared training the network from scratch, fine-tuning the checkpoint, and keeping the checkpoint fixed. With seven labeled winters the three scored close together, and each one's score on held-out labeled winters was a fair guide to its score on the test winters. Cutting the labels to a single winter changed little. Restricting the labels to one longitude sector did open a gap between what a model can check for itself and its score over the whole hemisphere, but that version was not adopted.

## Open items

- Whether the agent should hand in model weights for a fixed network, with the verifier running it, instead of mask files.
- The reference score was measured on the author's machine. Platform reference runs confirm only that it clears `tests/oracle_min_reward`.
- The El Niño, La Niña and SSW classifications behind the split are unverified.
