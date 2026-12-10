Blocking masks: predict daily Northern Hemisphere winter blocking from ERA5 surface fields.
`/app/data/fields/<winter>.nc` holds `msl`, `t2m`, `u10`, `v10` (Nov 16 to Mar 5). `/app/data/masks/` labels seven winters (Dec to Feb): 1 where a detector run on 500 hPa height, which you are not given, found a blocking or ridge feature.
`/app/model/` holds a small network and a checkpoint for its first part, pretrained to estimate 500 hPa height from the surface fields. Use it or not.
For `2018-2019`, `2019-2020` and `2020-2021`, write `/app/output/<winter>.nc`: a uint8 `mask` of 0 and 1 on the fields' grid, one entry per day from Dec 1 to the end of February.
Score = F1 on blocked cells, weighted by cos(latitude) and pooled over all test days, rescaled linearly so that a calendar-day climatology of the labeled winters scores 0 and a reference solution (F1 = 0.559) scores 1, then clipped to 0–1. A missing or malformed file scores 0.
No internet. One A100, 8 CPUs, 32 GB, 4 hours. Installed: PyTorch, numpy, scipy, pandas, xarray, netCDF4, scikit-learn, LightGBM.
