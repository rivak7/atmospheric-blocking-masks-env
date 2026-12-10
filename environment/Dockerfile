FROM python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f AS builder
RUN apt-get update && apt-get install -y --no-install-recommends curl bash ca-certificates procps nodejs npm ripgrep && rm -rf /var/lib/apt/lists/*
COPY data/fields.sha256 /build/fields.sha256
RUN mkdir -p /build/fields && for name in 1987-1988 1988-1989 1989-1990 1990-1991 1991-1992 1992-1993 1993-1994 1994-1995 1995-1996 1996-1997 1997-1998 1998-1999 2018-2019 2019-2020 2020-2021; do curl -fsSL -o "/build/fields/${name}.nc" "https://raw.githubusercontent.com/rivak7/era5-nh-winter-surface-2p5deg/afa82bcb8b825514790a4e488efb131868797387/fields/${name}.nc" || exit 1; done
RUN cd /build && sha256sum -c fields.sha256

FROM python:3.12.14-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
# python-slim (not bare ubuntu) because the verifier runs `python3 /tests/test_outputs.py`
# inside this container. Add the task's own dependencies and seed files below.
# The digest pins the whole system (Debian 13 here), so apt stays unpinned: Debian
# keeps only the newest build of a package, and a version pin stops installing at
# the next security update. Pin pip packages with ==.

# Installed at BUILD time on purpose. A frontier agent's CLI needs curl, node,
# npm, pgrep and rg (ripgrep, which Codex requires), and harbor installs them
# itself if any is missing — but that runs inside the trial, where egress is an
# HTTPS allowlist and apt speaks plain HTTP, so it times out and the run fails
# before the agent starts. The platform also adds them at build time for model
# runs; keeping them here means oracle, nop and model runs share one image.
# libgomp1 gives LightGBM the GNU OpenMP runtime (libgomp.so.1) that the slim base image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends curl bash ca-certificates procps nodejs npm ripgrep libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 xarray==2025.4.0 netCDF4==1.7.2 scikit-learn==1.6.1 lightgbm==4.6.0 pytest==8.3.5
RUN pip install --no-cache-dir torch==2.15.0

# Fail the image build if any library instruction.md promises cannot be imported.
RUN python -c "import torch, numpy, scipy, pandas, xarray, netCDF4, sklearn, lightgbm"

RUN mkdir -p /app/data /app/output /logs
WORKDIR /app
COPY --from=builder /build/fields /app/data/fields
COPY data/masks /app/data/masks
COPY model /app/model
