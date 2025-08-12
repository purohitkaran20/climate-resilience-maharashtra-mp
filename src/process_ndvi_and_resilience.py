#!/usr/bin/env python
"""
Process July NDVI CSV files from NASA NEO and compute NDVI metrics and resilience.

Usage:
  python process_ndvi_and_resilience.py \
      --ndvi_dir /path/to/ndvi_july_unzipped \
      --lat_min 17 --lat_max 25 --lon_min 73 --lon_max 83 \
      --output_ndvi ndvi_july_analysis.nc \
      --precip_file precip_july_analysis.nc \
      --temp_file temp_july_analysis.nc \
      --output_resilience resilience_map.nc

If --precip_file and --temp_file are omitted, only NDVI metrics are written.
"""

import argparse, gzip, csv, os
from typing import List, Tuple

import numpy as np
import xarray as xr

def compute_indices(lat_min, lat_max, lon_min, lon_max) -> Tuple[List[int], List[int], List[float], List[float]]:
    lat_start_idx = int(round((89.95 - lat_max)/0.1))
    lat_end_idx   = int(round((89.95 - lat_min)/0.1))
    lon_start_idx = int(round((lon_min - (-179.95))/0.1))
    lon_end_idx   = int(round((lon_max - (-179.95))/0.1))
    lat_indices   = list(range(lat_start_idx, lat_end_idx+1))
    lon_indices   = list(range(lon_start_idx, lon_end_idx+1))
    lat_coords    = [89.95 - i*0.1 for i in lat_indices]
    lon_coords    = [-179.95 + j*0.1 for j in lon_indices]
    return lat_indices, lon_indices, lat_coords, lon_coords

def read_ndvi_csv(csv_gz_path, lat_idx, lon_idx, lat_coords, lon_coords) -> xr.DataArray:
    subgrid = np.full((len(lat_idx), len(lon_idx)), np.nan, dtype=np.float32)
    with gzip.open(csv_gz_path, mode="rt") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if row_idx < lat_idx[0] or row_idx > lat_idx[-1]:
                continue
            i = row_idx - lat_idx[0]
            for j_idx, col_idx in enumerate(lon_idx):
                val_str = row[col_idx]
                if val_str in ("99999.0","99999"):
                    val = np.nan
                else:
                    try:
                        val = float(val_str)
                    except Exception:
                        val = np.nan
                subgrid[i, j_idx] = val
    return xr.DataArray(subgrid, dims=("lat","lon"), coords={"lat": lat_coords, "lon": lon_coords}, name="ndvi")

def process_ndvi_directory(ndvi_dir, lat_min, lat_max, lon_min, lon_max, year_start=None, year_end=None) -> xr.Dataset:
    lat_idx, lon_idx, lat_coords, lon_coords = compute_indices(lat_min, lat_max, lon_min, lon_max)
    ndvi_arrays, years = [], []
    for fname in sorted(os.listdir(ndvi_dir)):
        if not fname.endswith(".CSV.gz"): continue
        try:
            year  = int(fname.split("_")[-1].split("-")[0])
            month = fname.split("_")[-1].split("-")[1][:2]
        except Exception:
            continue
        if month != "07": continue
        if year_start and year < year_start: continue
        if year_end   and year > year_end:   continue
        if year in years: continue  # skip duplicates
        da = read_ndvi_csv(os.path.join(ndvi_dir, fname), lat_idx, lon_idx, lat_coords, lon_coords)
        ndvi_arrays.append(da)
        years.append(year)
    if not ndvi_arrays:
        raise ValueError(f"No NDVI files found in {ndvi_dir}")
    ndvi_july = xr.concat(ndvi_arrays, dim="year").assign_coords(year=years).sortby("year")
    climatology = ndvi_july.mean("year")
    std_dev     = ndvi_july.std("year")
    ndvi_anom_z = (ndvi_july - climatology) / (std_dev + 1e-6)
    ndvi_mean   = ndvi_july.mean("year")
    ndvi_cv     = std_dev / (ndvi_mean + 1e-6)
    VSI = (1.0 - ndvi_cv / (float(ndvi_cv.quantile(0.95)) + 1e-6)).clip(0,1)
    coef       = ndvi_july.polyfit(dim="year", deg=1, skipna=True)
    ndvi_trend = coef.polyfit_coefficients.sel(degree=1) * 10.0
    return xr.Dataset({
        "ndvi_july": ndvi_july,
        "ndvi_climatology": climatology,
        "ndvi_anom_z": ndvi_anom_z,
        "ndvi_cv": ndvi_cv,
        "VSI": VSI,
        "ndvi_trend_per_decade": ndvi_trend,
    })

import numpy as np

def compute_resilience(ndvi_ds, precip_file, temp_file, output_resilience):
    pr_ds = xr.open_dataset(precip_file)
    t_ds  = xr.open_dataset(temp_file)

    # pull anomaly arrays
    pr_z = pr_ds["pr_july_anom_z"]
    t_z  = t_ds["t_july_anom_z"]

    # rename lat/lon if necessary
    if "latitude" in pr_z.dims:
        pr_z = pr_z.rename({"latitude": "lat", "longitude": "lon"})
    if "latitude" in t_z.dims:
        t_z  = t_z.rename({"latitude": "lat", "longitude": "lon"})

    # interpolate to NDVI grid
    pr_z_interp = pr_z.interp(lat=ndvi_ds["ndvi_july"].lat, lon=ndvi_ds["ndvi_july"].lon)
    t_z_interp  = t_z.interp(lat=ndvi_ds["ndvi_july"].lat, lon=ndvi_ds["ndvi_july"].lon)

    # Use np.abs() instead of .abs()
    pr_abs_mean = np.abs(pr_z_interp).mean(dim="year")
    t_abs_mean  = np.abs(t_z_interp).mean(dim="year")

    CSI_raw = (pr_abs_mean + t_abs_mean)/2.0
    CSI     = (CSI_raw / (float(CSI_raw.quantile(0.95)) + 1e-6)).clip(0, 1)
    VSI     = ndvi_ds["VSI"]
    resilience = 100.0 * (0.5*(1 - CSI) + 0.5*VSI)

    xr.Dataset({"CSI": CSI, "VSI": VSI, "resilience_score": resilience}).to_netcdf(output_resilience)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ndvi_dir", required=True)
    parser.add_argument("--lat_min", type=float, required=True)
    parser.add_argument("--lat_max", type=float, required=True)
    parser.add_argument("--lon_min", type=float, required=True)
    parser.add_argument("--lon_max", type=float, required=True)
    parser.add_argument("--output_ndvi", default="ndvi_july_analysis.nc")
    parser.add_argument("--precip_file")
    parser.add_argument("--temp_file")
    parser.add_argument("--output_resilience", default="resilience_map.nc")
    args = parser.parse_args()
    ndvi_ds = process_ndvi_directory(args.ndvi_dir, args.lat_min, args.lat_max, args.lon_min, args.lon_max)
    ndvi_ds.to_netcdf(args.output_ndvi)
    if args.precip_file and args.temp_file:
        compute_resilience(ndvi_ds, args.precip_file, args.temp_file, args.output_resilience)

if __name__ == "__main__":
    main()
