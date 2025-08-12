"""
Unit tests for the core functions in the project.

These tests exercise the utility routines used to compute grid
indices for subsetting the global NDVI product and to calculate
the final resilience scores given synthetic NDVI, precipitation
and temperature anomaly data.  The goal is to ensure that the
functions behave as expected and that the resilience score
produced falls within the prescribed range of 0 to 100.

To run the tests simply execute ``pytest`` from the repository
root.
"""

import numpy as np
import xarray as xr
import pytest

# Import functions under test.  We modify sys.path to ensure that
# the src directory is discoverable when tests are executed from
# the repository root.
import os
import sys

# Append the src directory to sys.path so that imports work when
# running tests from the repository root.  This is necessary
# because pytest does not automatically add src/ to the module
# search path.
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from process_ndvi_and_resilience import compute_indices, compute_resilience


def test_compute_indices_basic():
    """Verify that compute_indices returns sensible index lists and coordinates."""
    lat_min, lat_max = 17.0, 25.0
    lon_min, lon_max = 73.0, 83.0
    lat_idx, lon_idx, lat_coords, lon_coords = compute_indices(lat_min, lat_max, lon_min, lon_max)

    # The number of indices should equal the number of grid cells in the range
    expected_lat_len = int(round((lat_max - lat_min) / 0.1)) + 1
    expected_lon_len = int(round((lon_max - lon_min) / 0.1)) + 1
    assert len(lat_idx) == expected_lat_len
    assert len(lon_idx) == expected_lon_len

    # The first and last latitude coordinates should be close to lat_max and lat_min
    assert pytest.approx(lat_coords[0], rel=1e-3) == lat_max - 0.05  # subtract 0.05 due to 0.1 resolution centering
    assert pytest.approx(lat_coords[-1], rel=1e-3) == lat_min + 0.05

    # Longitude coordinates should be ascending and within expected bounds
    assert lon_coords[0] >= lon_min - 0.05
    assert lon_coords[-1] <= lon_max + 0.05


def test_compute_resilience_synthetic():
    """Ensure compute_resilience creates a resilience map within [0, 100]."""
    # Create a tiny synthetic NDVI dataset with VSI and NDVI_July variable
    lat = [20.0, 20.1]
    lon = [75.0, 75.1]
    years = [2019, 2020]
    # Synthetic NDVI values (higher values for cell (1,1))
    ndvi_values = np.array([
        [[0.4, 0.5], [0.6, 0.7]],
        [[0.5, 0.6], [0.7, 0.8]],
    ])
    ndvi_july = xr.DataArray(ndvi_values, coords={"year": years, "lat": lat, "lon": lon}, dims=("year", "lat", "lon"))
    # Compute simple VSI: low variability implies high stability
    climatology = ndvi_july.mean("year")
    std_dev = ndvi_july.std("year")
    cv = std_dev / (climatology + 1e-6)
    # Normalise CV to [0,1] using 95th percentile
    p95 = float(cv.quantile(0.95))
    vsi = (1.0 - (cv / (p95 + 1e-6))).clip(0, 1)
    # Assemble NDVI dataset
    ndvi_ds = xr.Dataset({
        "ndvi_july": ndvi_july,
        "VSI": vsi,
    })

    # Create synthetic precipitation and temperature anomalies
    # Two years, same lat-lon as NDVI
    pr_anom = xr.DataArray(
        [[[0.0, 1.0], [1.0, 2.0]], [[0.0, 1.0], [1.0, 2.0]]],
        coords={"year": years, "lat": lat, "lon": lon}, dims=("year", "lat", "lon"), name="pr_july_anom_z"
    )
    t_anom = xr.DataArray(
        [[[-0.5, 0.0], [0.0, 0.5]], [[-0.5, 0.0], [0.0, 0.5]]],
        coords={"year": years, "lat": lat, "lon": lon}, dims=("year", "lat", "lon"), name="t_july_anom_z"
    )
    # Save to temporary NetCDF files
    pr_path = "test_pr.nc"
    t_path = "test_t.nc"
    pr_anom.to_dataset(name="pr_july_anom_z").to_netcdf(pr_path)
    t_anom.to_dataset(name="t_july_anom_z").to_netcdf(t_path)

    # Output file name
    out_res = "test_res.nc"
    compute_resilience(ndvi_ds, pr_path, t_path, out_res)

    # Load the resulting dataset and verify values
    res_ds = xr.open_dataset(out_res)
    assert "resilience_score" in res_ds
    # Resilience should be between 0 and 100
    assert float(res_ds.resilience_score.min()) >= 0.0
    assert float(res_ds.resilience_score.max()) <= 100.0

    # Clean up temporary files
    os.remove(pr_path)
    os.remove(t_path)
    os.remove(out_res)