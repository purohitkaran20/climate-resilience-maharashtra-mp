import glob
import xarray as xr
import numpy as np
import os

# Step 1: Define target lat subset (from one of the "smaller lat" files)
target_lat = xr.open_dataset(
    "/scratch/users/karan/gpm_for_mmse/ind/new_all_downloaded_data/3B-HHR.MS.MRG.3IMERG.19980810-S080000-E082959.0480.V07B.HDF5.SUB.nc4",
    engine="netcdf4"
)["lat"].values

# Step 2: Function to validate NetCDF file
def is_valid_netcdf(file_path):
    try:
        with xr.open_dataset(file_path, engine="netcdf4"):
            return True
    except Exception as e:
        print(f"Skipping invalid file: {file_path} — Error: {e}")
        return False

# Step 3: Filter all valid files
all_files = sorted(glob.glob("/scratch/users/karan/gpm_for_mmse/ind/new_all_downloaded_data/3B*.nc4"))
valid_files = [f for f in all_files if is_valid_netcdf(f)]
print(f"Found {len(valid_files)} valid NetCDF files.")

# Step 4: Preprocess each dataset before loading
def preprocess(ds):
    ds = ds.sortby("lat")  # Ensure lat is increasing
    ds = ds.sel(lat=target_lat)  # Subset to the target lat values
    return ds

# Step 5: Load and process in parallel batches
datasets = []
for i in range(0, len(valid_files), 1000):
    batch = valid_files[i:i + 1000]
    ds = xr.open_mfdataset(
        batch,
        combine="by_coords",
        engine="netcdf4",
        preprocess=preprocess,
        chunks={"time": 500},
        parallel=True
    )
    datasets.append(ds)

# Step 6: Final concatenation
full_ds = xr.concat(datasets, dim="time")

print("✅ Dataset concatenated successfully with consistent latitude.")
