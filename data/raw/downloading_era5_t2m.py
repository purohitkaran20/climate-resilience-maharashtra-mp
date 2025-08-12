import cdsapi
import os

# --- Configuration ---
download_path = "/scratch/users/karan/raw_downloaded_data/"
dataset = "reanalysis-era5-single-levels"

# Base request dictionary
request_params = {
    "product_type": "reanalysis",
    "variable": [
        "2m_temperature"
    ],
    "month": ["07"],
    "day": [
        "01", "02", "03", "04", "05", "06",
        "07", "08", "09", "10", "11", "12",
        "13", "14", "15", "16", "17", "18",
        "19", "20", "21", "22", "23", "24",
        "25", "26", "27", "28", "29", "30",
        "31"
    ],
    "time": [
        "00:00", "06:00", "12:00", "18:00"
    ],
    "format": "netcdf",
    "area": [40, 65, 5, 100]
}

# --- Main Script ---

# Ensure the download directory exists
os.makedirs(download_path, exist_ok=True)

# Initialize the CDS API client
client = cdsapi.Client()

# Loop through each year from 1998 to 2024
for year in range(1998, 2025):
    # Set the current year for the request
    request_params["year"] = str(year)
    
    # Define the output filename for the current year
    target_file = f"era5_july_{year}.nc"
    full_download_path = os.path.join(download_path, target_file)
    
    print(f"Submitting request for year: {year}")
    
    # Retrieve the data for the current year and save it to the specified path
    client.retrieve(
        dataset,
        request_params,
        full_download_path
    )
    
    print(f"Data for {year} successfully downloaded to {full_download_path}")

print("\nAll downloads are complete.")