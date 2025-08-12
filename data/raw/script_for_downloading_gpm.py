import os
import glob
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed

# Folder containing the text files with download links.
links_folder = "/scratch/users/karan/gpm_for_mmse/ger/corrected_links/"
# Folder in which you want to save the downloaded .nc4 files.
output_dir = "/scratch/users/karan/gpm_for_mmse/ger/corrected_files/"
os.makedirs(output_dir, exist_ok=True)

# Create a session with a retry strategy.
def create_session():
    session = requests.Session()
    retry_strategy = Retry(
        total=10,
        backoff_factor=15,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "MyEarthdataDownloader/1.0"})
    return session

def download_file_with_retry(url):
    session = create_session()
    try:
        filename = os.path.basename(url.split("LABEL=")[-1].split("&")[0])
    except Exception:
        filename = os.path.basename(url)
    local_filepath = os.path.join(output_dir, filename)

    if os.path.exists(local_filepath):
        print(f"File {local_filepath} already exists. Skipping download.")
        return

    while True:
        try:
            response = session.get(url, stream=True, timeout=60)
            response.raise_for_status()
            with open(local_filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print(f"Downloaded: {local_filepath}")
            return
        except requests.exceptions.RequestException as e:
            print(f"Error downloading {url}. Retrying in 30 seconds... Error: {e}")
            time.sleep(30)

def gather_links(links_folder):
    txt_files = glob.glob(os.path.join(links_folder, "*.txt"))
    all_links = []
    for file in txt_files:
        with open(file, "r") as f:
            file_links = [line.strip() for line in f if line.strip().startswith("http")]
            all_links.extend(file_links)
    return all_links

if __name__ == "__main__":
    all_links = gather_links(links_folder)
    print(f"Found {len(all_links)} links across {len(glob.glob(os.path.join(links_folder, '*.txt')))} files.")

    # Parallel execution with strict download success enforcement
    max_workers = 32
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_file_with_retry, url): url for url in all_links}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"A critical error occurred while downloading {futures[future]}: {e}")
                raise

    print("All downloads completed successfully.")
