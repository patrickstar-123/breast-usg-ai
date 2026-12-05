"""Download and extract the public BUS-BRA breast ultrasound dataset (CC BY 4.0)."""
import argparse
import os
import zipfile

import requests

BUSBRA_URL = "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
DEFAULT_OUT_DIR = os.path.join("dataset_extra", "busbra")
DEFAULT_ZIP_PATH = os.path.join("dataset_extra", "BUSBRA.zip")


def find_busbra_root(base_dir=DEFAULT_OUT_DIR):
    """Locate the directory inside base_dir containing Images/, Masks/, and bus_data.csv."""
    for candidate in (base_dir, os.path.join(base_dir, "BUSBRA")):
        if (
            os.path.isdir(os.path.join(candidate, "Images"))
            and os.path.isdir(os.path.join(candidate, "Masks"))
            and os.path.isfile(os.path.join(candidate, "bus_data.csv"))
        ):
            return candidate
    if os.path.isdir(base_dir):
        for root, dirs, files in os.walk(base_dir):
            if "Images" in dirs and "Masks" in dirs and "bus_data.csv" in files:
                return root
    return None


def download_and_extract_busbra(out_dir=DEFAULT_OUT_DIR, zip_path=DEFAULT_ZIP_PATH, force=False):
    """Download BUSBRA.zip from Zenodo if not yet extracted, then extract into out_dir."""
    existing = find_busbra_root(out_dir)
    if existing and not force:
        print(f"BUS-BRA already extracted at: {existing}")
        return existing

    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    if force or not os.path.exists(zip_path):
        print(f"Downloading BUS-BRA from {BUSBRA_URL} -> {zip_path} ...")
        tmp_zip = zip_path + ".part"
        with requests.get(BUSBRA_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(tmp_zip, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            if total_bytes and downloaded != total_bytes:
                raise IOError(
                    f"Incomplete download: expected {total_bytes} bytes, got {downloaded}."
                )
        os.replace(tmp_zip, zip_path)
        print(f"Downloaded {downloaded / (1024 * 1024):.1f} MB.")

    print(f"Extracting {zip_path} -> {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    root = find_busbra_root(out_dir)
    if root is None:
        raise FileNotFoundError(
            f"Extracted {zip_path} into {out_dir}, but could not locate Images/, Masks/, and bus_data.csv."
        )
    print(f"BUS-BRA ready at: {root}")
    return root


def main():
    parser = argparse.ArgumentParser(description="Download and extract BUS-BRA dataset.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--zip-path", default=DEFAULT_ZIP_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_and_extract_busbra(out_dir=args.out_dir, zip_path=args.zip_path, force=args.force)


if __name__ == "__main__":
    main()
