"""Download and extract the public BUS-UCLM breast ultrasound dataset via Mendeley public API."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os

import requests

MENDELEY_DATASET_API = "https://data.mendeley.com/public-api/datasets/7fvgj4jsp7"
DEFAULT_OUT_DIR = os.path.join("dataset_extra", "bus_uclm")


def find_busuclm_root(base_dir=DEFAULT_OUT_DIR):
    """Locate the directory inside base_dir containing images/ and masks/ (case-insensitive)."""
    if not os.path.isdir(base_dir):
        return None
    for root, dirs, _ in os.walk(base_dir):
        dir_map = {d.lower(): d for d in dirs}
        if "images" in dir_map and "masks" in dir_map:
            return root
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(url, dest, expected_sha=None, timeout=60):
    if os.path.exists(dest):
        if not expected_sha or _sha256_file(dest) == expected_sha:
            return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=256 * 1024):
                if chunk:
                    f.write(chunk)
    if expected_sha:
        actual = _sha256_file(tmp)
        if actual != expected_sha:
            os.remove(tmp)
            raise ValueError(f"SHA-256 mismatch for {dest}: {actual} != {expected_sha}")
    os.replace(tmp, dest)
    return True


def download_and_extract_busuclm(out_dir=DEFAULT_OUT_DIR, force=False, workers=12):
    """Download BUS-UCLM images, masks, and INFO.csv from Mendeley Data V3."""
    root = find_busuclm_root(out_dir)
    if root is not None and not force:
        images_dir = os.path.join(root, "images")
        masks_dir = os.path.join(root, "masks")
        info_csv = os.path.join(root, "INFO.csv")
        if (
            os.path.isfile(info_csv)
            and len(os.listdir(images_dir)) >= 680
            and len(os.listdir(masks_dir)) >= 680
        ):
            print(f"BUS-UCLM already downloaded at: {root}")
            return root

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)

    print(f"Fetching BUS-UCLM manifest from {MENDELEY_DATASET_API} ...")
    meta = requests.get(MENDELEY_DATASET_API, timeout=30)
    meta.raise_for_status()
    files = meta.json().get("files", [])
    if not files:
        raise RuntimeError("No files returned from Mendeley BUS-UCLM API.")

    # Identify image vs mask folder_id by average file size
    folder_sizes = {}
    for item in files:
        fn = item.get("filename", "")
        if fn.lower().endswith(".png"):
            fid = item.get("folder_id", "")
            folder_sizes.setdefault(fid, []).append(int(item.get("size", 0)))
    if len(folder_sizes) != 2:
        raise RuntimeError(f"Expected 2 PNG folders (images/masks), got {len(folder_sizes)}")
    avg_by_fid = {fid: sum(sz) / max(1, len(sz)) for fid, sz in folder_sizes.items()}
    images_fid = max(avg_by_fid, key=avg_by_fid.get)
    masks_fid = min(avg_by_fid, key=avg_by_fid.get)

    tasks = []
    for item in files:
        fn = item["filename"]
        fid = item.get("folder_id", "")
        cd = item.get("content_details") or {}
        url = cd.get("download_url")
        sha = cd.get("sha256_hash")
        if not url:
            continue
        if fid == images_fid:
            dest = os.path.join(out_dir, "images", fn)
        elif fid == masks_fid:
            dest = os.path.join(out_dir, "masks", fn)
        else:
            dest = os.path.join(out_dir, fn)
        tasks.append((url, dest, sha))

    print(f"Downloading {len(tasks)} BUS-UCLM files with {workers} workers ...")
    downloaded = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_one, url, dest, sha) for url, dest, sha in tasks]
        for fut in as_completed(futs):
            if fut.result():
                downloaded += 1

    print(f"BUS-UCLM ready at {out_dir} (newly downloaded={downloaded}, total={len(tasks)}).")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Download BUS-UCLM dataset from Mendeley Data.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    download_and_extract_busuclm(out_dir=args.out_dir, force=args.force, workers=args.workers)


if __name__ == "__main__":
    main()
