import os
import shutil
import tarfile
from pathlib import Path

import kagglehub
import requests


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"

JEONG_URL = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100788/"
JEONG_FILES = [
    "RawData.tar.gz",
]

EEGHEAL_HANDLE = "dawnljmzzz/eegheal"


def log(message):
    print(message, flush=True)


def download_and_extract_tar(url, dest):
    partial = dest.with_name(dest.name + "_partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        response.raw.decode_content = False
        with tarfile.open(fileobj=response.raw, mode="r|gz") as tar:
            tar.extractall(partial, filter="data")


    inner = partial / dest.name
    source = inner if inner.is_dir() else partial
    source.rename(dest)
    shutil.rmtree(partial, ignore_errors=True)


def download_jeong2020():
    out = DATASET_DIR / "Jeong2020"

    for filename in JEONG_FILES:
        dest = out / filename.removesuffix(".tar.gz")
        if dest.exists():
            log(f"[Jeong2020] {filename} already downloaded")
            continue
        log(f"[Jeong2020] Downloading {filename} ...")
        download_and_extract_tar(JEONG_URL + filename, dest)
        log(f"[Jeong2020] {filename} done")


def download_eegheal():
    out = DATASET_DIR / "EEGHeal" / "RawData"
    
    if out.exists():
        log("[EEGHeal] Already downloaded")
        return

    cache = DATASET_DIR / ".kagglehub_cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache)

    log("[EEGHeal] Downloading ...")
    path = Path(kagglehub.dataset_download(EEGHEAL_HANDLE))
    out.parent.mkdir(parents=True, exist_ok=True)
    path.rename(out)
    shutil.rmtree(cache, ignore_errors=True)
    log("[EEGHeal] Done")


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    download_jeong2020()
    download_eegheal()
    log(f"All datasets are in {DATASET_DIR}")


if __name__ == "__main__":
    main()