# From GigaDB (full dataset)



ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dataset" / "Jeong2020"


BASE = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100788/"

FILES = [
  "EOG_ConvertedData.tar.gz", "EMG_ConvertedData.tar.gz", "EEG_ConvertedData.tar.gz", 
  "RawData.tar.gz",
]

for rel in FILES:
  dest = OUT / rel.removesuffix(".tar.gz").removesuffix(".zip")
  if dest.exists():
    print(f"✓ {rel}")
    continue
  dest.parent.mkdir(parents=True, exist_ok=True)
  print(f"↓ {rel} ...")

  with requests.get(BASE + rel, stream=True, timeout=120) as r:
    r.raise_for_status()
    if rel.endswith(".tar.gz"):        # stream-extract, archive never saved
      r.raw.decode_content = False
      with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        tar.extractall(dest, filter="data")
    elif rel.endswith(".zip"):         # small: extract from memory
      zipfile.ZipFile(io.BytesIO(r.content)).extractall(dest)
    else:                              # plain file
      with open(dest, "wb") as f:
        for chunk in r.iter_content(8 * 1024 * 1024):
          f.write(chunk)

print("Done.")
'''


'''
# EEGHeal from Kaggle – extracted, copied to Drive

import shutil
import kagglehub
from pathlib import Path

OUT = Path("/content/drive/MyDrive/Tesi/Dataset/EEGHeal")
TMP = OUT.with_name("EEGHeal_partial")

if OUT.exists():
  print("✓ EEGHeal already on Drive")
else:
  path = kagglehub.dataset_download("dawnljmzzz/eegheal")  # downloads + extracts to local cache
  shutil.rmtree(TMP, ignore_errors=True)
  shutil.copytree(path, TMP)
  TMP.rename(OUT)  # renamed only when the copy is complete
  print("Done:", OUT)