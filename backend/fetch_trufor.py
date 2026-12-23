"""Fetch the nonprofit research release only in the model build stage."""
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

commit = "ae54475df6f41a491d7615100feb19263dec13f7"
root = Path("/artifacts/trufor")
root.mkdir(parents=True, exist_ok=True)
for url, target, checksum in [
    (f"https://codeload.github.com/grip-unina/TruFor/zip/{commit}", root, None),
    ("https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip", root/"weights",
     "953f1f7eda0dd2c5ece322ae9c185ba1079c1265aa5fdf319ef5a20604d206d8"),
]:
    with tempfile.TemporaryFile() as f:
        with urllib.request.urlopen(url, timeout=120) as response:
            shutil.copyfileobj(response, f)
        f.seek(0)
        if checksum and hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError("TruFor archive checksum mismatch")
        with zipfile.ZipFile(f) as archive:
            archive.extractall(target)
(root / f"TruFor-{commit}").rename(root / "TruFor")
