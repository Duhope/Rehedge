"""Fetch the large upstream BOS runtime JAR omitted from the artifact archive."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BOS_DIR = ROOT / "baselines" / "external" / "official" / "BOS" / "canoalberto-budgetbasedoversampling-8e9a3d0"
FAT_JAR = BOS_DIR / "budgetbasedoversampling-1.0-jar-with-dependencies.jar"
URL = "https://raw.githubusercontent.com/canoalberto/budgetbasedoversampling/8e9a3d08efbcdd6982b23f97ea04f4b39e8166a9/budgetbasedoversampling-1.0-jar-with-dependencies.jar"
EXPECTED_SHA256 = "938f8f52b2031f649b40bbb13b38a339f96559a72606b9d366b5c4a40760fbb4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    BOS_DIR.mkdir(parents=True, exist_ok=True)
    if not FAT_JAR.exists() or sha256(FAT_JAR) != EXPECTED_SHA256:
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, FAT_JAR)
    observed = sha256(FAT_JAR)
    if observed != EXPECTED_SHA256:
        FAT_JAR.unlink(missing_ok=True)
        raise RuntimeError(f"BOS JAR checksum mismatch: {observed}")
    print(f"[ok] {FAT_JAR} sha256={observed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
