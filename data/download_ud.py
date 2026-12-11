"""Download the UD Old Church Slavonic PROIEL treebank into data/raw/ud/.

Pinned to one version so everyone scores against the same files (see data/raw/ud/SOURCE.md).
Run from the repository folder:  python data/download_ud.py
"""

import hashlib
import urllib.request
from pathlib import Path

COMMIT = "33c0e6d1baf6cf29beb8a38e8946ae3d6c08f86b"
BASE = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Old_Church_Slavonic-PROIEL/{COMMIT}/"
FILES = {  # file name -> SHA-1 of the expected content
    "cu_proiel-ud-train.conllu": "884a4927f984abb3e728865c102194d350107a4e",
    "cu_proiel-ud-dev.conllu": "bb4d7d4f7d55b9fc5cbfd79d4807550b98049022",
    "cu_proiel-ud-test.conllu": "2f7f28de75cde5e88c79bf94810c561be04d093d",
}
TARGET = Path(__file__).resolve().parent / "raw" / "ud"


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = TARGET / name
        if path.exists() and sha1(path) == expected:
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading...")
        urllib.request.urlretrieve(BASE + name, path)
        if sha1(path) != expected:
            raise SystemExit(f"{name}: unexpected content (checksum mismatch)")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
