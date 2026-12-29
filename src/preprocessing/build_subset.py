import hashlib
import json
import random
import shutil
from pathlib import Path

from tqdm import tqdm

# ---------------- settings ----------------
SEED = 42
SRC = Path(r"S:\New folder\real_vs_fake\real-vs-fake")
DST = Path(r"S:\DeepShield\data\processed")
SPLITS_DIR = Path(r"S:\DeepShield\data\splits")

# images per class in each split
SIZES = {"train": 10000, "valid": 2000, "test": 2000}
CLASSES = ["real", "fake"]
EXTS = {".jpg", ".jpeg", ".png"}
# ------------------------------------------


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rng = random.Random(SEED)
    DST.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []          # one row per copied image
    hash_to_split = {}     # for the duplicate check across splits
    duplicates = []

    for split, n in SIZES.items():
        for cls in CLASSES:
            src_dir = SRC / split / cls
            files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in EXTS)
            if len(files) < n:
                raise RuntimeError(f"{src_dir} has only {len(files)} images, need {n}")

            chosen = rng.sample(files, n)
            out_dir = DST / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)

            for p in tqdm(chosen, desc=f"{split}/{cls}"):
                shutil.copy2(p, out_dir / p.name)
                h = md5(p)
                if h in hash_to_split and hash_to_split[h][0] != split:
                    duplicates.append((p.name, split, hash_to_split[h]))
                hash_to_split.setdefault(h, (split, p.name))
                manifest.append(
                    {"split": split, "label": cls, "file": str(Path(split) / cls / p.name), "md5": h}
                )

    with open(SPLITS_DIR / "manifest.json", "w") as f:
        json.dump({"seed": SEED, "sizes": SIZES, "items": manifest}, f, indent=1)

    print("\nCopied images:", len(manifest))
    for split in SIZES:
        for cls in CLASSES:
            c = sum(1 for m in manifest if m["split"] == split and m["label"] == cls)
            print(f"  {split}/{cls}: {c}")
    print("Cross-split duplicate images (by MD5):", len(duplicates))
    if duplicates:
        print("First few duplicates:", duplicates[:5])
    print("Manifest saved to", SPLITS_DIR / "manifest.json")


if __name__ == "__main__":
    main()