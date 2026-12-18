"""Strip an 83 GB full MMFi_Dataset.zip down to a compact WiFi-CSI + GT-only ZIP (~6 GB).

Uses ONLY the Python standard library (zero extra packages). Useful when transferring
MM-Fi from a local machine to an Ubuntu GPU server without re-downloading 83 GB from
Google Drive or uploading RGB/Depth/LiDAR/mmWave modalities.

Usage:
    python scripts/pack_wifi_only_mmfi.py --src "D:\\Downloads\\MMFi_Dataset.zip" --dst "D:\\Downloads\\MMFi_WiFiCSI_only.zip"
"""
import argparse
from pathlib import Path
import time
import zipfile


def want_entry(name: str, file_size: int) -> bool:
    if file_size <= 0:
        return False
    parts = name.replace("\\", "/").split("/")
    if parts[-1] == "ground_truth.npy" and len(parts) >= 4:
        return True
    if len(parts) >= 5 and parts[-2] == "wifi-csi" and parts[-1].startswith("frame") and parts[-1].endswith(".mat"):
        return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="Path to full MMFi_Dataset.zip")
    p.add_argument("--dst", type=Path, required=True, help="Output path for compact WiFi-CSI-only ZIP")
    p.add_argument("--compress", choices=["deflate", "store"], default="deflate",
                   help="deflate (~6 GB smaller transfer) or store (~17.7 GB fastest pack)")
    args = p.parse_args()

    if not args.src.is_file():
        raise SystemExit(f"Source archive not found: {args.src}")
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    comp = zipfile.ZIP_DEFLATED if args.compress == "deflate" else zipfile.ZIP_STORED
    t0 = time.monotonic()

    with zipfile.ZipFile(args.src, "r") as zin:
        entries = [e for e in zin.infolist() if want_entry(e.filename, e.file_size)]
        print(f"Found {len(entries):,} WiFi-CSI / ground_truth.npy entries in {args.src.name}. Packing -> {args.dst} ...", flush=True)
        tmp = args.dst.with_suffix(args.dst.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=comp, allowZip64=True) as zout:
            for idx, entry in enumerate(entries, 1):
                zout.writestr(entry.filename, zin.read(entry.filename))
                if idx % 20000 == 0 or idx == len(entries):
                    gb = tmp.stat().st_size / (1024 ** 3)
                    print(f"  Packed {idx:,}/{len(entries):,} files ({gb:.2f} GB, {time.monotonic() - t0:.1f}s)", flush=True)
        tmp.replace(args.dst)

    final_gb = args.dst.stat().st_size / (1024 ** 3)
    print(f"DONE: {args.dst} ({final_gb:.2f} GB, {len(entries):,} files in {time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main()
