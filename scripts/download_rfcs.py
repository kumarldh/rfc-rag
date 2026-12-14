"""Download IETF RFCs used by the RFC RAG system.

Idempotent: skips files that already exist in data/rfcs/.

Usage:
    python -m scripts.download_rfcs                  # download the default 65 RFCs
    python -m scripts.download_rfcs 9530 9531 9532   # download specific additional RFCs
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx

DEFAULT_RFC_NUMBERS: list[int] = [
    1945, 2616, 5246, 5849, 6265, 6455, 6749, 6750, 6797, 6819,
    7009, 7230, 7231, 7232, 7233, 7234, 7235, 7239, 7515, 7516,
    7517, 7518, 7519, 7521, 7522, 7523, 7540, 7541, 7591, 7592,
    7615, 7616, 7617, 7636, 7662, 7807, 8174, 8288, 8414, 8441,
    8446, 8628, 8693, 8705, 8707, 8740, 8941, 9000, 9001, 9068,
    9101, 9110, 9111, 9112, 9113, 9114, 9126, 9204, 9205, 9207,
    9218, 9449, 9457, 9700, 9701,
]

BASE_URL = "https://www.rfc-editor.org/rfc/rfc{num}.txt"

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "rfcs"


def download_rfcs(rfc_numbers: list[int], output_dir: Path | None = None) -> None:
    out = output_dir or DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    total = len(rfc_numbers)
    skipped = 0
    downloaded = 0
    failed = 0

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for i, num in enumerate(rfc_numbers, 1):
            dest = out / f"rfc{num}.txt"
            if dest.exists() and dest.stat().st_size > 0:
                skipped += 1
                continue

            url = BASE_URL.format(num=num)
            print(f"[{i}/{total}] Downloading RFC {num}...", end=" ", flush=True)

            try:
                resp = client.get(url)
                resp.raise_for_status()
                dest.write_text(resp.text, encoding="utf-8")
                downloaded += 1
                print("OK")
            except httpx.HTTPError as exc:
                failed += 1
                print(f"FAILED: {exc}")

            time.sleep(0.5)

    print(f"\nDone: {downloaded} downloaded, {skipped} skipped, {failed} failed")


def main() -> None:
    args = sys.argv[1:]
    extra_rfcs = [int(a) for a in args if a.isdigit()]

    if extra_rfcs:
        rfc_numbers = sorted(set(DEFAULT_RFC_NUMBERS + extra_rfcs))
        print(f"Downloading {len(extra_rfcs)} additional RFC(s) + {len(DEFAULT_RFC_NUMBERS)} defaults")
    else:
        rfc_numbers = DEFAULT_RFC_NUMBERS

    download_rfcs(rfc_numbers)


if __name__ == "__main__":
    main()
