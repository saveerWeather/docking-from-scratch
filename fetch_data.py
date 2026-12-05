#!/usr/bin/env python3
"""Download the structures and pose data from Hugging Face.

    python fetch_data.py

Pulls data/ and results/ into this directory, which is everything
generate_paper_results.py needs. Safe to re-run: files already present are
not re-downloaded. Roughly 72 MB.
"""

import sys
from pathlib import Path

REPO = "saveerjain/vina-scoring-data"
HERE = Path(__file__).resolve().parent
WANTED = ["data/*", "results/*"]


def main():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub is not installed. Install it with:\n")
        print("    pip install huggingface_hub\n")
        sys.exit(1)

    print(f"downloading data from {REPO} ...")
    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        local_dir=str(HERE),
        allow_patterns=WANTED,
    )

    # Report what landed, so a partial download is obvious rather than silent.
    checks = [
        HERE / "results" / "pose_dataset_set6_v2.csv",
        HERE / "results" / "set6_paper_v2" / "selected_poses.csv",
        HERE / "results" / "cache" / "set6-vina-intermediates_v2.pkl",
        HERE / "data" / "templates.pkl",
        HERE / "data" / "PREP",
        HERE / "data" / "RECEPTOR",
    ]
    print()
    missing = False
    for path in checks:
        ok = path.exists()
        missing = missing or not ok
        print(f"  {'ok  ' if ok else 'MISSING'}  {path.relative_to(HERE)}")

    if missing:
        print("\nSomething did not arrive. Re-run this script; it resumes.")
        sys.exit(1)
    print("\nDone. Now run:  python generate_paper_results.py")


if __name__ == "__main__":
    main()
