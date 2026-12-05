#!/usr/bin/env python3
"""Regenerate every number and figure in the report.

    python generate_paper_results.py

That is the whole interface. The repository ships the intermediate pose data
the analysis consumes, so this runs end to end without rebuilding anything
upstream of it. Nothing is overwritten in place: each stage writes to its own
directory under results/.

STAGES

  1  validation      this implementation's term values against real Vina's
                     --score_only output                      (section B)
  2  headline        decoy set composition, accuracy, decisive sets,
                     boosting curve, crystal diagnostic   (sections A,C,D,F,G)
  3  contacts        per-term contact audits                   (section E)
  4  character       when each term is decisive, and when it fails (section H)
  5  joint           second splits, what the ensemble fixes,
                     context-dependent weights                 (section J)
  6  interaction     is the hbond -> repulsion tree additive?  (section J4)
  7  single trees    one tree per depth, 2 through 6           (section K)
  8  distill         the same, trained on Vina's own verdicts  (section L)
  9  distill gbdt    boosted, verdict and margin               (section M)
 10  quoted trees    the two trees the paper quotes, discrepancy (section N)
 11  figures         every figure in paper/figs/
 12  numbers file    results/set6_paper_numbers.md

Stages 1 and 3 read the prepared receptor and ligand structures under data/.
Every other stage reads only the pose-level CSVs under results/, which are
small and are shipped. If data/PREP and data/RECEPTOR are absent, stages 1 and
3 are skipped with a notice and the rest still runs.

OPTIONS

  --quick    skip stage 9, the boosted distillation sweep. It is the only slow
             stage, roughly 4 minutes; everything else finishes in about one.
  --only N   run a single stage by number, for debugging.

The pose set itself (stage 0) is NOT run here. It needs a patched AutoDock Vina
binary and about nine hours of search; see vendor/README.md to rebuild it and
README.md for why it is shipped pre-computed instead.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# (number, label, script, args, needs_structures)
STAGES = [
    (1, "validation",    "validate_set6_scoreonly.py", [], True),
    (2, "headline",      "paper_numbers_set6.py",      ["--suffix", "_v2"], False),
    (3, "contacts",      "contact_audit_set6.py",      ["--suffix", "_v2"], True),
    (4, "character",     "decisive_character_set6.py", ["--suffix", "_v2"], False),
    (5, "joint",         "joint_structure_set6.py",    ["--suffix", "_v2"], False),
    (6, "interaction",   "interaction_test_set6.py",   [], False),
    (7, "single trees",  "single_trees_set6.py",       [], False),
    (8, "distill",       "distill_vina_set6.py",       [], False),
    (9, "distill gbdt",  "distill_vina_gbdt_set6.py",  [], False),
    (10, "quoted trees", "fig_trees_set6.py",          [], False),
    (11, "figures",      "fig_tree_dot_set6.py",       [], False),
    (12, "numbers file", "write_set6_paper_numbers.py", ["--suffix", "_v2"], False),
]

REQUIRED_INPUTS = [
    RESULTS / "pose_dataset_set6_v2.csv",
    RESULTS / "set6_paper_v2" / "selected_poses.csv",
]

STRUCTURE_DIRS = [DATA / "PREP", DATA / "RECEPTOR"]


def have_structures():
    return all(d.is_dir() and any(d.iterdir()) for d in STRUCTURE_DIRS)


def check_inputs():
    missing = [p for p in REQUIRED_INPUTS if not p.exists()]
    if not missing:
        return
    print("Pose data not found locally. Fetching it from Hugging Face.\n")
    fetch = ROOT / "fetch_data.py"
    if not fetch.exists():
        print("MISSING REQUIRED INPUT:")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)
    if subprocess.run([sys.executable, str(fetch)], cwd=str(ROOT)).returncode:
        sys.exit(1)
    still = [p for p in REQUIRED_INPUTS if not p.exists()]
    if still:
        print("MISSING REQUIRED INPUT after download:")
        for p in still:
            print(f"  {p}")
        sys.exit(1)


def run_stage(number, label, script, args):
    path = SRC / script
    if not path.exists():
        print(f"  !! {script} not found, skipping")
        return False
    print(f"\n{'=' * 66}\nSTAGE {number}: {label}  ({script})\n{'=' * 66}",
          flush=True)
    started = time.time()
    result = subprocess.run([sys.executable, str(path)] + args, cwd=str(ROOT))
    elapsed = time.time() - started
    if result.returncode != 0:
        print(f"\n  !! stage {number} ({label}) exited {result.returncode}")
        return False
    print(f"\n  stage {number} done in {elapsed:.0f}s")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate every number and figure in the report.")
    parser.add_argument("--quick", action="store_true",
                        help="skip stage 9, the boosted distillation sweep")
    parser.add_argument("--only", type=int, default=None,
                        help="run a single stage by number")
    options = parser.parse_args()

    check_inputs()
    structures = have_structures()
    if not structures:
        print("NOTE: data/PREP and data/RECEPTOR are not present, so stages 1 "
              "and 3\n      (which re-score structures) will be skipped. Every "
              "other stage\n      reads only the pose CSVs and runs normally.")

    failed = []
    skipped = []
    started = time.time()
    for number, label, script, args, needs_structures in STAGES:
        if options.only is not None and number != options.only:
            continue
        if options.quick and number == 9:
            skipped.append(f"{number} ({label}, --quick)")
            continue
        if needs_structures and not structures:
            skipped.append(f"{number} ({label}, no structures)")
            continue
        if not run_stage(number, label, script, args):
            failed.append(f"{number} ({label})")

    print(f"\n{'=' * 66}")
    print(f"TOTAL {time.time() - started:.0f}s")
    if skipped:
        print("skipped: " + ", ".join(skipped))
    if failed:
        print("FAILED:  " + ", ".join(failed))
        sys.exit(1)
    print("\nNumbers:  results/set6_paper_numbers.md")
    print("Figures:  paper/figs/")
    print("Report:   paper/main.pdf   (rebuild with: cd paper && pdflatex main.tex)")


if __name__ == "__main__":
    main()
