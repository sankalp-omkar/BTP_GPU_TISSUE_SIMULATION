"""
compare_forces.py
-----------------
Compute the Mean Absolute Error (MAE) between the per-node force vectors
written by TriangularFEMForceFieldOptim (CPU, Vec3) and its CUDA counterpart.

Expected directory layout (relative to where runSofa was launched, which is
also where this script should be run from — or pass --debug-dir explicitly):

    debug/
        cpu/   step_000000.txt  step_000001.txt  ...
        cuda/  step_000000.txt  step_000001.txt  ...

Each text file contains one line per node:   fx  fy  fz   (space-separated).

Usage
-----
    python compare_forces.py [--debug-dir PATH] [--max-steps N] [--per-node]

Options
-------
  --debug-dir PATH   Root of the debug output tree (default: ./debug)
  --max-steps N      Only compare the first N matched step pairs (default: all)
  --per-node         Also print per-node MAE for the first matched step
"""

import argparse
import os
import sys
import glob
import re
import numpy as np


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_force_file(path: str) -> np.ndarray:
    """Load a force-vector text file and return an (N, 3) float64 array."""
    try:
        data = np.loadtxt(path, dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(f"Failed to read {path}: {exc}") from exc
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 3:
        raise RuntimeError(
            f"{path}: expected 3 columns (fx fy fz), got {data.shape[1]}"
        )
    return data


def step_number(filepath: str) -> int:
    """Extract the 6-digit step number from a filename like step_000042.txt."""
    m = re.search(r"step_(\d+)\.txt$", os.path.basename(filepath))
    if m is None:
        return -1
    return int(m.group(1))


def collect_steps(directory: str) -> dict[int, str]:
    """Return {step_number: filepath} for all step_*.txt files in directory."""
    pattern = os.path.join(directory, "step_*.txt")
    files = glob.glob(pattern)
    result = {}
    for f in files:
        n = step_number(f)
        if n >= 0:
            result[n] = f
    return result


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare CPU vs CUDA force vectors (MAE) from debug dumps."
    )
    parser.add_argument(
        "--debug-dir", default="debug",
        help="Root directory that contains cpu/ and cuda/ sub-folders (default: ./debug)"
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Only compare the first N step pairs (default: all)"
    )
    parser.add_argument(
        "--per-node", action="store_true",
        help="Print per-node MAE for the very first matched step"
    )
    args = parser.parse_args()

    cpu_dir  = os.path.join(args.debug_dir, "cpu")
    cuda_dir = os.path.join(args.debug_dir, "cuda")

    for d in (cpu_dir, cuda_dir):
        if not os.path.isdir(d):
            print(f"[ERROR] Directory not found: {d}", file=sys.stderr)
            print(
                "        Run runSofa on the validation scene first so the debug "
                "files are written, then re-run this script from the same working "
                "directory.", file=sys.stderr
            )
            sys.exit(1)

    cpu_steps  = collect_steps(cpu_dir)
    cuda_steps = collect_steps(cuda_dir)

    common = sorted(set(cpu_steps) & set(cuda_steps))
    if not common:
        print("[ERROR] No matching step files found in both cpu/ and cuda/.",
              file=sys.stderr)
        sys.exit(1)

    if args.max_steps is not None:
        common = common[: args.max_steps]

    print(f"Found {len(common)} matched step pair(s)  "
          f"(cpu total={len(cpu_steps)}, cuda total={len(cuda_steps)})\n")

    # -----------------------------------------------------------------------
    # per-step MAE
    # -----------------------------------------------------------------------
    step_maes: list[float] = []
    step_max_errors: list[float] = []
    first_step_done = False
    node_count = None

    for step in common:
        f_cpu  = load_force_file(cpu_steps[step])
        f_cuda = load_force_file(cuda_steps[step])

        if f_cpu.shape != f_cuda.shape:
            print(
                f"[WARN] Step {step:06d}: shape mismatch  "
                f"cpu={f_cpu.shape}  cuda={f_cuda.shape} — skipping",
                file=sys.stderr
            )
            continue

        if node_count is None:
            node_count = f_cpu.shape[0]

        # Component-wise absolute error  shape (N, 3)
        abs_err = np.abs(f_cpu - f_cuda)

        # Per-node L2 error  shape (N,)
        node_l2 = np.linalg.norm(f_cpu - f_cuda, axis=1)

        mae  = abs_err.mean()           # mean over all nodes × 3 components
        mxe  = node_l2.max()            # worst single-node error

        step_maes.append(mae)
        step_max_errors.append(mxe)

        print(f"step {step:06d}  |  MAE = {mae:.6e}  |  max-node-L2 = {mxe:.6e}")

        # Optional per-node dump for the very first step
        if args.per_node and not first_step_done:
            first_step_done = True
            print(f"\n--- Per-node MAE for step {step:06d} ---")
            header = f"{'node':>8}  {'|err_x|':>12}  {'|err_y|':>12}  {'|err_z|':>12}  {'L2_err':>12}"
            print(header)
            print("-" * len(header))
            for i in range(f_cpu.shape[0]):
                row = abs_err[i]
                print(
                    f"{i:>8d}  {row[0]:>12.4e}  {row[1]:>12.4e}  "
                    f"{row[2]:>12.4e}  {node_l2[i]:>12.4e}"
                )
            print()

    if not step_maes:
        print("[ERROR] All step pairs had shape mismatches — nothing to report.",
              file=sys.stderr)
        sys.exit(1)

    # -----------------------------------------------------------------------
    # summary
    # -----------------------------------------------------------------------
    overall_mae = float(np.mean(step_maes))
    overall_mxe = float(np.max(step_max_errors))

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Steps compared   : {len(step_maes)}")
    print(f"  Nodes per step   : {node_count}")
    print(f"  Overall MAE      : {overall_mae:.6e}")
    print(f"  Peak node-L2 err : {overall_mxe:.6e}")
    print("=" * 60)

    # Flag obviously diverged steps (MAE > 100× the first step's MAE)
    if len(step_maes) > 1:
        baseline = step_maes[0] if step_maes[0] > 0 else 1.0
        bad = [common[i] for i, m in enumerate(step_maes) if m > 100.0 * baseline]
        if bad:
            print(
                f"\n[WARN] {len(bad)} step(s) have MAE > 100× the first step — "
                "simulation may be diverging in the CUDA version:"
            )
            for s in bad[:20]:
                print(f"       step {s:06d}  MAE = {step_maes[common.index(s)]:.4e}")
            if len(bad) > 20:
                print(f"       … and {len(bad) - 20} more")


if __name__ == "__main__":
    main()
