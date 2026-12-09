"""Compare saved FP64 Jacobians with independent complex-step columns."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--convergence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = np.load(args.reference)
    columns = sorted(int(k) for k in reference.files if k != "acceleration")
    expected = np.column_stack([reference[str(k)] for k in columns])
    result = {
        "rtol": 1e-7,
        "atol": 2e-5,
        "reference_columns": columns,
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "comparisons": {},
    }
    for capture in args.captures:
        arrays = np.load(capture)
        n = expected.shape[0]
        entry = {
            "sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
            "primal_max_abs": float(
                np.max(np.abs(arrays["ad_value"][n:] - reference["acceleration"]))
            ),
        }
        for key in ("ad_jacfwd", "ad_jacrev", "custom_jacfwd", "custom_jacrev"):
            delta = np.abs(arrays[key][n:, columns] - expected)
            tolerance = result["atol"] + result["rtol"] * np.abs(expected)
            entry[key] = {
                "max_abs": float(delta.max()),
                "failures": int((delta > tolerance).sum()),
                "max_tolerance_ratio": float(np.max(delta / tolerance)),
            }
        result["comparisons"][capture.name] = entry
    if args.convergence:
        alternate = np.load(args.convergence)
        result["reference_convergence_max_abs"] = float(
            max(np.max(np.abs(reference[k] - alternate[k])) for k in alternate.files)
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["comparisons"], indent=2))


if __name__ == "__main__":
    main()
