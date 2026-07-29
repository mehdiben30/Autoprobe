"""Materialise a benchmark's data locally and record its provenance.

Thin wrapper: the logic lives in the adapter so the CLI and the tests share it.

    python scripts/download_benchmarks.py --benchmark bfcl
"""

import argparse
import json
import sys

from autoprobe.adapters.bfcl import BfclUnavailableError, materialise_data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="bfcl", choices=["bfcl"])
    parser.add_argument("--data-dir", default="data/bfcl")
    arguments = parser.parse_args(argv)

    try:
        manifest = materialise_data(arguments.data_dir)
    except BfclUnavailableError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
