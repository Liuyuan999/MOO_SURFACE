"""Build an incremental admission/ranking report for one development suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from surface.evaluation.development_report import build_development_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    args = parser.parse_args()
    print(build_development_report(args.suite))


if __name__ == "__main__":
    main()
