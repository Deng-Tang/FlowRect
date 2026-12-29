#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from watermarks.generation import generate, parse_args
from watermarks.t2smark import T2SMarkAdapter


def main():
    generate(parse_args(), T2SMarkAdapter)


if __name__ == "__main__":
    main()
