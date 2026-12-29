#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from watermarks.generation import generate, parse_args
from watermarks.gaussian_shading import GaussianShadingAdapter


def main():
    generate(parse_args("Gaussian Shading", "gs"), GaussianShadingAdapter)


if __name__ == "__main__":
    main()
