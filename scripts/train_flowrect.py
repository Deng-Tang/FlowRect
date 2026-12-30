#!/usr/bin/env python3
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flowrect.trainer import parse_args, train


def main():
    args = parse_args()
    log_dir = Path(args.save_dir) / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "train.log").open("a", buffering=1, encoding="utf-8") as log:
        # Log training progress and concise error information.
        def report(message):
            print(message, file=log)
            print(message)

        try:
            train(args, report=report)
        except (Exception, KeyboardInterrupt) as error:
            print(type(error).__name__, file=log)
            for frame in traceback.extract_tb(error.__traceback__):
                print(f"  {Path(frame.filename).name}:{frame.lineno} in {frame.name}", file=log)
            raise


if __name__ == "__main__":
    main()
