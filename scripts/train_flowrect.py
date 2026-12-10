#!/usr/bin/env python3
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flowrect.trainer import parse_args, train


class Tee:
    """Write Python output to both the terminal and the training log."""

    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, message):
        self.log.write(message)
        return self.console.write(message)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def main():
    args = parse_args()
    log_dir = Path(args.save_dir) / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "train.log").open("a", buffering=1, encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                train(args)
            except (Exception, KeyboardInterrupt):
                traceback.print_exc(file=log)
                raise


if __name__ == "__main__":
    main()
