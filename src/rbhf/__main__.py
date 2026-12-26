"""Allow the same command-line interface via python -m rbhf."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
