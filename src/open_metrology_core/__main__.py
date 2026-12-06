"""Allow invoking the CLI via `python -m open_metrology_core`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
