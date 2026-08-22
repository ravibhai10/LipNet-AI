"""Allow ``python -m pipeline ...`` to run the CLI."""

from pipeline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
