"""Initial CLI entry point; scientific commands are not implemented yet."""
import argparse
from importlib.metadata import version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Known comet measurement toolkit")
    parser.add_argument("--version", action="version", version=version("comettrace"))
    parser.parse_args(argv)
    parser.print_help()
    return 0
