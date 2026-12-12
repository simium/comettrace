"""Command-line entry point."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys


def _inspect(args: argparse.Namespace) -> int:
    from comettrace.fitsio import discover_fits, inspect_fits

    try:
        paths = discover_fits(args.input)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 3
    if not paths:
        print("No FITS files found", file=sys.stderr)
        return 3
    # Never overwrite an existing file, including an original FITS image.
    if args.output is not None and args.output.exists():
        print(f"Output already exists: {args.output}", file=sys.stderr)
        return 3
    records = []
    errors = []
    for path in paths:
        try:
            records.append(asdict(inspect_fits(path, hdu_index=args.hdu,
                                                assume_utc=args.assume_utc)))
        except Exception as exc:
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"{path}: {exc}", file=sys.stderr)
    report = {"schema_version": 1, "software_version": version("comettrace"),
              "observations": records, "errors": errors}
    if args.format == "json":
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    else:
        lines = []
        for record in records:
            timing = record["timing"]
            lines.append(f'{record["path"]}: {record["layout"]} {record["shape"]} '
                         f'{record["dtype"]}; WCS={record["wcs"]["status"]}; '
                         f'epoch={timing["effective_epoch_utc"] or "unknown"}')
        lines.append(f"Inspected {len(records)}/{len(paths)} files; {len(errors)} errors")
        output = "\n".join(lines) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
        except OSError as exc:
            print(f"Cannot write report: {exc}", file=sys.stderr)
            return 3
    return (6 if records else 3) if errors else 0


def _sequence(args: argparse.Namespace) -> int:
    from comettrace.sequence import analyze_report

    try:
        report = analyze_report(args.input, long_interval_s=args.long_interval_s)
        report["software_version"] = version("comettrace")
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"Sequence error: {exc}", file=sys.stderr)
        return 3
    return 0


def _ephemeris(args: argparse.Namespace) -> int:
    from comettrace.ephemeris import predict

    try:
        if args.output is not None and args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        report = predict(args.sequence, args.config, args.cache_dir, comet=args.comet,
                         record=args.record, allow_provisional=args.allow_provisional_epoch,
                         fetch=args.fetch)
        report["software_version"] = version("comettrace")
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"Ephemeris error: {exc}", file=sys.stderr)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Known comet measurement toolkit")
    parser.add_argument("--version", action="version", version=version("comettrace"))
    commands = parser.add_subparsers(dest="command")
    inspect = commands.add_parser("inspect", help="Inspect FITS metadata and pixel statistics")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("--hdu", type=int, default=0, help="Image HDU index (default: 0)")
    inspect.add_argument("--assume-utc", action="store_true", help="Assume UTC when TIMESYS is absent")
    inspect.add_argument("--format", choices=("text", "json"), default="text")
    inspect.add_argument("--output", type=Path, help="New report file (will not overwrite)")
    sequence = commands.add_parser("sequence", help="Analyze a selected acquisition from inspection JSON")
    sequence.add_argument("input", type=Path)
    sequence.add_argument("--long-interval-s", type=float, default=25.0,
                          help="Flag start-to-start intervals exceeding this threshold")
    sequence.add_argument("--output", type=Path, help="New JSON report (will not overwrite)")
    eph = commands.add_parser("ephemeris", help="Predict comet positions using JPL Horizons")
    eph.add_argument("--comet", required=True, help="Exact comet designation")
    eph.add_argument("--record", type=int, help="Explicit Horizons small-body record number")
    eph.add_argument("--sequence", required=True, type=Path)
    eph.add_argument("--config", type=Path, default=Path("config/observatory.local.toml"))
    eph.add_argument("--cache-dir", type=Path, default=Path(".cache/horizons"))
    eph.add_argument("--allow-provisional-epoch", action="store_true")
    eph.add_argument("--fetch", action="store_true", help="Authorize sending epochs and observer location to JPL")
    eph.add_argument("--output", type=Path, help="New JSON report (will not overwrite)")
    args = parser.parse_args(argv)
    if args.command == "ephemeris":
        return _ephemeris(args)
    if args.command == "sequence":
        return _sequence(args)
    if args.command == "inspect":
        if args.hdu < 0:
            parser.error("--hdu must be non-negative")
        return _inspect(args)
    parser.print_help()
    return 0
