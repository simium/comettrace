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
                         fetch=args.fetch, frames_only=args.frames_only)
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


def _project(args: argparse.Namespace) -> int:
    from comettrace.astrometry.projection import project_report
    from astropy.wcs import NoConvergence

    try:
        paths = [p for p in (args.output, args.overlay, args.roi) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, full, roi = project_report(
            args.ephemeris, image_path=args.image, hdu_index=args.hdu,
            roi_radius=args.roi_radius, low=args.low_percentile,
            high=args.high_percentile, strength=args.asinh_strength,
            render=args.overlay is not None or args.roi is not None)
        report["software_version"] = version("comettrace")
        report["products"] = {"overlay": str(args.overlay) if args.overlay else None,
                              "roi": str(args.roi) if args.roi and roi is not None else None}
        if args.roi is not None and roi is None:
            print("Predicted position is outside the image; no ROI written", file=sys.stderr)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        for path, product in ((args.overlay, full), (args.roi, roi)):
            if path is not None and product is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    product.save(stream, format="PNG")
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Projection error: {exc}", file=sys.stderr)
        return 3
    return 0


def _background(args: argparse.Namespace) -> int:
    try:
        from comettrace.background import analyze_background, write_products, write_preview
    except ImportError as exc:
        print(f"Background dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    from astropy.wcs import NoConvergence

    try:
        paths = [p for p in (args.output, args.products, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, products, header = analyze_background(
            args.projection, image_path=args.image, box_size=args.box_size,
            filter_size=args.filter_size, source_sigma=args.source_sigma,
            dilation=args.dilation, protect_radius=args.protect_radius)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        from comettrace.fitsio import sha256_file
        if args.products is not None:
            write_products(args.products, products, header, report["image"]["sha256"])
            report["products"]["fits"] = {"path": str(args.products),
                                          "sha256": sha256_file(args.products)}
        if args.preview is not None:
            write_preview(args.preview, products)
            report["products"]["preview"] = {"path": str(args.preview),
                                             "sha256": sha256_file(args.preview),
                                             "stretch_rms_units": [-3, 8]}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Background error: {exc}", file=sys.stderr)
        return 3
    return 0


def _detect(args: argparse.Namespace) -> int:
    try:
        from comettrace.detection import analyze_detection
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Detection dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.overlay) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, preview = analyze_detection(
            args.background, maps_path=args.maps, search_radius=args.search_radius,
            control_radius=args.control_radius, scales=args.scales, threshold=args.threshold,
            max_candidates=args.max_candidates, render=args.overlay is not None)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if args.overlay is not None:
            args.overlay.parent.mkdir(parents=True, exist_ok=True)
            with args.overlay.open("xb") as stream:
                preview.save(stream, format="PNG")
            report["products"]["overlay"] = {"path": str(args.overlay),
                                              "sha256": sha256_file(args.overlay)}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Detection error: {exc}", file=sys.stderr)
        return 3
    return 0


def _vet(args: argparse.Namespace) -> int:
    try:
        from comettrace.vetting import analyze_vetting
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Vetting dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.montage) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, preview = analyze_vetting(
            args.detection, args.reference, detection_maps=args.detection_maps,
            reference_maps=args.reference_maps, match_radius=args.match_radius,
            control_radius=args.control_radius, threshold=args.threshold,
            render=args.montage is not None)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if args.montage is not None:
            args.montage.parent.mkdir(parents=True, exist_ok=True)
            with args.montage.open("xb") as stream:
                preview.save(stream, format="PNG")
            report["products"]["montage"] = {"path": str(args.montage),
                                              "sha256": sha256_file(args.montage)}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Vetting error: {exc}", file=sys.stderr)
        return 3
    return 0


def _diffuse(args: argparse.Namespace) -> int:
    try:
        from comettrace.diffuse import analyze_diffuse
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Diffuse dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, preview = analyze_diffuse(
            args.background, maps_path=args.maps, scales=args.scales,
            search_radius=args.search_radius, control_radius=args.control_radius,
            min_coverage=args.min_coverage, threshold=args.threshold,
            max_peaks=args.max_peaks, render=args.preview is not None)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if args.preview is not None:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            with args.preview.open("xb") as stream:
                preview.save(stream, format="PNG")
            report["products"]["preview"] = {"path": str(args.preview),
                                              "sha256": sha256_file(args.preview)}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Diffuse error: {exc}", file=sys.stderr)
        return 3
    return 0


def _inject(args: argparse.Namespace) -> int:
    try:
        from comettrace.injection import analyze_injection
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Injection dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        if args.output is not None and (args.output.exists() or args.output.is_symlink()):
            raise ValueError(f"Output already exists: {args.output}")
        report = analyze_injection(
            args.background, image_path=args.image, profiles=args.profiles,
            amplitudes=args.peak_rms, trials=args.trials, seed=args.seed,
            position_radius=args.position_radius, compact_control_radius=args.compact_control_radius,
            diffuse_control_radius=args.diffuse_control_radius, threshold=args.threshold)
        report["software_version"] = version("comettrace")
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Injection error: {exc}", file=sys.stderr)
        return 3
    return 0


def _register(args: argparse.Namespace) -> int:
    try:
        from comettrace.registration import analyze_registration, write_aligned, write_preview
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Registration dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.products, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, products, header = analyze_registration(
            args.reference, args.moving, reference_maps=args.reference_maps,
            moving_maps=args.moving_maps, match_radius=args.match_radius,
            star_threshold=args.star_threshold, exclude_radius=args.exclude_radius,
            seed=args.seed, max_p90=args.max_holdout_p90,
            render_maps=args.products is not None or args.preview is not None)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if products is not None:
            if args.products is not None:
                write_aligned(args.products, products, header, report)
                report["products"]["fits"] = {"path": str(args.products), "sha256": sha256_file(args.products)}
            if args.preview is not None:
                write_preview(args.preview, products, report)
                report["products"]["preview"] = {"path": str(args.preview), "sha256": sha256_file(args.preview)}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
        if report["fit"]["status"] != "accepted":
            print("Registration rejected by quality gates; no aligned products written", file=sys.stderr)
            return 3
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Registration error: {exc}", file=sys.stderr)
        return 3
    return 0


def _blink(args: argparse.Namespace) -> int:
    try:
        from comettrace.blink import analyze_blink, write_gif, write_html
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
        paths = [p for p in (args.output, args.html, args.report) if p is not None]
        if not paths:
            raise ValueError("Specify --output, --html or --report")
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, frames = analyze_blink(
            args.registration, aligned_path=args.aligned, region=args.region,
            margin=args.margin, contrast=args.contrast, low=args.low, high=args.high,
            interval_ms=args.interval_ms, markers=not args.no_markers)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        for key, path, writer in (("gif", args.output, write_gif), ("html", args.html, write_html)):
            if path is not None:
                writer(path, frames, report)
                report["products"][key] = {"path": str(path), "sha256": sha256_file(path)}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.report is None:
            print(output, end="")
        else:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except ImportError as exc:
        print(f"Blink dependencies unavailable: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Blink error: {exc}", file=sys.stderr)
        return 3
    return 0


def _difference(args: argparse.Namespace) -> int:
    try:
        from comettrace.difference import analyze_difference, write_products, write_preview
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Difference dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.products, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, products, header = analyze_difference(
            args.registration, aligned_path=args.aligned, control_radius=args.control_radius)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if products is not None:
            if args.products is not None:
                write_products(args.products, products, header, report)
                report["products"]["fits"] = {"path": str(args.products), "sha256": sha256_file(args.products)}
            if args.preview is not None:
                display = write_preview(args.preview, products, report)
                report["products"]["preview"] = {"path": str(args.preview),
                                                  "sha256": sha256_file(args.preview), **display}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
        if report["fit"]["status"] != "accepted":
            print("Difference model rejected by held-out quality checks; no products written", file=sys.stderr)
            return 3
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Difference error: {exc}", file=sys.stderr)
        return 3
    return 0


def _cometstack(args: argparse.Namespace) -> int:
    try:
        from comettrace.cometstack import analyze_cometstack, write_products, write_preview
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Comet stack dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.products, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, maps = analyze_cometstack(
            args.difference, matched_path=args.matched, radius=args.radius,
            control_radius=args.control_radius, weight_mode=args.weights)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if args.products is not None:
            write_products(args.products, maps, report)
            report["products"]["fits"] = {"path": str(args.products), "sha256": sha256_file(args.products)}
        if args.preview is not None:
            display = write_preview(args.preview, maps, report)
            report["products"]["preview"] = {"path": str(args.preview),
                                              "sha256": sha256_file(args.preview), **display}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Comet stack error: {exc}", file=sys.stderr)
        return 3
    return 0


def _signedstack(args: argparse.Namespace) -> int:
    try:
        from comettrace.signedstack import analyze_signedstack, write_products, write_preview
        from comettrace.fitsio import sha256_file
        from astropy.wcs import NoConvergence
    except ImportError as exc:
        print(f"Signed stack dependencies unavailable: {exc}; install .[science]", file=sys.stderr)
        return 3
    try:
        paths = [p for p in (args.output, args.products, args.preview) if p is not None]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Output paths must be distinct")
        for path in paths:
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        report, maps = analyze_signedstack(
            args.difference, matched_path=args.matched, radius=args.radius,
            control_radius=args.control_radius)
        report["software_version"] = version("comettrace")
        report["products"] = {}
        if args.products is not None:
            write_products(args.products, maps, report)
            report["products"]["fits"] = {"path": str(args.products), "sha256": sha256_file(args.products)}
        if args.preview is not None:
            display = write_preview(args.preview, maps, report)
            report["products"]["preview"] = {"path": str(args.preview),
                                              "sha256": sha256_file(args.preview), **display}
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NoConvergence) as exc:
        print(f"Signed stack error: {exc}", file=sys.stderr)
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
    epoch_mode = eph.add_mutually_exclusive_group()
    epoch_mode.add_argument("--allow-provisional-epoch", action="store_true")
    epoch_mode.add_argument("--frames-only", action="store_true",
                            help="Explicitly omit stack predictions; retain frame epochs and timing flags")
    eph.add_argument("--fetch", action="store_true", help="Authorize sending epochs and observer location to JPL")
    eph.add_argument("--output", type=Path, help="New JSON report (will not overwrite)")
    project = commands.add_parser("project", help="Project a stack ephemeris through its existing WCS")
    project.add_argument("--ephemeris", type=Path, required=True)
    project.add_argument("--image", type=Path, help="Override image path; SHA-256 must match")
    project.add_argument("--hdu", type=int, default=0, help="Image HDU index (default 0)")
    project.add_argument("--roi-radius", type=int, default=64)
    project.add_argument("--low-percentile", type=float, default=1)
    project.add_argument("--high-percentile", type=float, default=99.8)
    project.add_argument("--asinh-strength", type=float, default=10)
    project.add_argument("--output", type=Path, help="New JSON report")
    project.add_argument("--overlay", type=Path, help="New full-resolution PNG")
    project.add_argument("--roi", type=Path, help="New native-resolution ROI PNG")
    background = commands.add_parser("background", help="Model FITS background and empirical noise")
    background.add_argument("--projection", type=Path, required=True)
    background.add_argument("--image", type=Path, help="Override image path; SHA-256 must match")
    background.add_argument("--box-size", type=int, default=128)
    background.add_argument("--filter-size", type=int, default=3)
    background.add_argument("--source-sigma", type=float, default=5.0)
    background.add_argument("--dilation", type=int, default=3)
    background.add_argument("--protect-radius", type=int, default=16)
    background.add_argument("--output", type=Path, help="New JSON report")
    background.add_argument("--products", type=Path, help="New multi-extension FITS maps")
    background.add_argument("--preview", type=Path, help="New diagnostic PNG")
    detect = commands.add_parser("detect", help="Propose sources near predicted comet position")
    detect.add_argument("--background", type=Path, required=True)
    detect.add_argument("--maps", type=Path, help="Override background FITS path; SHA-256 must match")
    detect.add_argument("--search-radius", type=float, default=64)
    detect.add_argument("--control-radius", type=float, default=384)
    detect.add_argument("--scales", type=float, nargs="+", default=[1., 2., 4., 8.],
                        help="Gaussian standard deviations in pixels")
    detect.add_argument("--threshold", type=float, default=5.0,
                        help="Empirical filter score threshold, not Gaussian significance")
    detect.add_argument("--max-candidates", type=int, default=30)
    detect.add_argument("--output", type=Path, help="New JSON report")
    detect.add_argument("--overlay", type=Path, help="New annotated search-area PNG")
    vet = commands.add_parser("vet", help="Compare candidate sky positions against another epoch")
    vet.add_argument("--detection", type=Path, required=True)
    vet.add_argument("--reference", type=Path, required=True, help="Reference background JSON")
    vet.add_argument("--detection-maps", type=Path, help="Relocate detection FITS maps")
    vet.add_argument("--reference-maps", type=Path, help="Relocate reference FITS maps")
    vet.add_argument("--match-radius", type=float, default=3., help="Reference pixel radius")
    vet.add_argument("--control-radius", type=float, default=256.)
    vet.add_argument("--threshold", type=float, default=5., help="Empirical reference filter score")
    vet.add_argument("--output", type=Path, help="New vetting JSON")
    vet.add_argument("--montage", type=Path, help="New paired candidate PNG montage")
    diffuse = commands.add_parser("diffuse", help="Experimental source-masked diffuse emission search")
    diffuse.add_argument("--background", type=Path, required=True)
    diffuse.add_argument("--maps", type=Path, help="Relocate background FITS maps")
    diffuse.add_argument("--scales", type=float, nargs="+", default=[4., 8., 12.])
    diffuse.add_argument("--search-radius", type=float, default=64.)
    diffuse.add_argument("--control-radius", type=float, default=640.)
    diffuse.add_argument("--min-coverage", type=float, default=.6)
    diffuse.add_argument("--threshold", type=float, default=5.)
    diffuse.add_argument("--max-peaks", type=int, default=10)
    diffuse.add_argument("--output", type=Path, help="New JSON report")
    diffuse.add_argument("--preview", type=Path, help="New per-scale diagnostic PNG")
    inject = commands.add_parser("inject", help="Run paired synthetic source recovery experiments")
    inject.add_argument("--background", type=Path, required=True)
    inject.add_argument("--image", type=Path, help="Relocate original FITS; SHA-256 must match")
    inject.add_argument("--profiles", nargs="+", choices=("compact", "diffuse", "elongated"),
                        default=["compact", "diffuse", "elongated"])
    inject.add_argument("--peak-rms", type=float, nargs="+", default=[.5, 2., 8.])
    inject.add_argument("--trials", type=int, default=2, help="Positions per profile and amplitude")
    inject.add_argument("--seed", type=int, default=42)
    inject.add_argument("--position-radius", type=float, default=48.)
    inject.add_argument("--compact-control-radius", type=float, default=384.)
    inject.add_argument("--diffuse-control-radius", type=float, default=960.)
    inject.add_argument("--threshold", type=float, default=5.)
    inject.add_argument("--output", type=Path, help="New injection experiment JSON")
    register = commands.add_parser("register", help="Refine cross-night star alignment on reference grid")
    register.add_argument("--reference", type=Path, required=True, help="Reference background JSON")
    register.add_argument("--moving", type=Path, required=True, help="Moving background JSON")
    register.add_argument("--reference-maps", type=Path)
    register.add_argument("--moving-maps", type=Path)
    register.add_argument("--match-radius", type=float, default=5.)
    register.add_argument("--star-threshold", type=float, default=12.)
    register.add_argument("--exclude-radius", type=float, default=64.)
    register.add_argument("--seed", type=int, default=42)
    register.add_argument("--max-holdout-p90", type=float, default=1.5)
    register.add_argument("--output", type=Path, help="New registration JSON")
    register.add_argument("--products", type=Path, help="New aligned multi-extension FITS")
    register.add_argument("--preview", type=Path, help="New paired PNG")
    blink = commands.add_parser("blink", help="Visualize registered epochs offline")
    blink.add_argument("--registration", type=Path, required=True)
    blink.add_argument("--aligned", type=Path, help="Relocate aligned FITS product")
    blink.add_argument("--region", choices=("predictions", "full"), default="predictions")
    blink.add_argument("--margin", type=int, default=128)
    blink.add_argument("--contrast", choices=("normalized", "fixed"), default="normalized")
    blink.add_argument("--low", type=float, default=-3.)
    blink.add_argument("--high", type=float, default=8.)
    blink.add_argument("--interval-ms", type=int, default=700)
    blink.add_argument("--no-markers", action="store_true")
    blink.add_argument("--output", type=Path, help="New animated GIF")
    blink.add_argument("--html", type=Path, help="New self-contained HTML viewer")
    blink.add_argument("--report", type=Path, help="New JSON provenance report")
    difference = commands.add_parser("difference", help="Experimental PSF-matched signed difference imaging")
    difference.add_argument("--registration", type=Path, required=True)
    difference.add_argument("--aligned", type=Path, help="Relocate aligned FITS product")
    difference.add_argument("--control-radius", type=int, default=384)
    difference.add_argument("--output", type=Path, help="New difference JSON report")
    difference.add_argument("--products", type=Path, help="New difference FITS maps")
    difference.add_argument("--preview", type=Path, help="New signed difference PNG")
    cometstack = commands.add_parser("cometstack", help="Combine two matched nights in predicted comet coordinates")
    cometstack.add_argument("--difference", type=Path, required=True, help="Accepted difference JSON")
    cometstack.add_argument("--matched", type=Path, help="Relocate matched FITS product")
    cometstack.add_argument("--radius", type=int, default=128)
    cometstack.add_argument("--control-radius", type=int, default=384)
    cometstack.add_argument("--weights", choices=("equal", "empirical"), default="equal")
    cometstack.add_argument("--output", type=Path, help="New comet stack JSON")
    cometstack.add_argument("--products", type=Path, help="New comet-centered FITS")
    cometstack.add_argument("--preview", type=Path, help="New three-panel PNG")
    signedstack = commands.add_parser("signedstack", help="Combine opposite-sign comet difference cutouts")
    signedstack.add_argument("--difference", type=Path, required=True)
    signedstack.add_argument("--matched", type=Path, help="Relocate matched FITS product")
    signedstack.add_argument("--radius", type=int, default=128)
    signedstack.add_argument("--control-radius", type=int, default=384)
    signedstack.add_argument("--output", type=Path, help="New signed stack JSON")
    signedstack.add_argument("--products", type=Path, help="New signed stack FITS")
    signedstack.add_argument("--preview", type=Path, help="New three-panel PNG")
    args = parser.parse_args(argv)
    if args.command == "signedstack":
        return _signedstack(args)
    if args.command == "cometstack":
        return _cometstack(args)
    if args.command == "difference":
        return _difference(args)
    if args.command == "blink":
        return _blink(args)
    if args.command == "register":
        return _register(args)
    if args.command == "inject":
        return _inject(args)
    if args.command == "diffuse":
        return _diffuse(args)
    if args.command == "vet":
        return _vet(args)
    if args.command == "detect":
        return _detect(args)
    if args.command == "background":
        return _background(args)
    if args.command == "project":
        return _project(args)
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
