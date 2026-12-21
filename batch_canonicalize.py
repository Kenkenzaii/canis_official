"""Recursively align GLB meshes and PLY/PCD point clouds, reusing one CANIS pipeline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from run import add_inference_arguments, build_runner


def discover(root, output):
    def on_error(error):
        raise error

    for directory, dirs, files in os.walk(root, onerror=on_error):
        directory = Path(directory)
        dirs[:] = [name for name in dirs if directory / name != output]
        for name in files:
            path = directory / name
            if path.suffix.lower() in {".glb", ".ply", ".pcd"} and path.is_file():
                yield path.relative_to(root)


def file_info(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def settings_id(args):
    checkpoints = Path(args.checkpoint_dir).resolve()
    weights = [file_info(p) for p in sorted(checkpoints.iterdir()) if p.suffix in {".json", ".safetensors"}]
    settings = [args.num_views, args.front_correction, args.shape_guidance, str(checkpoints), weights]
    return hashlib.sha256(Path(args.config).read_bytes() + json.dumps(settings).encode()).hexdigest()


def result_files(suffix):
    return (f"canonical{suffix}", "selected_view.png", "pose.json")


def completed(dest, signature):
    try:
        record = json.loads((dest / "complete.json").read_text())
        return record["signature"] == signature and all(
            0 < (dest / name).stat().st_size == record["sizes"][name] for name in result_files(dest.suffix))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def process(run_one, source, dest, signature):
    # Only mark a result complete after all three files have been exported successfully.
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        run_one(source, stage)
        files = result_files(source.suffix)
        sizes = {name: (stage / name).stat().st_size for name in files}
        if not all(sizes.values()):
            raise OSError("Empty output file")
        marker = "complete.json"
        (stage / marker).write_text(json.dumps({"signature": signature, "sizes": sizes}))
        (dest / marker).unlink(missing_ok=True)
        for name in (*files, marker):
            (stage / name).replace(dest / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    add_inference_arguments(parser)
    parser.add_argument("--overwrite", action="store_true", help="rerun even completed inputs")
    parser.add_argument("--dry_run", action="store_true", help="list inputs without loading CANIS or writing files")
    parser.add_argument("--shard", type=int, default=0, help="zero-based index of this worker")
    parser.add_argument("--num_shards", type=int, default=1, help="split sorted inputs across this many workers")
    args = parser.parse_args(argv)
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    if not root.is_dir():
        parser.error(f"Input directory does not exist: {root}")
    if root.is_relative_to(output):
        parser.error("The output directory cannot be the input directory or one of its parents.")
    if not 0 <= args.shard < args.num_shards:
        parser.error("Expected 0 <= shard < num_shards.")
    if not 1 <= args.num_views <= 12:
        parser.error("Expected 1 to 12 views.")
    inputs = sorted(discover(root, output))
    if not inputs:
        parser.error(f"No GLB, PLY or PCD inputs in {root}")
    inputs = inputs[args.shard::args.num_shards]
    print(f"Shard {args.shard + 1}/{args.num_shards}: {len(inputs)} inputs", flush=True)
    if args.dry_run:
        for relative in inputs:
            print(relative)
        return 0

    if not inputs:
        return 0
    settings = settings_id(args)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / f"failures-{args.shard}.jsonl"
    run_one = None
    saved = skipped = failed = 0
    start = monotonic()

    def record_error(log, relative, prefix, error):
        message = f"{type(error).__name__}: {error}"
        print(json.dumps({"input": str(relative), "error": message}), file=log, flush=True)
        print(f"{prefix} failed: {message}", flush=True)

    with log_path.open("w", encoding="utf-8") as log:
        for index, relative in enumerate(inputs, 1):
            source, dest = root / relative, output / relative
            prefix = f"[{index}/{len(inputs)}] {relative}"
            try:
                if not dest.resolve().is_relative_to(output):
                    raise ValueError("Output path escapes the output directory")
                signature = [settings, file_info(source)]
            except (OSError, ValueError) as error:
                failed += 1
                record_error(log, relative, prefix, error)
                continue

            if not args.overwrite and completed(dest, signature):
                skipped += 1
                continue
            if run_one is None:
                # Initialization errors affect every input. Stop instead of logging them per file.
                run_one = build_runner(args)
            try:
                process(run_one, source, dest, signature)
            except Exception as error:
                failed += 1
                record_error(log, relative, prefix, error)
            else:
                saved += 1
                eta = (monotonic() - start) * (len(inputs) - index) / index
                print(f"{prefix} saved, ETA {eta:.0f}s", flush=True)
    print(f"Saved {saved}, skipped {skipped}, failed {failed}.", flush=True)
    if failed:
        print(f"See {log_path}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
