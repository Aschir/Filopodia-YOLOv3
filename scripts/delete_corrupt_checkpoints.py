#!/usr/bin/env python3
"""Delete PyTorch checkpoint files truncated before the ZIP central directory.

This targets the specific error:
    PytorchStreamReader failed reading zip archive: failed finding central directory

By default the script only reports matching files. Pass --delete to remove them.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.console_logging_f import display_path, log_info, log_verbose


DEFAULT_EXTENSIONS = (".pth", ".pt", ".ckpt")
ZIP_LOCAL_HEADER = b"PK\x03\x04"
ZIP_END_OF_CENTRAL_DIRECTORY = b"PK\x05\x06"
MAX_EOCD_SEARCH_BYTES = 65557


def has_zip_footer(path: Path) -> bool:
    """Return True when a ZIP/PyTorch archive has an end-of-central-directory record."""
    file_size = path.stat().st_size
    if file_size == 0:
        return False

    with path.open("rb") as file:
        file.seek(max(0, file_size - MAX_EOCD_SEARCH_BYTES))
        tail = file.read()

    return ZIP_END_OF_CENTRAL_DIRECTORY in tail


def resolve_input_path(path_value: Path) -> Path:
    """Resolve normal paths and Windows C:\\... paths when running under WSL."""
    text = str(path_value)
    windows_match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if windows_match:
        drive = windows_match.group(1).lower()
        rest = windows_match.group(2).replace("\\", "/")
        return (Path("/mnt") / drive / rest).resolve()
    return path_value.expanduser().resolve()


def starts_like_zip_checkpoint(path: Path) -> bool:
    """Return True when the file begins like a ZIP-based PyTorch checkpoint."""
    with path.open("rb") as file:
        return file.read(len(ZIP_LOCAL_HEADER)) == ZIP_LOCAL_HEADER


def is_central_directory_corrupt_checkpoint(path: Path, verbose: bool = False) -> bool:
    """Return True for ZIP-like checkpoints missing the ZIP central directory footer."""
    try:
        return starts_like_zip_checkpoint(path) and not has_zip_footer(path)
    except OSError as exc:
        log_verbose(f"[skip] Could not read {path}: {exc}", verbose=verbose)
        return False


def iter_checkpoint_files(root: Path, extensions: tuple[str, ...]):
    """Yield checkpoint files below root with the selected suffixes."""
    normalized_extensions = tuple(ext.lower() for ext in extensions)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in normalized_extensions:
            yield path


def delete_matching_checkpoints(root: Path, extensions: tuple[str, ...], delete: bool, verbose: bool = False) -> int:
    """Report or delete checkpoints that match the central-directory corruption pattern."""
    matches = []
    for checkpoint_path in iter_checkpoint_files(root, extensions):
        if is_central_directory_corrupt_checkpoint(checkpoint_path, verbose=verbose):
            matches.append(checkpoint_path)

    sizes = [(checkpoint_path, checkpoint_path.stat().st_size) for checkpoint_path in matches]
    total_size_mb = sum(size for _, size in sizes) / (1024 * 1024)
    action = "delete" if delete else "would delete"
    for checkpoint_path, size_bytes in sizes:
        size_mb = size_bytes / (1024 * 1024)
        log_verbose(
            f"[cleanup] {action}: {display_path(checkpoint_path, verbose=True)} ({size_mb:.2f} MB)",
            verbose=verbose,
        )

    for checkpoint_path, _ in sizes:
        if delete:
            checkpoint_path.unlink()

    if delete:
        log_info(f"[cleanup] deleted corrupt checkpoints: {len(matches)} files, {total_size_mb:.2f} MB")
    else:
        log_info(f"[cleanup] corrupt checkpoints: {len(matches)} files, {total_size_mb:.2f} MB | dry-run")

    return len(matches)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find PyTorch checkpoints that start like ZIP archives "
            "but miss the ZIP central directory, then optionally delete them."
        )
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory to scan recursively.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete matching files. Without this flag the script is a dry-run.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=list(DEFAULT_EXTENSIONS),
        help="Checkpoint suffixes to scan. Default: .pth .pt .ckpt",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each matching file with full path and size.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the corrupt-checkpoint cleanup command."""
    args = parse_args()
    root = resolve_input_path(args.directory)

    if not root.exists():
        raise SystemExit(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise SystemExit(f"Input path must be a directory: {root}")

    extensions = tuple(ext if ext.startswith(".") else f".{ext}" for ext in args.extensions)
    delete_matching_checkpoints(root, extensions, delete=args.delete, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
