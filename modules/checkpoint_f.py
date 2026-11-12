import os
import re
import shutil
from pathlib import Path


def _resolve_path(path_value):
    """<details>
    <summary>Resolve plain, repository-relative, and Windows-style paths.</summary>

    Inputs:
      - path_value: path-like value.
    Purpose:
      Normalize checkpoint paths that may come from notebooks or Windows exports.
    Method:
      Convert C:/... and C:\\... paths to /mnt/c/... on WSL; otherwise wrap the
      value in pathlib.Path.
    Printed output:
      - none
    Return value:
      - pathlib.Path for the supplied value.
    Previous names:
      - bo_eval_f._resolve_path, for checkpoint helper callers only.
    </details>"""
    text = str(path_value)
    windows_match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if windows_match:
        drive = windows_match.group(1).lower()
        rest = windows_match.group(2).replace("\\", "/")
        return Path("/mnt") / drive / rest
    return Path(text)


def checkpoint_epoch(checkpoint_path):
    """<details>
    <summary>Extract the epoch number from a YOLO checkpoint path.</summary>

    Inputs:
      - checkpoint_path: path to a checkpoint named like yolov3_ckpt_30.pth.
    Purpose:
      Provide one robust public parser for checkpoint epoch numbers.
    Method:
      Match the filename against the YOLO checkpoint pattern and return the
      captured integer epoch.
    Printed output:
      - none
    Return value:
      - epoch number as int.
    Previous names:
      - breakdown2_yolo.extract_checkpoint_epoch
      - bo_eval_f._checkpoint_epoch
    </details>"""
    filename = os.path.basename(str(checkpoint_path))
    match = re.search(r"yolov3_ckpt_(\d+)\.pth$", filename)
    if match is None:
        raise ValueError(f"Could not extract epoch from checkpoint path: {checkpoint_path}")
    return int(match.group(1))


def list_checkpoint_files(checkpoint_directory):
    """<details>
    <summary>List YOLO checkpoints sorted by epoch.</summary>

    Inputs:
      - checkpoint_directory: directory containing .pth checkpoint files.
    Purpose:
      Centralize checkpoint discovery for training and resume workflows.
    Method:
      Scan for *.pth files, keep files with parseable YOLO checkpoint epochs, and
      sort them by checkpoint_epoch().
    Printed output:
      - none
    Return value:
      - list of checkpoint path strings sorted by epoch.
    Previous names:
      - breakdown2_yolo.list_checkpoint_files
    </details>"""
    checkpoint_directory = _resolve_path(checkpoint_directory)
    if not checkpoint_directory.exists():
        return []

    checkpoint_files = []
    for checkpoint_path in checkpoint_directory.glob("*.pth"):
        try:
            checkpoint_epoch(checkpoint_path)
        except ValueError:
            continue
        checkpoint_files.append(str(checkpoint_path))

    return sorted(checkpoint_files, key=checkpoint_epoch)


def checkpoint_epoch_paths(
    checkpoint_dir,
    every_n_epochs=5,
    min_epoch=5,
    max_epoch=100,
    checkpoint_epochs=None,
):
    """<details>
    <summary>List requested checkpoint epochs with paths.</summary>

    Inputs:
      - checkpoint_dir: directory containing YOLO checkpoint files.
      - every_n_epochs: epoch interval used when checkpoint_epochs is omitted.
      - min_epoch: lowest epoch accepted when checkpoint_epochs is omitted.
      - max_epoch: highest epoch accepted when checkpoint_epochs is omitted.
      - checkpoint_epochs: optional explicit epoch allow-list.
    Purpose:
      Support BO evaluation across checkpoint curves with one shared listing
      helper.
    Method:
      Read checkpoint files, parse epochs, filter by explicit epochs or epoch
      grid, and sort records by epoch.
    Printed output:
      - none
    Return value:
      - list of (epoch, pathlib.Path) tuples sorted by epoch.
    Previous names:
      - bo_eval_f.checkpoint_epoch_paths
    </details>"""
    checkpoint_dir = _resolve_path(checkpoint_dir)
    requested_epochs = None if checkpoint_epochs is None else {int(epoch) for epoch in checkpoint_epochs}
    records = []

    for checkpoint_path in checkpoint_dir.glob("yolov3_ckpt_*.pth"):
        epoch = checkpoint_epoch(checkpoint_path)
        if requested_epochs is not None:
            if epoch not in requested_epochs:
                continue
        elif epoch < min_epoch or epoch > max_epoch or epoch % every_n_epochs != 0:
            continue
        records.append((epoch, checkpoint_path))

    records.sort(key=lambda item: item[0])
    return records


def expected_checkpoint_epochs(checkpoint_interval, epochs):
    """<details>
    <summary>Compute the checkpoint epochs expected from training.</summary>

    Inputs:
      - checkpoint_interval: interval passed to the trainer.
      - epochs: total number of training epochs.
    Purpose:
      Let resume and cleanup code know when all planned checkpoints were logged.
    Method:
      Return the inclusive interval grid used by the existing runner.
    Printed output:
      - none
    Return value:
      - list of expected epoch numbers.
    Previous names:
      - breakdown2_yolo.expected_checkpoint_epochs
    </details>"""
    return list(range(int(checkpoint_interval), int(epochs) + 1, int(checkpoint_interval)))


def checkpoint_has_zip_footer(checkpoint_path):
    """<details>
    <summary>Check whether a PyTorch checkpoint ZIP footer is present.</summary>

    Inputs:
      - checkpoint_path: path to a PyTorch checkpoint file.
    Purpose:
      Detect truncated checkpoints before torch.load/model loading fails.
    Method:
      Read the tail of the file and look for the ZIP end-of-central-directory
      marker used by modern PyTorch checkpoint files.
    Printed output:
      - none
    Return value:
      - True when the checkpoint appears readable, otherwise False.
    Previous names:
      - bo_eval_f.checkpoint_has_zip_footer
    </details>"""
    checkpoint_path = _resolve_path(checkpoint_path)
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        return False
    with open(checkpoint_path, "rb") as file:
        file.seek(max(0, checkpoint_path.stat().st_size - 65557))
        tail = file.read()
    return b"PK\x05\x06" in tail


def filter_readable_checkpoint_records(checkpoint_records, skip_unreadable=True):
    """<details>
    <summary>Split checkpoint records into readable and unreadable groups.</summary>

    Inputs:
      - checkpoint_records: iterable of (epoch, checkpoint_path) records.
      - skip_unreadable: when True, print warnings and skip unreadable files;
        when False, raise RuntimeError.
    Purpose:
      Protect checkpoint evaluation loops from truncated PyTorch files.
    Method:
      Check each record with checkpoint_has_zip_footer() and collect readable and
      unreadable records separately.
    Printed output:
      - warnings when unreadable checkpoints are skipped.
    Return value:
      - tuple of (readable_records, unreadable_records).
    Previous names:
      - bo_eval_f.filter_readable_checkpoint_records
    </details>"""
    readable_records = []
    unreadable_records = []

    for epoch, checkpoint_path in checkpoint_records:
        if checkpoint_has_zip_footer(checkpoint_path):
            readable_records.append((epoch, checkpoint_path))
        else:
            unreadable_records.append((epoch, checkpoint_path))

    if unreadable_records:
        details = ", ".join(f"{epoch}:{checkpoint_path}" for epoch, checkpoint_path in unreadable_records)
        message = (
            "Unreadable checkpoint(s) detected. PyTorch cannot load these because "
            f"the ZIP central directory is missing: {details}"
        )
        if skip_unreadable:
            print(f"[Warning] {message}")
            print("[Warning] Skipping unreadable checkpoints. Recopy or hydrate them if you need the full epoch curve.")
        else:
            raise RuntimeError(message)

    return readable_records, unreadable_records


# Inputs: run_output_dir, checkpoint_directory, epochs, resume_training, resume_checkpoint_path.
# Purpose: Pick the newest readable checkpoint for training resume.
# Printing: prints when an unreadable checkpoint is skipped.
# Output: returns (checkpoint_path, checkpoint_epoch, source_name), or (None, 0, None).
def choose_resume_checkpoint(
    run_output_dir,
    checkpoint_directory,
    epochs,
    resume_training=True,
    resume_checkpoint_path=None,
):
    if not resume_training:
        return None, 0, None

    if resume_checkpoint_path:
        if not os.path.exists(resume_checkpoint_path):
            raise FileNotFoundError(f"configured resume checkpoint not found: {resume_checkpoint_path}")
        if not checkpoint_has_zip_footer(resume_checkpoint_path):
            raise RuntimeError(f"configured resume checkpoint is unreadable: {resume_checkpoint_path}")
        return resume_checkpoint_path, checkpoint_epoch(resume_checkpoint_path), "configured path"

    candidates = []
    for source_name, directory in [
        ("active checkpoints", checkpoint_directory),
        ("archived run", run_output_dir),
    ]:
        for checkpoint_file in list_checkpoint_files(directory):
            epoch = checkpoint_epoch(checkpoint_file)
            if epoch <= int(epochs):
                candidates.append((epoch, checkpoint_file, source_name))

    candidates.sort(key=lambda item: item[0], reverse=True)

    for epoch, checkpoint_file, source_name in candidates:
        if checkpoint_has_zip_footer(checkpoint_file):
            return checkpoint_file, epoch, source_name
        print(f"skipping unreadable checkpoint for resume: {checkpoint_file}")

    return None, 0, None


def reset_checkpoint_directory(checkpoint_dir):
    """<details>
    <summary>Remove temporary checkpoint files from a directory.</summary>

    Inputs:
      - checkpoint_dir: directory to clean.
    Purpose:
      Start a fresh training run without stale .pth checkpoint files.
    Method:
      Create the directory when missing, then remove regular files ending in
      .pth.
    Printed output:
      - none
    Return value:
      - None.
    Previous names:
      - breakdown2_yolo.reset_checkpoint_directory
    </details>"""
    checkpoint_dir = _resolve_path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for checkpoint_path in checkpoint_dir.iterdir():
        if checkpoint_path.is_file() and checkpoint_path.name.endswith(".pth"):
            checkpoint_path.unlink()


def archive_checkpoints(checkpoint_dir, destination_dir):
    """<details>
    <summary>Move generated checkpoint artifacts into an experiment directory.</summary>

    Inputs:
      - checkpoint_dir: source directory used by the trainer.
      - destination_dir: experiment/fold directory that should receive files.
    Purpose:
      Preserve freshly generated checkpoints and runtime config files with the
      experiment fold that produced them.
    Method:
      Create the destination, move all regular files from checkpoint_dir there,
      and overwrite destination files with the same name.
    Printed output:
      - none
    Return value:
      - destination directory path as a string.
    Previous names:
      - breakdown2_yolo.archive_checkpoints
    </details>"""
    checkpoint_dir = _resolve_path(checkpoint_dir)
    destination_dir = _resolve_path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    for source in checkpoint_dir.iterdir():
        if not source.is_file():
            continue
        destination = destination_dir / source.name
        if destination.exists():
            destination.unlink()
        shutil.move(str(source), str(destination))

    return str(destination_dir)
