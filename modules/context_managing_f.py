import os
import shutil
import sys
from contextlib import contextmanager


@contextmanager
def temporary_argv(argv):
    """<details>
    <summary>Temporarily replace command-line arguments.</summary>

    Inputs:
      - argv: list of strings to expose through sys.argv while the context runs.
    Purpose:
      Let in-process training code read a controlled argument list.
    Method:
      Copy the current sys.argv, assign argv for the context body, and restore the
      original value in finally.
    Printed output:
      - none
    Return value:
      - yields control as a context manager.
    Previous names:
      - breakdown2_yolo.temporary_argv
    </details>"""
    old_argv = sys.argv[:]
    sys.argv = argv
    try:
        yield
    finally:
        sys.argv = old_argv


@contextmanager
def temporary_training_labels(train_label_dir, default_label_dir, backup_suffix="_runtime_backup"):
    """<details>
    <summary>Temporarily swap the active YOLO training labels.</summary>

    Inputs:
      - train_label_dir: source label directory for the current experiment.
      - default_label_dir: label directory expected by the training config.
      - backup_suffix: suffix used for the temporary backup directory.
    Purpose:
      Train with one-class or two-class labels without permanently replacing the
      dataset's default label directory.
    Method:
      If the directories differ, move the default labels to a backup, copy the
      training labels into the default location, then restore the original state
      in finally.
    Printed output:
      - none
    Return value:
      - yields control as a context manager.
    Previous names:
      - breakdown2_yolo.activate_training_labels
      - breakdown2_yolo.restore_default_labels
    Future additions:
      - temporary config switching
      - temporary environment changes
      - other restore-in-finally helpers
    </details>"""
    backup_dir = ""
    swapped = False
    try:
        if os.path.abspath(train_label_dir) == os.path.abspath(default_label_dir):
            yield
            return

        backup_dir = default_label_dir + backup_suffix

        if os.path.exists(backup_dir):
            shutil.rmtree(backup_dir)

        if os.path.exists(default_label_dir):
            os.rename(default_label_dir, backup_dir)
            swapped = True

        shutil.copytree(train_label_dir, default_label_dir)

        yield
    finally:
        if backup_dir and os.path.exists(default_label_dir):
            shutil.rmtree(default_label_dir)

        if swapped and backup_dir and os.path.exists(backup_dir):
            os.rename(backup_dir, default_label_dir)
