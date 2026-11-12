import csv
import os
from datetime import datetime

import pandas as pd
import torch

# what should be the columns in the CSV file, in order, for logging experiment metrics default:
CSV_HEADER = [
    "experiment_name",
    "model_name",
    "data",
    "custom_rotated",
    "bounding_box_custom",
    "n_data",
    "test_perc",
    "train_label_dir",
    "eval_label_dir",
    "train_model",
    "train_epochs",
    "train_multiscale_training",
    "train_iou_thres",
    "train_conf_thres",
    "train_nms_thres",
    "train_checkpoint_epoch",
    "train_checkpoint_file",
    "SEED",
    "gpu",
    "current_time",
    "training_time",
    "ev_time",
    "k_cross_val",
    "n_not_annotated",
    "sens",
    "over_detecion_rate",
    "no_hit_point_rate",
    "ev_conf_thres",
    "ev_nms_thres",
    "accepted_dist",
    "new_class_count",
    "new_class_rate",
    "precision_loc",
    "recall_loc",
    "f1_loc",
    "sensitivity_loc",
    "specificity_loc",
    "tp_loc_count",
    "tp_count",
    "fp_count",
    "fn_count",
    "od_count",
    "nh_count",
    "manual_points",
    "predicted_points",
    "teen_ratio",
    "childish_ratio",
]


def ensure_csv_header(csv_path, csv_header):
    """
    Purpose:
      Ensure the metrics CSV file exists and begins with the expected column schema.
      This function is used before any logging begins so that the experiment log
      has a stable header and downstream aggregation will parse consistently.
    Standard procedure:
      - create the parent directory of csv_path when needed
      - inspect the existing CSV header if the file already exists
      - move the existing file to a backup when the schema differs
      - write the expected header row into csv_path
    Changes:
      - preserves previous log data to a backup file on schema mismatch
      - avoids accidentally appending rows under an incorrect header
    Inputs:
      - csv_path: path to the CSV log file
      - csv_header: ordered list of expected column names
    Prints:
      - backup message when an old CSV file is moved due to header mismatch
    Outputs:
      - writes the header row to csv_path and returns None
    """
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, "r", newline="") as file:
            old_header = next(csv.reader(file), [])
        if old_header == csv_header:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = csv_path.replace(".csv", f"_backup_{timestamp}.csv")
        os.replace(csv_path, backup_path)
        print(f"csv header changed, old file moved to {backup_path}")

    with open(csv_path, "w", newline="") as file:
        csv.writer(file).writerow(csv_header)

def get_logged_checkpoint_epochs(csv_path, cv_i, data_directory=None):
    """
    Purpose:
      Determine which checkpoint epochs have already been recorded for a given
      cross-validation fold. This allows the workflow to skip re-evaluating
      checkpoints that have already been logged.
    Standard procedure:
      - load the existing CSV log if present
      - filter rows by the requested k-fold value
      - optionally filter by dataset path when the same log contains multiple datasets
      - return the set of checkpoint epoch numbers that appear in the log
    Changes:
      - handles older log files that do not include the `data` column
      - returns an empty set instead of raising when the log file is missing or empty
    Inputs:
      - csv_path: path to the CSV log file
      - cv_i: cross-validation fold identifier to filter
      - data_directory: optional dataset path filter for multi-dataset logs
    Prints:
      - none
    Outputs:
      - a set of integers representing checkpoint epochs already logged
      - this set can be interpreted as the completed checkpoint evaluations for the fold
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return set()

    try:
        df = pd.read_csv(csv_path, usecols=["k_cross_val", "train_checkpoint_epoch", "data"])
    except ValueError:
        df = pd.read_csv(csv_path, usecols=["k_cross_val", "train_checkpoint_epoch"])

    if df.empty:
        return set()

    rows = df[df["k_cross_val"] == cv_i]
    if data_directory is not None and "data" in df.columns:
        rows = rows[rows["data"] == data_directory]
    if rows.empty:
        return set()

    return set(rows["train_checkpoint_epoch"].dropna().astype(int).tolist())

def append_metrics_row(csv_path, row_values):
    """
    Purpose:
      Persist a completed experiment evaluation row into the metrics log.
      Each row should represent one model checkpoint evaluation and must match
      the header ordering declared in CSV_HEADER.
    Standard procedure:
      - open the CSV file in append mode
      - write the supplied row values as a new record
      - leave CSV schema and row ordering responsibility to the caller
    Changes:
      - reduces coupling by accepting prepared values instead of constructing them here
      - avoids repeated schema logic in the training workflow
    Inputs:
      - csv_path: path to the CSV log file
      - row_values: ordered list of row values matching CSV_HEADER
    Prints:
      - none
    Outputs:
      - appends the provided row to csv_path and returns None
    """
    with open(csv_path, "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(row_values)


def write_cv_summary(csv_path):
    """
    Purpose:
      Generate a summarized CSV file that aggregates performance metrics by
      experiment, model, dataset, and checkpoint epoch. This summary is useful
      for comparing cross-validation folds and higher-level experiment results.
    Standard procedure:
      - read the full metrics log into a pandas DataFrame
      - compute mean values for numeric metrics grouped by key identifiers
      - count distinct cross-validation folds for each group
      - write the aggregated summary to a new file next to the original log
    Changes:
      - avoids manual spreadsheet aggregation by producing a dedicated summary file
      - retains the original detailed log for precise record keeping
    Inputs:
      - csv_path: path to the CSV log file
    Prints:
      - none
    Outputs:
      - writes a summary CSV file next to csv_path named *_cv_summary.csv
      - the summary file can be interpreted as the average performance per
        checkpoint epoch across folds, including fold counts
    """
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        return

    numeric_columns = [
        "n_data",
        "test_perc",
        "bounding_box_custom",
        "train_epochs",
        "train_iou_thres",
        "train_conf_thres",
        "train_nms_thres",
        "SEED",
        "n_not_annotated",
        "sens",
        "over_detecion_rate",
        "no_hit_point_rate",
        "ev_conf_thres",
        "ev_nms_thres",
        "accepted_dist",
        "new_class_count",
        "new_class_rate",
        "precision_loc",
        "recall_loc",
        "f1_loc",
        "sensitivity_loc",
        "specificity_loc",
        "tp_loc_count",
        "tp_count",
        "fp_count",
        "fn_count",
        "od_count",
        "nh_count",
        "manual_points",
        "predicted_points",
        "teen_ratio",
        "childish_ratio",
    ]

    summary_df = (
        df.groupby(
            [
                "experiment_name",
                "model_name",
                "data",
                "train_label_dir",
                "eval_label_dir",
                "train_model",
                "train_checkpoint_epoch",
            ],
            dropna=False,
        )[numeric_columns]
        .mean()
        .reset_index()
    )

    fold_counts = (
        df.groupby(
            ["experiment_name", "data", "train_checkpoint_epoch"],
            dropna=False,
        )["k_cross_val"]
        .nunique()
        .reset_index(name="n_cv_folds")
    )

    summary_df = summary_df.merge(
        fold_counts,
        on=["experiment_name", "data", "train_checkpoint_epoch"],
        how="left",
    )

    summary_path = csv_path.replace(".csv", "_cv_summary.csv")
    summary_df.to_csv(summary_path, index=False)


def format_duration(duration):
    """<details>
    <summary>Format an elapsed duration for experiment CSV logging.</summary>

    Purpose:
      Convert a timedelta object into a human-readable string representation
      of elapsed time in days, hours, minutes, and seconds.
    Standard procedure:
      - extract the total days from the timedelta object
      - compute remaining hours, minutes, and seconds from the remainder
      - format the components as a single string with standardized delimiters
    Method:
      Use datetime.timedelta days/seconds fields and divmod arithmetic to build
      the CSV-friendly string.
    Changes:
      - provides a consistent time format for training and evaluation logging
      - improves readability compared to raw timedelta representation
    Inputs:
      - duration: a datetime.timedelta object representing elapsed time
    Prints:
      - none
    Outputs:
      - a formatted string in the form "Xd/Yh/Zm/Ss" (e.g., "1d/2h/30m/45s")
    Previous names:
      - breakdown2_yolo.format_duration
    </details>"""
    days = duration.days
    hours, remainder = divmod(duration.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{days}d/{hours}h/{minutes}m/{seconds}s"


def get_gpu_name():
    """<details>
    <summary>Return the active CUDA GPU name for logging.</summary>

    Purpose:
      Retrieve the name of the GPU device currently being used, or "cpu"
      if GPU acceleration is not available. This is useful for logging
      hardware information alongside training results.
    Standard procedure:
      - check if CUDA (GPU support) is available on the system
      - if available, retrieve the name of the first GPU device
      - if not available, return "cpu" as the device identifier
    Method:
      Query torch.cuda availability and return torch's first device name or the
      literal "cpu".
    Changes:
      - centralizes GPU detection logic for consistent hardware reporting
      - avoids repeated CUDA availability checks throughout the codebase
    Inputs:
      - none
    Prints:
      - none
    Outputs:
      - a string containing the GPU device name (e.g., "NVIDIA GeForce RTX 3090")
        or "cpu" if no GPU is available
    Previous names:
      - breakdown2_yolo.get_gpu_name
    </details>"""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"
