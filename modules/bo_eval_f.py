# Bayesian optimisation helper functions exported from yolov3_optimisation.ipynb.
# These functions expect the notebook BO state variables to exist in globals().

import csv
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import optuna
import pandas as pd

if __package__:
    from . import yolo_optimisation_f as yolo_eval
    from .checkpoint_f import (
        checkpoint_epoch,
        checkpoint_epoch_paths,
        filter_readable_checkpoint_records,
    )
    from .console_logging_f import (
        display_path,
        finish_progress_line,
        fmt4,
        log_info,
        log_progress,
        log_success,
        log_verbose,
    )
else:
    import yolo_optimisation_f as yolo_eval
    from checkpoint_f import (
        checkpoint_epoch,
        checkpoint_epoch_paths,
        filter_readable_checkpoint_records,
    )
    from console_logging_f import (
        display_path,
        finish_progress_line,
        fmt4,
        log_info,
        log_progress,
        log_success,
        log_verbose,
    )
from pytorchyolo import models

bo_beta = 0.95

bo_objective_components = [
    {"metric": "Fb_loc", "weight": 0.5, "beta": bo_beta},
    {"metric": "macro_Fb", "weight": 0.5, "beta": bo_beta},
]

bo_performance_metric = "0p5_Fb_loc_beta_0p8_plus_0p5_macro_Fb_beta_0p8"

n_trials = 30

bo_threshold_decimals = 4

bo_threshold_scale = 10 ** bo_threshold_decimals

bo_conf_param_name = f"conf_thres_{bo_threshold_decimals}dp"

bo_nms_param_name = f"nms_thres_{bo_threshold_decimals}dp"

bo_conf_thres_min = 0.001

bo_conf_thres_max = 0.5

bo_nms_thres_min = 0.05

bo_nms_thres_max = 0.7

bo_starting_entry = {"conf_thres": 0.0506, "nms_thres": 0.1492}

bo_study_name = f"evaluation_thresholds_{bo_performance_metric}_beta_{str(bo_beta).replace('.', 'p')}_{bo_threshold_decimals}dp"

# Inputs: storage_url.
# Purpose: Resolve the default Optuna BO storage path even if notebook cells were run out of order.
# Printing: does not print.
# Output: returns a storage URL.
def _default_bo_storage_url(storage_url=None):
    if storage_url is not None:
        return storage_url
    study_db_path = globals().get(
        "study_db",
        os.path.join("./optuna/yolo_threshold_search/results", "optuna_study.db"),
    )
    return f"sqlite:///{study_db_path}"


# Inputs: verbose.
# Purpose: Keep Optuna console output compact by default and restore INFO logs on demand.
# Printing: does not print.
# Output: no explicit return value.
def _set_bo_console_verbosity(verbose=False):
    optuna.logging.set_verbosity(optuna.logging.INFO if verbose else optuna.logging.WARNING)

# Inputs: storage_url.
# Purpose: Helper used by this workflow.
# Printing: prints status/messages.
# Output: returns a value.
def list_bo_studies(storage_url=None):
    storage_url = _default_bo_storage_url(storage_url)
    studies = optuna.study.get_all_study_summaries(storage=storage_url)
    for study_summary in studies:
        log_info(f"{study_summary.study_name} {study_summary.n_trials}")
    return studies

# Inputs: study_name, storage_url, clear_loaded_study.
# Purpose: Delete only the Optuna threshold-search trials; raw_prediction_cache stays untouched.
# Printing: prints status/messages.
# Output: returns a value.
def reset_bo_trials(study_name=None, storage_url=None, clear_loaded_study=True):
    """Delete only the Optuna threshold-search trials; raw_prediction_cache stays untouched."""
    storage_url = _default_bo_storage_url(storage_url)
    study_name = study_name or globals().get("bo_study_name")
    if study_name is None:
        raise RuntimeError("Pass study_name explicitly or run the BO configuration cell first.")

    available_names = [
        study_summary.study_name
        for study_summary in optuna.study.get_all_study_summaries(storage=storage_url)
    ]
    if study_name not in available_names:
        log_info(f"Study {study_name!r} not found. Nothing deleted.")
        return False

    optuna.delete_study(study_name=study_name, storage=storage_url)
    if clear_loaded_study and "study" in globals():
        del globals()["study"]
    log_info(f"Deleted Optuna study {study_name!r}. Raw prediction cache was not changed.")
    return True

# Inputs: beta.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _bo_beta_key(beta):
    return str(float(beta)).replace(".", "p")

# Inputs: dataset_stats, beta.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def _bo_class_metric_values(dataset_stats, beta):
    if not dataset_stats.class_assign and not dataset_stats.pred_class_counts:
        return {
            "micro_Fb": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_Fb": 0.0,
            "weighted_macro_precision": 0.0,
            "weighted_macro_recall": 0.0,
            "weighted_macro_Fb": 0.0,
            "assignment_weighted_macro_Fb": 0.0,
        }

    class_metrics = dataset_stats.class_assign_eval(beta=beta)
    f_key = f"F{beta}"
    return {
        "micro_Fb": float(class_metrics["__micro__"][f_key]),
        "macro_precision": float(class_metrics["__macro__"]["precision"]),
        "macro_recall": float(class_metrics["__macro__"]["recall"]),
        "macro_Fb": float(class_metrics["__macro__"][f_key]),
        "weighted_macro_precision": float(class_metrics["__weighted_macro__"]["precision"]),
        "weighted_macro_recall": float(class_metrics["__weighted_macro__"]["recall"]),
        "weighted_macro_Fb": float(class_metrics["__weighted_macro__"][f_key]),
        "assignment_weighted_macro_Fb": float(class_metrics["__weighted_macro__"][f_key]),
    }

# Inputs: dataset_stats, beta.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def bo_metric_values(dataset_stats, beta):
    metrics = dataset_stats.compute_metrics(beta=beta)
    metric_values = {
        "Precision_loc": float(metrics["Precision_loc"]),
        "Recall_loc": float(metrics["Recall_loc"]),
        "F1_loc": float(metrics["F1_loc"]),
        "Fb_loc": float(metrics["Fb_loc"]),
    }
    metric_values.update(_bo_class_metric_values(dataset_stats, beta=beta))
    return metric_values

# Inputs: dataset_stats, beta.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def bo_weighted_macro_fb(dataset_stats, beta=0.5):
    values = bo_metric_values(dataset_stats, beta=beta)
    return values["weighted_macro_precision"], values["weighted_macro_recall"], values["weighted_macro_Fb"]

# Inputs: dataset_stats, metrics, beta.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def select_bo_metric(dataset_stats, metrics=None, beta=None):
    objective_value = 0.0
    merged_metric_values = {}
    component_values = {}

    for component in bo_objective_components:
        metric_name = component["metric"]
        weight = float(component.get("weight", 1.0))
        component_beta = float(component.get("beta", beta if beta is not None else bo_beta))
        values = bo_metric_values(dataset_stats, beta=component_beta)

        if metric_name not in values:
            available = ", ".join(sorted(values))
            raise ValueError(f"Unknown BO objective metric '{metric_name}'. Available metrics: {available}")

        value = float(values[metric_name])
        objective_value += weight * value
        component_key = f"{metric_name}_beta_{_bo_beta_key(component_beta)}"
        component_values[component_key] = value

        if component_beta == bo_beta:
            merged_metric_values.update(values)

    if not merged_metric_values:
        merged_metric_values.update(bo_metric_values(dataset_stats, beta=bo_beta))

    merged_metric_values.update(component_values)
    merged_metric_values["objective_value"] = float(objective_value)
    return float(objective_value), merged_metric_values

# Inputs: value.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def round_bo_value(value):
    return round(float(value), bo_threshold_decimals)


# Inputs: namespace.
# Purpose: Resolve the live notebook/script namespace used for legacy BO state.
# Printing: does not print.
# Output: returns a globals-like dictionary.
def _runtime_namespace(namespace=None):
    if namespace is not None:
        return namespace
    main_module = sys.modules.get("__main__")
    return {} if main_module is None else vars(main_module)


# Inputs: name, namespace.
# Purpose: Read BO state from this module first, then from the notebook/script namespace.
# Printing: does not print.
# Output: returns a value or None.
def _bo_state_value(name, namespace=None):
    if name in globals():
        return globals()[name]
    runtime_namespace = _runtime_namespace(namespace)
    return runtime_namespace.get(name)


# Inputs: raw_prediction_cache, ground_truth_cache, accepted_distance.
# Purpose: Explicitly install legacy single-checkpoint BO state into bo_eval_f.py.
# Printing: does not print.
# Output: no explicit return value.
def set_bo_runtime_state(raw_prediction_cache, ground_truth_cache, accepted_distance):
    globals()["raw_prediction_cache"] = raw_prediction_cache
    globals()["ground_truth_cache"] = ground_truth_cache
    globals()["accepted_distance"] = accepted_distance


# Inputs: namespace.
# Purpose: Copy legacy BO state from a notebook/script namespace into bo_eval_f.py.
# Printing: does not print.
# Output: returns the copied state dictionary.
def sync_bo_runtime_state(namespace=None):
    runtime_namespace = _runtime_namespace(namespace)
    required_names = ("raw_prediction_cache", "ground_truth_cache", "accepted_distance")
    missing_names = [name for name in required_names if name not in runtime_namespace]
    if missing_names:
        raise RuntimeError(
            "Missing required BO runtime state: "
            + ", ".join(missing_names)
            + ". Run the raw prediction cache cell first, or pass the values to set_bo_runtime_state()."
        )

    set_bo_runtime_state(
        runtime_namespace["raw_prediction_cache"],
        runtime_namespace["ground_truth_cache"],
        runtime_namespace["accepted_distance"],
    )
    return {name: globals()[name] for name in required_names}


# Inputs: namespace.
# Purpose: Validate and return legacy BO runtime state for objective().
# Printing: does not print.
# Output: returns prediction cache, ground-truth cache, and accepted distance.
def require_bo_runtime_state(namespace=None):
    prediction_cache = _bo_state_value("raw_prediction_cache", namespace=namespace)
    gt_cache = _bo_state_value("ground_truth_cache", namespace=namespace)
    distance_threshold = _bo_state_value("accepted_distance", namespace=namespace)
    missing_state = [
        name
        for name, value in {
            "raw_prediction_cache": prediction_cache,
            "ground_truth_cache": gt_cache,
            "accepted_distance": distance_threshold,
        }.items()
        if value is None
    ]
    if missing_state:
        raise RuntimeError(
            "Missing required BO runtime state: "
            + ", ".join(missing_state)
            + ". Run the raw prediction cache cell first, or call "
            "bo_eval_f.set_bo_runtime_state(raw_prediction_cache, ground_truth_cache, accepted_distance)."
        )
    if not prediction_cache:
        raise RuntimeError("raw_prediction_cache is empty. Run the raw prediction cache cell first.")
    return prediction_cache, gt_cache, distance_threshold


# Inputs: candidate.
# Purpose: Format a previous best threshold candidate for console output.
# Printing: does not print.
# Output: returns a string.
def _format_bo_candidate(candidate):
    return (
        f"obj={fmt4(candidate['objective_value'])}, "
        f"conf={fmt4(candidate['conf_thres'])}, "
        f"nms={fmt4(candidate['nms_thres'])}"
    )


# Inputs: rows.
# Purpose: Convert common BO diagnostic row containers into dictionaries.
# Printing: does not print.
# Output: returns a list of dictionaries.
def _bo_diagnostic_rows(rows):
    if rows is None:
        return []
    if isinstance(rows, pd.DataFrame):
        return rows.to_dict("records")
    return [row.to_dict() if hasattr(row, "to_dict") else dict(row) for row in rows]


# Inputs: value.
# Purpose: Identify empty diagnostic table values.
# Printing: does not print.
# Output: returns True when value should render as empty.
def _is_empty_bo_value(value):
    if value is None:
        return True
    if isinstance(value, str) and value == "":
        return True
    try:
        is_missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(is_missing, (bool, np.bool_)):
        return bool(is_missing)
    return False


# Inputs: row, keys, default.
# Purpose: Read the first available diagnostic value from a row.
# Printing: does not print.
# Output: returns a value.
def _first_bo_value(row, keys, default=""):
    if isinstance(keys, str):
        keys = (keys,)
    for key in keys:
        if key in row and not _is_empty_bo_value(row[key]):
            return row[key]
    return default


# Inputs: value, formatter, row.
# Purpose: Format one generic BO diagnostics table value.
# Printing: does not print.
# Output: returns a string.
def _format_bo_diagnostic_value(value, formatter="str", row=None):
    if _is_empty_bo_value(value):
        return ""
    if callable(formatter):
        return str(formatter(value, row))
    if formatter == "float4":
        return fmt4(value)
    if formatter == "int":
        return str(int(value))
    return str(value)


# Inputs: row, trial_keys, source_keys.
# Purpose: Build a compact source label for BO diagnostics.
# Printing: does not print.
# Output: returns a string.
def _bo_source_value(row, trial_keys=("best_trial_number", "trial_number"), source_keys=("source", "trial_source")):
    source = _first_bo_value(row, source_keys)
    if source:
        return str(source)
    trial_number = _first_bo_value(row, trial_keys)
    return "" if trial_number == "" else f"trial {int(trial_number)}"


# Inputs: row, column.
# Purpose: Render one configured BO diagnostics table cell.
# Printing: does not print.
# Output: returns a string.
def _bo_diagnostic_cell(row, column):
    if "value" in column:
        value = column["value"](row) if callable(column["value"]) else column["value"]
    elif column.get("formatter") == "source":
        value = _bo_source_value(
            row,
            trial_keys=column.get("trial_keys", ("best_trial_number", "trial_number")),
            source_keys=column.get("source_keys", ("source", "trial_source")),
        )
    else:
        value = _first_bo_value(row, column.get("keys", column.get("key", column["label"])))
    formatter = "str" if column.get("formatter") == "source" else column.get("formatter", "str")
    return _format_bo_diagnostic_value(value, formatter=formatter, row=row)


# Inputs: objective_keys, conf_keys, nms_keys, epoch_keys, source_trial_keys.
# Purpose: Build reusable default columns for threshold BO diagnostics.
# Printing: does not print.
# Output: returns a list of column specs.
def threshold_bo_diagnostic_columns(
    objective_keys=("best_objective_value", "objective_value"),
    conf_keys=("best_conf_thres", "eval_conf_thres", "conf_thres"),
    nms_keys=("best_nms_thres", "eval_nms_thres", "nms_thres"),
    epoch_keys=("checkpoint_epoch", "epoch"),
    source_trial_keys=("best_trial_number", "trial_number"),
):
    return [
        {"label": "epoch", "keys": epoch_keys, "formatter": "int", "width": 7},
        {"label": "best_obj", "keys": objective_keys, "formatter": "float4", "width": 10},
        {"label": "conf", "keys": conf_keys, "formatter": "float4", "width": 8},
        {"label": "nms", "keys": nms_keys, "formatter": "float4", "width": 7},
        {"label": "source", "formatter": "source", "trial_keys": source_trial_keys, "width": 6},
    ]


# Inputs: rows, columns, best_key, current_best_label.
# Purpose: Print a compact, reusable BO diagnostics table.
# Printing: prints table lines.
# Output: returns the best row dictionary or None.
def log_bo_diagnostics_table(
    rows,
    columns=None,
    best_key=("best_objective_value", "objective_value"),
    best_mode="max",
    current_best_label="current best",
    summary_fields=None,
):
    rows = _bo_diagnostic_rows(rows)
    if not rows:
        return
    columns = columns or threshold_bo_diagnostic_columns()

    header = "  ".join(f"{column['label']:<{column.get('width', len(column['label']))}}" for column in columns)
    divider = "  ".join("-" * max(len(column["label"]), column.get("width", len(column["label"]))) for column in columns)
    log_info(header.rstrip())
    log_info(divider.rstrip())

    for row in rows:
        log_info(
            "  ".join(
                f"{_bo_diagnostic_cell(row, column):<{column.get('width', len(column['label']))}}"
                for column in columns
            ).rstrip()
        )

    best_selector = min if best_mode == "min" else max
    current_best = best_selector(rows, key=lambda row: float(_first_bo_value(row, best_key, 0.0)))
    if current_best_label:
        if summary_fields is None:
            summary_fields = [
                ("epoch", ("checkpoint_epoch", "epoch"), "int"),
                ("obj", best_key, "float4"),
                ("conf", ("best_conf_thres", "eval_conf_thres", "conf_thres"), "float4"),
                ("nms", ("best_nms_thres", "eval_nms_thres", "nms_thres"), "float4"),
            ]
        summary_parts = []
        for label, keys, formatter in summary_fields:
            value = _first_bo_value(current_best, keys)
            if not _is_empty_bo_value(value):
                formatted_value = _format_bo_diagnostic_value(value, formatter=formatter, row=current_best)
                if label == "epoch":
                    summary_parts.append(f"epoch {formatted_value}")
                else:
                    summary_parts.append(f"{label}={formatted_value}")
        log_info(f"{current_best_label}: " + " | ".join(summary_parts))
    return current_best


# Inputs: rows, total, objective_key, conf_key, nms_key, best_mode.
# Purpose: Print a compact reusable BO trial progress update.
# Printing: prints an overwritable progress line.
# Output: returns the current best row dictionary.
def log_bo_trial_progress(
    rows,
    total,
    objective_key=("objective_value", "best_objective_value"),
    conf_key=("eval_conf_thres", "best_conf_thres", "conf_thres"),
    nms_key=("eval_nms_thres", "best_nms_thres", "nms_thres"),
    best_mode="max",
    label="trial",
):
    rows = _bo_diagnostic_rows(rows)
    best_selector = min if best_mode == "min" else max
    best_row = best_selector(rows, key=lambda row: float(_first_bo_value(row, objective_key, 0.0)))
    log_progress(
        f"{label} {len(rows)}/{total} | "
        f"best={fmt4(_first_bo_value(best_row, objective_key, 0.0))} | "
        f"conf={fmt4(_first_bo_value(best_row, conf_key, 0.0))} | "
        f"nms={fmt4(_first_bo_value(best_row, nms_key, 0.0))}"
    )
    return best_row

# Inputs: trial.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def objective(trial):
    prediction_cache, gt_cache, distance_threshold = require_bo_runtime_state()

    conf_thres = trial.suggest_int(bo_conf_param_name, int(bo_conf_thres_min * bo_threshold_scale), int(bo_conf_thres_max * bo_threshold_scale), log=True) / bo_threshold_scale
    nms_thres = trial.suggest_int(bo_nms_param_name, int(bo_nms_thres_min * bo_threshold_scale), int(bo_nms_thres_max * bo_threshold_scale)) / bo_threshold_scale

    dataset_stats = yolo_eval.statistix()

    for filename, raw_prediction_record in prediction_cache.items():
        pred_labels = yolo_eval.filter_from_raw(
            raw_prediction_record,
            ev_conf_thres=conf_thres,
            ev_nms_thres=nms_thres,
        )

        pic_stats, _ = yolo_eval.evaluate_prediction(
            gt_cache[filename],
            pred_labels,
            accepted_distance=distance_threshold,
            definitions=False,
            filename=filename,
            print_results=False,
            fast=True,
            image_shape=raw_prediction_record["image_shape"],
        )

        if pic_stats is not None:
            dataset_stats.add_pic(pic_stats)

    metrics = dataset_stats.compute_metrics(beta=bo_beta)
    objective_value, metric_values = select_bo_metric(dataset_stats, metrics, beta=bo_beta)
    objective_value = round_bo_value(objective_value)

    trial.set_user_attr("loc_precision", round_bo_value(metrics["Precision_loc"]))
    trial.set_user_attr("loc_recall", round_bo_value(metrics["Recall_loc"]))
    trial.set_user_attr("loc_f1", round_bo_value(metrics["F1_loc"]))
    trial.set_user_attr("loc_fb", round_bo_value(metrics["Fb_loc"]))
    trial.set_user_attr("micro_fb", round_bo_value(metric_values.get("micro_Fb", 0)))
    trial.set_user_attr("macro_fb", round_bo_value(metric_values.get("macro_Fb", 0)))
    trial.set_user_attr("macro_precision", round_bo_value(metric_values.get("macro_precision", 0)))
    trial.set_user_attr("macro_recall", round_bo_value(metric_values.get("macro_recall", 0)))
    trial.set_user_attr("weighted_macro_fb", round_bo_value(metric_values.get("weighted_macro_Fb", 0)))
    trial.set_user_attr("weighted_macro_precision", round_bo_value(metric_values.get("weighted_macro_precision", 0)))
    trial.set_user_attr("weighted_macro_recall", round_bo_value(metric_values.get("weighted_macro_recall", 0)))
    trial.set_user_attr("assignment_weighted_macro_fb", round_bo_value(metric_values.get("assignment_weighted_macro_Fb", 0)))
    trial.set_user_attr("objective_metric", bo_performance_metric)
    trial.set_user_attr("objective_beta", bo_beta)
    trial.set_user_attr("objective_value", objective_value)
    trial.set_user_attr("objective_components", json.dumps(bo_objective_components))
    trial.set_user_attr("conf_thres", round_bo_value(conf_thres))
    trial.set_user_attr("nms_thres", round_bo_value(nms_thres))
    trial.set_user_attr("tp_loc", int(metrics["TP_loc"]))
    trial.set_user_attr("fp", int(metrics["FP"]))
    trial.set_user_attr("fn", int(metrics["FN"]))
    trial.set_user_attr("n_class_assignments", int(sum(dataset_stats.class_assign.values())))
    trial.set_user_attr("n_validation_images", len(prediction_cache))

    return objective_value

# Inputs: study, trial.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: no explicit return value.
def optuna_progress_callback(study, trial):
    progress_bar = globals().get("progress_bar")
    if progress_bar is not None:
        progress_bar.update(1)

# Inputs: trial, name.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def trial_threshold_value(trial, name):
    display_decimals = int(globals().get("display_decimals", bo_threshold_decimals))
    display_scale = globals().get("display_scale", 10 ** display_decimals)
    if name in trial.user_attrs:
        return float(trial.user_attrs[name])
    if name in trial.params:
        return float(trial.params[name])
    scaled_name = globals().get(f"bo_{name.split('_')[0]}_param_name", f"{name}_{display_decimals}dp")
    if scaled_name in trial.params:
        return float(trial.params[scaled_name]) / display_scale
    fallback_name = next(param_name for param_name in trial.params if param_name.startswith(f"{name}_") and param_name.endswith("dp"))
    fallback_decimals = int(fallback_name.rsplit("_", 1)[1].replace("dp", ""))
    return float(trial.params[fallback_name]) / (10 ** fallback_decimals)


# Inputs: study, storage_url, study_db, preferred_study_names, namespace.
# Purpose: Resolve the Optuna study used by detailed BO diagnostics.
# Printing: does not print.
# Output: returns an Optuna study.
def resolve_bo_diagnostic_study(
    study=None,
    storage_url=None,
    study_db=None,
    preferred_study_names=None,
    namespace=None,
):
    if study is not None and len(getattr(study, "trials", [])) > 0:
        return study

    runtime_namespace = _runtime_namespace(namespace)
    if storage_url is None:
        if study_db is None:
            study_db = runtime_namespace.get("study_db", globals().get("study_db"))
        if study_db is None:
            storage_url = _default_bo_storage_url(None)
        else:
            storage_url = f"sqlite:///{study_db}"

    if preferred_study_names is None:
        preferred_study_names = []
        study_name = runtime_namespace.get("bo_study_name", globals().get("bo_study_name"))
        if study_name:
            preferred_study_names.append(study_name)
        preferred_study_names.extend(["evaluation_thresholds_4dp", "evaluation_thresholds"])

    study_summaries = optuna.study.get_all_study_summaries(storage=storage_url)
    available_study_names = [summary.study_name for summary in study_summaries]
    selected_study_name = next(
        (name for name in preferred_study_names if name in available_study_names),
        available_study_names[0] if available_study_names else None,
    )
    if selected_study_name is None:
        target = study_db if study_db is not None else storage_url
        raise RuntimeError(f"No Optuna studies found in {target}. Run the cached BO cell first.")

    return optuna.load_study(study_name=selected_study_name, storage=storage_url)


# Inputs: trial, name, display_decimals, namespace.
# Purpose: Read threshold values stored either directly or as scaled integer Optuna params.
# Printing: does not print.
# Output: returns a float threshold.
def diagnostic_trial_threshold_value(trial, name, display_decimals=None, namespace=None):
    runtime_namespace = _runtime_namespace(namespace)
    display_decimals = int(
        bo_threshold_decimals
        if display_decimals is None
        else display_decimals
    )
    display_scale = 10 ** display_decimals
    if name in trial.user_attrs:
        return float(trial.user_attrs[name])
    if name in trial.params:
        return float(trial.params[name])
    scaled_name = runtime_namespace.get(
        f"bo_{name.split('_')[0]}_param_name",
        globals().get(f"bo_{name.split('_')[0]}_param_name", f"{name}_{display_decimals}dp"),
    )
    if scaled_name in trial.params:
        return float(trial.params[scaled_name]) / display_scale
    fallback_name = next(
        param_name
        for param_name in trial.params
        if param_name.startswith(f"{name}_") and param_name.endswith("dp")
    )
    fallback_decimals = int(fallback_name.rsplit("_", 1)[1].replace("dp", ""))
    return float(trial.params[fallback_name]) / (10 ** fallback_decimals)


# Inputs: study, display_decimals, namespace.
# Purpose: Convert completed Optuna trials into the tabular BO diagnostics shape.
# Printing: does not print.
# Output: returns a diagnostics DataFrame.
def bo_study_diagnostics_dataframe(study, display_decimals=None, namespace=None):
    completed_trials = [
        trial for trial in study.trials
        if trial.value is not None and trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        raise RuntimeError(
            f"Study {study.study_name!r} has no completed trials. "
            "Run the cached BO cell first, or check available studies with optuna.study.get_all_study_summaries()."
        )

    display_decimals = int(bo_threshold_decimals if display_decimals is None else display_decimals)
    rows = []
    for trial in completed_trials:
        rows.append({
            "trial": trial.number,
            "objective_value": round(float(trial.value), display_decimals),
            "f1_loc": round(float(trial.user_attrs.get("loc_f1", trial.value)), display_decimals),
            "fb_loc": round(float(trial.user_attrs.get("loc_fb", np.nan)), display_decimals),
            "micro_fb": round(float(trial.user_attrs.get("micro_fb", np.nan)), display_decimals),
            "macro_fb": round(float(trial.user_attrs.get("macro_fb", np.nan)), display_decimals),
            "macro_precision": round(float(trial.user_attrs.get("macro_precision", np.nan)), display_decimals),
            "macro_recall": round(float(trial.user_attrs.get("macro_recall", np.nan)), display_decimals),
            "weighted_macro_fb": round(float(trial.user_attrs.get("weighted_macro_fb", np.nan)), display_decimals),
            "weighted_macro_precision": round(float(trial.user_attrs.get("weighted_macro_precision", np.nan)), display_decimals),
            "weighted_macro_recall": round(float(trial.user_attrs.get("weighted_macro_recall", np.nan)), display_decimals),
            "assignment_weighted_macro_fb": round(float(trial.user_attrs.get("assignment_weighted_macro_fb", np.nan)), display_decimals),
            "conf_thres": round(float(diagnostic_trial_threshold_value(trial, "conf_thres", display_decimals, namespace)), display_decimals),
            "nms_thres": round(float(diagnostic_trial_threshold_value(trial, "nms_thres", display_decimals, namespace)), display_decimals),
            "precision_loc": round(float(trial.user_attrs.get("loc_precision", np.nan)), display_decimals),
            "recall_loc": round(float(trial.user_attrs.get("loc_recall", np.nan)), display_decimals),
            "tp_loc": int(trial.user_attrs.get("tp_loc", 0)),
            "fp": int(trial.user_attrs.get("fp", 0)),
            "fn": int(trial.user_attrs.get("fn", 0)),
        })

    diagnostics_df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    diagnostics_df["best_objective_so_far"] = diagnostics_df["objective_value"].cummax()
    return diagnostics_df


# Inputs: study, study_db, storage_url, preferred_study_names, namespace, display_decimals, show_table, return_results.
# Purpose: Plot detailed BO convergence and parameter landscape diagnostics.
# Printing: prints a compact status line and optionally displays the top-trial table.
# Output: returns plot/data objects only when return_results=True.
def plot_bo_study_diagnostics(
    study=None,
    study_db=None,
    storage_url=None,
    preferred_study_names=None,
    namespace=None,
    display_decimals=None,
    show_table=True,
    return_results=False,
):
    import matplotlib.pyplot as plt

    bo_study = resolve_bo_diagnostic_study(
        study=study,
        storage_url=storage_url,
        study_db=study_db,
        preferred_study_names=preferred_study_names,
        namespace=namespace,
    )
    runtime_namespace = _runtime_namespace(namespace)
    display_decimals = int(
        runtime_namespace.get("bo_threshold_decimals", bo_threshold_decimals)
        if display_decimals is None
        else display_decimals
    )
    bo_df = bo_study_diagnostics_dataframe(
        bo_study,
        display_decimals=display_decimals,
        namespace=namespace,
    )
    objective_label = bo_study.trials[0].user_attrs.get("objective_metric", "objective_value")
    best_idx = bo_df["objective_value"].idxmax()
    best_row = bo_df.loc[best_idx]

    log_info(f"Loaded BO study: {bo_study.study_name} ({len(bo_df)} completed trials)")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=130)

    axes[0, 0].plot(bo_df["trial"], bo_df["objective_value"], marker="o", linewidth=1, label=f"trial {objective_label}")
    axes[0, 0].plot(bo_df["trial"], bo_df["best_objective_so_far"], linewidth=2.5, label="best so far")
    axes[0, 0].scatter(best_row["trial"], best_row["objective_value"], s=120, marker="*", color="crimson", zorder=5)
    axes[0, 0].set_title("BO convergence")
    axes[0, 0].set_xlabel("Trial")
    axes[0, 0].set_ylabel(objective_label)
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    scatter = axes[0, 1].scatter(
        bo_df["conf_thres"],
        bo_df["nms_thres"],
        c=bo_df["objective_value"],
        cmap="viridis",
        s=70,
        edgecolor="black",
        linewidth=0.4,
    )
    axes[0, 1].scatter(best_row["conf_thres"], best_row["nms_thres"], s=180, marker="*", color="crimson", edgecolor="white")
    axes[0, 1].set_title(f"Parameter combinations colored by {objective_label}")
    axes[0, 1].set_xlabel("conf_thres")
    axes[0, 1].set_ylabel("nms_thres")
    axes[0, 1].set_xscale("log")
    fig.colorbar(scatter, ax=axes[0, 1], label=objective_label)
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].scatter(bo_df["conf_thres"], bo_df["objective_value"], c=bo_df["trial"], cmap="plasma", s=65)
    axes[1, 0].scatter(best_row["conf_thres"], best_row["objective_value"], s=160, marker="*", color="crimson", edgecolor="white")
    axes[1, 0].set_title(f"{objective_label} vs confidence threshold")
    axes[1, 0].set_xlabel("conf_thres")
    axes[1, 0].set_ylabel(objective_label)
    axes[1, 0].set_xscale("log")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].scatter(bo_df["nms_thres"], bo_df["objective_value"], c=bo_df["trial"], cmap="plasma", s=65)
    axes[1, 1].scatter(best_row["nms_thres"], best_row["objective_value"], s=160, marker="*", color="crimson", edgecolor="white")
    axes[1, 1].set_title(f"{objective_label} vs NMS threshold")
    axes[1, 1].set_xlabel("nms_thres")
    axes[1, 1].set_ylabel(objective_label)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(
        f"Best trial {int(best_row['trial'])}: {objective_label}={best_row['objective_value']:.{display_decimals}f}, "
        f"conf={best_row['conf_thres']:.{display_decimals}f}, nms={best_row['nms_thres']:.{display_decimals}f}",
        fontsize=14,
    )
    fig.tight_layout()
    plt.show()

    top_trials_df = (
        bo_df.sort_values("objective_value", ascending=False)
        .head(10)
        [[
            "trial",
            "objective_value",
            "macro_fb",
            "macro_precision",
            "macro_recall",
            "weighted_macro_fb",
            "weighted_macro_precision",
            "weighted_macro_recall",
            "assignment_weighted_macro_fb",
            "micro_fb",
            "f1_loc",
            "precision_loc",
            "recall_loc",
            "conf_thres",
            "nms_thres",
            "tp_loc",
            "fp",
            "fn",
        ]]
    )
    if show_table:
        log_info("Top 10 BO trials:")
        try:
            from IPython.display import display

            display(top_trials_df)
        except ImportError:
            log_info(top_trials_df.to_string(index=False))

    if return_results:
        return fig, axes, bo_df, top_trials_df
    return None


BO_PROGRESS_EPOCH_CSV = "csv/bo_progress_epoch.csv"
BO_PROGRESS_EPOCH_BEST_CSV = "csv/bo_progress_epoch_best.csv"
BO_RAW_PREDICTION_CACHE_DIR = "optuna/yolo_threshold_search/raw_prediction_cache"


# Inputs: run_output_dir, output_subdir.
# Purpose: Build the checkpoint-BO output directory for one experiment run.
# Printing: does not print.
# Output: returns the output directory path as a string.
def checkpoint_bo_output_dir(run_output_dir, output_subdir="checkpoint_bo"):
    return os.path.join(run_output_dir, output_subdir)


# Inputs: every_n_epochs, epochs.
# Purpose: Compute checkpoint epochs expected to have BO results.
# Printing: does not print.
# Output: returns a list of epoch numbers.
def expected_checkpoint_bo_epochs(every_n_epochs, epochs):
    return list(range(int(every_n_epochs), int(epochs) + 1, int(every_n_epochs)))


# Inputs: run_output_dir, output_subdir, every_n_epochs, epochs, run_checkpoint_bo.
# Purpose: Check whether checkpoint BO is complete for one experiment run.
# Printing: does not print.
# Output: returns True when BO can be treated as complete.
def is_checkpoint_bo_fully_logged(
    run_output_dir,
    output_subdir,
    every_n_epochs,
    epochs,
    run_checkpoint_bo=True,
):
    if not run_checkpoint_bo:
        return True
    expected = expected_checkpoint_bo_epochs(every_n_epochs, epochs)
    if not expected:
        return True
    best_csv_path = os.path.join(
        checkpoint_bo_output_dir(run_output_dir, output_subdir),
        "bo_progress_epoch_best.csv",
    )
    completed = _completed_checkpoint_epochs(best_csv_path)
    return set(expected).issubset(completed)


# Inputs: clear_cache, cache_dir.
# Purpose: Remove disk raw-prediction caches after successful checkpoint BO.
# Printing: prints the removed cache directory.
# Output: returns True when a cache directory was removed, otherwise False.
def clear_raw_prediction_cache_after_success(
    clear_cache=True,
    cache_dir=BO_RAW_PREDICTION_CACHE_DIR,
):
    if not clear_cache:
        return False

    if not os.path.isdir(cache_dir):
        return False

    shutil.rmtree(cache_dir)
    print(f"cleared raw prediction cache after successful checkpoint BO: {cache_dir}")
    return True


@dataclass
class CheckpointBOConfig:
    """Configuration object for script-friendly checkpoint BO runs."""

    checkpoint_dir: str
    train_file: str
    image_dir: str
    label_dir: str
    model_config: str
    val_file: Optional[str] = None
    output_dir: Optional[str] = None
    progress_csv_path: Optional[str] = None
    best_csv_path: Optional[str] = None
    training_csv_path: Optional[str] = None
    checkpoint_epochs: Optional[Sequence[int]] = None
    every_n_epochs: int = 5
    min_epoch: int = 5
    max_epoch: int = 100
    n_trials: int = 12
    seed: int = 42
    accepted_distance: Optional[float] = None
    img_size: int = 416
    storage_url: Optional[str] = None
    resume: bool = True
    skip_unreadable_checkpoints: bool = True
    study_prefix: Optional[str] = None
    warmstart_top_k: int = 1
    verbose: bool = False
BO_PROGRESS_EPOCH_COLUMNS = [
    "run_started_at",
    "checkpoint_epoch",
    "checkpoint_path",
    "study_name",
    "trial_number",
    "trial_source",
    "n_trials_requested",
    "bo_every_n_epochs",
    "warmstart_top_k",
    "img_size",
    "sampler_name",
    "split",
    "n_validation_images",
    "train_model",
    "train_epochs",
    "train_pretrained_weights",
    "train_multiscale_training",
    "train_iou_thres",
    "train_conf_thres",
    "train_nms_thres",
    "seed",
    "accepted_distance",
    "eval_conf_thres",
    "eval_nms_thres",
    "objective_metric",
    "objective_beta",
    "objective_value",
    "Precision_loc",
    "Recall_loc",
    "F1_loc",
    "Fb_loc",
    "micro_Fb",
    "macro_precision",
    "macro_recall",
    "macro_Fb",
    "weighted_macro_precision",
    "weighted_macro_recall",
    "weighted_macro_Fb",
    "assignment_weighted_macro_Fb",
    "num_pic",
    "not_annotated_pics",
    "TP_loc",
    "TP",
    "FN",
    "OD",
    "NH",
    "FP",
    "New_Class",
    "Over_detection_rate",
    "No_hit_point_rate",
    "Teen_ratio",
    "Childish_ratio",
    "n_class_assignments",
    "previous_best_conf_thres",
    "previous_best_nms_thres",
    "previous_best_objective_value",
    "improved_over_previous_checkpoint",
]
BO_PROGRESS_EPOCH_BEST_COLUMNS = [
    "run_started_at",
    "checkpoint_epoch",
    "checkpoint_path",
    "study_name",
    "best_trial_number",
    "n_trials_requested",
    "bo_every_n_epochs",
    "warmstart_top_k",
    "img_size",
    "sampler_name",
    "split",
    "n_validation_images",
    "train_file",
    "n_train_images",
    "val_file",
    "n_val_images",
    "train_model",
    "train_epochs",
    "train_pretrained_weights",
    "train_multiscale_training",
    "train_iou_thres",
    "train_conf_thres",
    "train_nms_thres",
    "seed",
    "accepted_distance",
    "best_conf_thres",
    "best_nms_thres",
    "objective_metric",
    "objective_beta",
    "best_objective_value",
    "best_precision_loc",
    "best_recall_loc",
    "best_f1_loc",
    "best_fb_loc",
    "best_micro_Fb",
    "best_macro_Fb",
    "best_weighted_macro_Fb",
    "best_tp_loc",
    "best_fp",
    "best_fn",
    "val_objective_value",
    "val_precision_loc",
    "val_recall_loc",
    "val_f1_loc",
    "val_fb_loc",
    "val_micro_Fb",
    "val_macro_Fb",
    "val_weighted_macro_Fb",
    "val_tp_loc",
    "val_fp",
    "val_fn",
    "train_val_objective_gap",
    "train_val_f1_loc_gap",
    "train_val_fb_loc_gap",
    "previous_best_conf_thres",
    "previous_best_nms_thres",
    "previous_best_objective_value",
    "improved_over_previous_checkpoint",
]


# Inputs: path_value.
# Purpose: Resolve repository-relative and Windows-style paths for notebook calls.
# Printing: does not print.
# Output: returns a value.
def _resolve_path(path_value):
    text = str(path_value)
    windows_match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if windows_match:
        drive = windows_match.group(1).lower()
        rest = windows_match.group(2).replace("\\", "/")
        return Path("/mnt") / drive / rest
    return Path(text)


# Inputs: split_file.
# Purpose: Read image paths from a YOLO train/valid/test split file.
# Printing: does not print.
# Output: returns a value.
def read_split_image_paths(split_file):
    split_file = _resolve_path(split_file)
    with open(split_file, "r") as file:
        return [_resolve_path(line.strip()) for line in file if line.strip()]


# Inputs: image_paths, image_dir.
# Purpose: Resolve split entries that contain only image filenames.
# Printing: does not print.
# Output: returns a value.
def _resolve_split_image_paths(image_paths, image_dir):
    image_dir = _resolve_path(image_dir)
    resolved_paths = []
    for image_path in image_paths:
        image_path = _resolve_path(image_path)
        if image_path.exists():
            resolved_paths.append(image_path)
            continue
        candidate = image_dir / image_path.name
        resolved_paths.append(candidate if candidate.exists() else image_path)
    return resolved_paths


# Inputs: image_path.
# Purpose: Return the label/prediction stem used by YOLO txt files.
# Printing: does not print.
# Output: returns a value.
def _image_stem(image_path):
    return Path(image_path).stem


# Inputs: image_path, label_dir.
# Purpose: Build the matching ground-truth label path for an image path.
# Printing: does not print.
# Output: returns a value.
def _label_path_for_image(image_path, label_dir):
    return _resolve_path(label_dir) / f"{_image_stem(image_path)}.txt"


# Inputs: epoch, training_csv_path.
# Purpose: Load training parameters for one checkpoint epoch from an optional historical CSV.
# Printing: does not print.
# Output: returns a value.
def _checkpoint_training_params(epoch, training_csv_path=None):
    defaults = {
        "train_model": "config/yolov3-tiny-custom.cfg",
        "train_epochs": str(epoch),
        "train_pretrained_weights": "",
        "train_multiscale_training": "True",
        "train_iou_thres": "",
        "train_conf_thres": "",
        "train_nms_thres": "",
        "seed": "42",
        "accepted_dist": "",
    }
    if training_csv_path is None:
        return defaults
    training_csv_path = _resolve_path(training_csv_path)
    if not training_csv_path.exists():
        return defaults

    with open(training_csv_path, "r", newline="") as file:
        for row in csv.DictReader(file):
            if str(row.get("train_epochs", "")).strip() == str(epoch):
                merged = defaults.copy()
                for key in defaults:
                    if row.get(key, "") != "":
                        merged[key] = row[key]
                return merged
    return defaults


# Inputs: value, default.
# Purpose: Convert CSV values into floats while preserving a fallback.
# Printing: does not print.
# Output: returns a value.
def _float_or_default(value, default):
    if value in (None, ""):
        return float(default)
    return float(value)


# Inputs: rows, path, columns, append.
# Purpose: Write rows to a CSV with a stable header.
# Printing: does not print.
# Output: no explicit return value.
def _write_dict_rows(rows, path, columns, append=False):
    path = _resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    if append and file_exists:
        with open(path, newline="") as file:
            reader = csv.DictReader(file)
            existing_columns = reader.fieldnames or []
            if existing_columns != list(columns):
                existing_rows = list(reader)
                with open(path, "w", newline="") as rewrite_file:
                    writer = csv.DictWriter(rewrite_file, fieldnames=columns, extrasaction="ignore")
                    writer.writeheader()
                    for row in existing_rows:
                        writer.writerow(row)
                file_exists = path.exists() and path.stat().st_size > 0

    mode = "a" if append else "w"
    with open(path, mode, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        if not append or not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


# Inputs: image_paths, label_dir.
# Purpose: Cache all ground-truth labels for a split in memory.
# Printing: does not print.
# Output: returns a value.
def _load_ground_truth_cache(image_paths, label_dir):
    ground_truth_cache = {}
    for image_path in image_paths:
        filename = _image_stem(image_path)
        ground_truth_cache[filename] = yolo_eval.load_yolo_labels(_label_path_for_image(image_path, label_dir))
    return ground_truth_cache


# Inputs: checkpoint_path, image_paths, model_config, img_size, cache_role.
# Purpose: Build the disk-cache path for checkpoint raw predictions.
# Printing: does not print.
# Output: returns a path.
def _raw_prediction_disk_cache_path(
    checkpoint_path,
    image_paths,
    model_config,
    img_size,
    cache_role,
    cache_dir=BO_RAW_PREDICTION_CACHE_DIR,
):
    checkpoint_path = _resolve_path(checkpoint_path)
    model_config = _resolve_path(model_config)
    resolved_images = [_resolve_path(image_path) for image_path in image_paths]
    cache_payload = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_mtime_ns": checkpoint_path.stat().st_mtime_ns if checkpoint_path.exists() else None,
        "checkpoint_size": checkpoint_path.stat().st_size if checkpoint_path.exists() else None,
        "model_config": str(model_config.resolve()),
        "model_config_mtime_ns": model_config.stat().st_mtime_ns if model_config.exists() else None,
        "model_config_size": model_config.stat().st_size if model_config.exists() else None,
        "img_size": int(img_size),
        "image_paths": [str(image_path.resolve()) for image_path in resolved_images],
    }
    cache_hash = hashlib.sha1(json.dumps(cache_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    try:
        epoch = checkpoint_epoch(checkpoint_path)
    except ValueError:
        epoch = "unknown"
    safe_role = re.sub(r"[^0-9A-Za-z_]+", "_", str(cache_role)).strip("_") or "split"
    return _resolve_path(cache_dir) / f"checkpoint_epoch_{epoch}_{safe_role}_{cache_hash}.pkl"


# Inputs: checkpoint_path, image_paths, model_config, img_size, cache_on_cpu, cache_role, cache_dir.
# Purpose: Load one checkpoint and cache raw YOLO predictions for the whole split.
# Printing: prints status/messages.
# Output: returns a value.
def _raw_prediction_cache_for_checkpoint(
    checkpoint_path,
    image_paths,
    model_config,
    img_size=416,
    cache_on_cpu=True,
    cache_role=None,
    cache_dir=BO_RAW_PREDICTION_CACHE_DIR,
):
    cache_path = None
    if cache_role is not None:
        cache_path = _raw_prediction_disk_cache_path(
            checkpoint_path=checkpoint_path,
            image_paths=image_paths,
            model_config=model_config,
            img_size=img_size,
            cache_role=cache_role,
            cache_dir=cache_dir,
        )
        if cache_path.exists():
            log_info(f"raw prediction cache hit ({cache_role}): {display_path(cache_path)}")
            with open(cache_path, "rb") as file:
                return pickle.load(file)

        log_info(f"raw prediction cache miss ({cache_role}): {display_path(cache_path)}")

    model = models.load_model(str(model_config), str(checkpoint_path))
    raw_prediction_cache = {}
    for image_path in image_paths:
        image_path = _resolve_path(image_path)
        filename = _image_stem(image_path)
        raw_prediction_cache[filename] = yolo_eval.predict_img_raw(
            filename,
            str(image_path.parent),
            model,
            img_size=img_size,
            cache_on_cpu=cache_on_cpu,
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as file:
            pickle.dump(raw_prediction_cache, file, protocol=pickle.HIGHEST_PROTOCOL)
        log_info(f"saved raw prediction cache ({cache_role}): {display_path(cache_path)}")
    return raw_prediction_cache


# Inputs: dataset_stats, beta.
# Purpose: Merge aggregate detection metrics and class metrics into one flat dictionary.
# Printing: does not print.
# Output: returns a value.
def _bo_epoch_metric_payload(dataset_stats, beta):
    metrics = dataset_stats.compute_metrics(beta=beta)
    objective_value, metric_values = select_bo_metric(dataset_stats, metrics, beta=beta)
    payload = {key: float(value) if isinstance(value, (np.floating, np.integer)) else value for key, value in metrics.items()}
    payload.update(metric_values)
    payload["objective_value"] = float(objective_value)
    payload["n_class_assignments"] = int(sum(dataset_stats.class_assign.values()))
    return payload


# Inputs: raw_prediction_cache, ground_truth_cache, conf_thres, nms_thres, accepted_distance, beta.
# Purpose: Evaluate one threshold pair against cached raw predictions for one checkpoint.
# Printing: does not print.
# Output: returns a value.
def evaluate_checkpoint_thresholds(
    raw_prediction_cache,
    ground_truth_cache,
    conf_thres,
    nms_thres,
    accepted_distance,
    beta=None,
):
    beta = bo_beta if beta is None else beta
    dataset_stats = yolo_eval.statistix()
    for filename, raw_prediction_record in raw_prediction_cache.items():
        pred_labels = yolo_eval.filter_from_raw(
            raw_prediction_record,
            ev_conf_thres=float(conf_thres),
            ev_nms_thres=float(nms_thres),
        )
        pic_stats, _ = yolo_eval.evaluate_prediction(
            ground_truth_cache[filename],
            pred_labels,
            accepted_distance=accepted_distance,
            definitions=False,
            filename=filename,
            print_results=False,
            fast=True,
            image_shape=raw_prediction_record["image_shape"],
        )
        if pic_stats is not None:
            dataset_stats.add_pic_fast(pic_stats)
    return _bo_epoch_metric_payload(dataset_stats, beta=beta)


# Inputs: trial, checkpoint_metadata, metric_payload, previous_best.
# Purpose: Convert one Optuna trial result into the progress CSV row shape.
# Printing: does not print.
# Output: returns a value.
def _bo_progress_trial_row(trial, checkpoint_metadata, metric_payload, previous_best):
    previous_objective = None if previous_best is None else previous_best["objective_value"]
    objective_value = metric_payload["objective_value"]
    improved = "" if previous_objective is None else bool(objective_value > previous_objective)
    return {
        **checkpoint_metadata,
        "trial_number": trial.number,
        "trial_source": trial.user_attrs.get("trial_source", "sampled"),
        "eval_conf_thres": trial.user_attrs["conf_thres"],
        "eval_nms_thres": trial.user_attrs["nms_thres"],
        "objective_metric": bo_performance_metric,
        "objective_beta": bo_beta,
        "objective_value": objective_value,
        "Precision_loc": metric_payload.get("Precision_loc", 0.0),
        "Recall_loc": metric_payload.get("Recall_loc", 0.0),
        "F1_loc": metric_payload.get("F1_loc", 0.0),
        "Fb_loc": metric_payload.get("Fb_loc", 0.0),
        "micro_Fb": metric_payload.get("micro_Fb", 0.0),
        "macro_precision": metric_payload.get("macro_precision", 0.0),
        "macro_recall": metric_payload.get("macro_recall", 0.0),
        "macro_Fb": metric_payload.get("macro_Fb", 0.0),
        "weighted_macro_precision": metric_payload.get("weighted_macro_precision", 0.0),
        "weighted_macro_recall": metric_payload.get("weighted_macro_recall", 0.0),
        "weighted_macro_Fb": metric_payload.get("weighted_macro_Fb", 0.0),
        "assignment_weighted_macro_Fb": metric_payload.get("assignment_weighted_macro_Fb", 0.0),
        "num_pic": metric_payload.get("num_pic", 0),
        "not_annotated_pics": metric_payload.get("not_annotated_pics", 0),
        "TP_loc": metric_payload.get("TP_loc", 0),
        "TP": metric_payload.get("TP", 0),
        "FN": metric_payload.get("FN", 0),
        "OD": metric_payload.get("OD", 0),
        "NH": metric_payload.get("NH", 0),
        "FP": metric_payload.get("FP", 0),
        "New_Class": metric_payload.get("New_Class", 0),
        "Over_detection_rate": metric_payload.get("Over_detection_rate", 0.0),
        "No_hit_point_rate": metric_payload.get("No_hit_point_rate", 0.0),
        "Teen_ratio": metric_payload.get("Teen_ratio", 0.0),
        "Childish_ratio": metric_payload.get("Childish_ratio", 0.0),
        "n_class_assignments": metric_payload.get("n_class_assignments", 0),
        "previous_best_conf_thres": "" if previous_best is None else previous_best["conf_thres"],
        "previous_best_nms_thres": "" if previous_best is None else previous_best["nms_thres"],
        "previous_best_objective_value": "" if previous_objective is None else previous_objective,
        "improved_over_previous_checkpoint": improved,
    }


# Inputs: best_trial_row.
# Purpose: Convert the best progress row of one checkpoint into the compact best CSV row shape.
# Printing: does not print.
# Output: returns a value.
def _bo_progress_best_row(best_trial_row):
    return {
        "run_started_at": best_trial_row["run_started_at"],
        "checkpoint_epoch": best_trial_row["checkpoint_epoch"],
        "checkpoint_path": best_trial_row["checkpoint_path"],
        "study_name": best_trial_row["study_name"],
        "best_trial_number": best_trial_row["trial_number"],
        "n_trials_requested": best_trial_row["n_trials_requested"],
        "bo_every_n_epochs": best_trial_row["bo_every_n_epochs"],
        "warmstart_top_k": best_trial_row["warmstart_top_k"],
        "img_size": best_trial_row["img_size"],
        "sampler_name": best_trial_row["sampler_name"],
        "split": best_trial_row["split"],
        "n_validation_images": best_trial_row["n_validation_images"],
        "train_file": best_trial_row.get("train_file", ""),
        "n_train_images": best_trial_row.get("n_train_images", best_trial_row["n_validation_images"]),
        "val_file": best_trial_row.get("val_file", ""),
        "n_val_images": best_trial_row.get("n_val_images", ""),
        "train_model": best_trial_row["train_model"],
        "train_epochs": best_trial_row["train_epochs"],
        "train_pretrained_weights": best_trial_row["train_pretrained_weights"],
        "train_multiscale_training": best_trial_row["train_multiscale_training"],
        "train_iou_thres": best_trial_row["train_iou_thres"],
        "train_conf_thres": best_trial_row["train_conf_thres"],
        "train_nms_thres": best_trial_row["train_nms_thres"],
        "seed": best_trial_row["seed"],
        "accepted_distance": best_trial_row["accepted_distance"],
        "best_conf_thres": best_trial_row["eval_conf_thres"],
        "best_nms_thres": best_trial_row["eval_nms_thres"],
        "objective_metric": best_trial_row["objective_metric"],
        "objective_beta": best_trial_row["objective_beta"],
        "best_objective_value": best_trial_row["objective_value"],
        "best_precision_loc": best_trial_row["Precision_loc"],
        "best_recall_loc": best_trial_row["Recall_loc"],
        "best_f1_loc": best_trial_row["F1_loc"],
        "best_fb_loc": best_trial_row["Fb_loc"],
        "best_micro_Fb": best_trial_row["micro_Fb"],
        "best_macro_Fb": best_trial_row["macro_Fb"],
        "best_weighted_macro_Fb": best_trial_row["weighted_macro_Fb"],
        "best_tp_loc": best_trial_row["TP_loc"],
        "best_fp": best_trial_row["FP"],
        "best_fn": best_trial_row["FN"],
        "val_objective_value": best_trial_row.get("val_objective_value", ""),
        "val_precision_loc": best_trial_row.get("val_precision_loc", ""),
        "val_recall_loc": best_trial_row.get("val_recall_loc", ""),
        "val_f1_loc": best_trial_row.get("val_f1_loc", ""),
        "val_fb_loc": best_trial_row.get("val_fb_loc", ""),
        "val_micro_Fb": best_trial_row.get("val_micro_Fb", ""),
        "val_macro_Fb": best_trial_row.get("val_macro_Fb", ""),
        "val_weighted_macro_Fb": best_trial_row.get("val_weighted_macro_Fb", ""),
        "val_tp_loc": best_trial_row.get("val_tp_loc", ""),
        "val_fp": best_trial_row.get("val_fp", ""),
        "val_fn": best_trial_row.get("val_fn", ""),
        "train_val_objective_gap": best_trial_row.get("train_val_objective_gap", ""),
        "train_val_f1_loc_gap": best_trial_row.get("train_val_f1_loc_gap", ""),
        "train_val_fb_loc_gap": best_trial_row.get("train_val_fb_loc_gap", ""),
        "previous_best_conf_thres": best_trial_row["previous_best_conf_thres"],
        "previous_best_nms_thres": best_trial_row["previous_best_nms_thres"],
        "previous_best_objective_value": best_trial_row["previous_best_objective_value"],
        "improved_over_previous_checkpoint": best_trial_row["improved_over_previous_checkpoint"],
    }


# Inputs: best_trial_row.
# Purpose: Add empty validation fields when no validation split is evaluated.
# Printing: does not print.
# Output: returns a value.
def _with_empty_val_metrics(best_trial_row):
    best_trial_row.update({
        "val_objective_value": "",
        "val_precision_loc": "",
        "val_recall_loc": "",
        "val_f1_loc": "",
        "val_fb_loc": "",
        "val_micro_Fb": "",
        "val_macro_Fb": "",
        "val_weighted_macro_Fb": "",
        "val_tp_loc": "",
        "val_fp": "",
        "val_fn": "",
        "train_val_objective_gap": "",
        "train_val_f1_loc_gap": "",
        "train_val_fb_loc_gap": "",
    })
    return best_trial_row


# Inputs: best_trial_row, val_metric_payload.
# Purpose: Add validation metrics and train-validation gaps to a best epoch row.
# Printing: does not print.
# Output: returns a value.
def _with_val_metrics(best_trial_row, val_metric_payload):
    train_objective = float(best_trial_row["objective_value"])
    train_f1_loc = float(best_trial_row["F1_loc"])
    train_fb_loc = float(best_trial_row["Fb_loc"])
    val_objective = float(val_metric_payload.get("objective_value", 0.0))
    val_f1_loc = float(val_metric_payload.get("F1_loc", 0.0))
    val_fb_loc = float(val_metric_payload.get("Fb_loc", 0.0))

    best_trial_row.update({
        "val_objective_value": val_objective,
        "val_precision_loc": val_metric_payload.get("Precision_loc", 0.0),
        "val_recall_loc": val_metric_payload.get("Recall_loc", 0.0),
        "val_f1_loc": val_f1_loc,
        "val_fb_loc": val_fb_loc,
        "val_micro_Fb": val_metric_payload.get("micro_Fb", 0.0),
        "val_macro_Fb": val_metric_payload.get("macro_Fb", 0.0),
        "val_weighted_macro_Fb": val_metric_payload.get("weighted_macro_Fb", 0.0),
        "val_tp_loc": val_metric_payload.get("TP_loc", 0),
        "val_fp": val_metric_payload.get("FP", 0),
        "val_fn": val_metric_payload.get("FN", 0),
        "train_val_objective_gap": train_objective - val_objective,
        "train_val_f1_loc_gap": train_f1_loc - val_f1_loc,
        "train_val_fb_loc_gap": train_fb_loc - val_fb_loc,
    })
    return best_trial_row


# Inputs: study_name, storage_url, seed.
# Purpose: Create a fresh GP-sampler study for one checkpoint epoch.
# Printing: does not print.
# Output: returns a value.
def _create_fresh_checkpoint_study(study_name, storage_url=None, seed=42):
    if storage_url is not None:
        available_names = [
            study_summary.study_name
            for study_summary in optuna.study.get_all_study_summaries(storage=storage_url)
        ]
        if study_name in available_names:
            optuna.delete_study(study_name=study_name, storage=storage_url)
    sampler = optuna.samplers.GPSampler(seed=seed)
    return optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        storage=storage_url,
    )


# Inputs: checkpoint_dir, study_prefix.
# Purpose: Build a stable neutral Optuna study prefix for one checkpoint directory.
# Printing: does not print.
# Output: returns a value.
def _checkpoint_study_prefix(checkpoint_dir, study_prefix=None):
    if study_prefix is not None:
        return str(study_prefix)
    checkpoint_dir = _resolve_path(checkpoint_dir)
    raw_prefix = checkpoint_dir.name or "checkpoint"
    return re.sub(r"[^0-9A-Za-z_]+", "_", raw_prefix).strip("_") or "checkpoint"


# Inputs: trial_rows, top_k.
# Purpose: Select the top unique threshold combinations from one checkpoint BO run.
# Printing: does not print.
# Output: returns a list of previous-candidate dicts.
def _top_unique_checkpoint_candidates(trial_rows, top_k):
    top_k = max(0, int(top_k))
    if top_k == 0:
        return []

    candidates = []
    seen_thresholds = set()
    sorted_rows = sorted(trial_rows, key=lambda row: row["objective_value"], reverse=True)
    for row in sorted_rows:
        threshold_key = (float(row["eval_conf_thres"]), float(row["eval_nms_thres"]))
        if threshold_key in seen_thresholds:
            continue
        seen_thresholds.add(threshold_key)
        candidates.append({
            "conf_thres": row["eval_conf_thres"],
            "nms_thres": row["eval_nms_thres"],
            "objective_value": row["objective_value"],
        })
        if len(candidates) >= top_k:
            break
    return candidates


# Inputs: checkpoint_metadata, raw_prediction_cache, ground_truth_cache, accepted_distance, previous_best_candidates, n_trials, seed, warmstart_top_k, storage_url, val_raw_prediction_cache, val_ground_truth_cache, verbose.
# Purpose: Run one short fresh BO study for a single checkpoint.
# Printing: prints status/messages.
# Output: returns a value.
def _run_single_checkpoint_bo(
    checkpoint_metadata,
    raw_prediction_cache,
    ground_truth_cache,
    accepted_distance,
    previous_best_candidates,
    n_trials,
    seed,
    warmstart_top_k=1,
    storage_url=None,
    val_raw_prediction_cache=None,
    val_ground_truth_cache=None,
    verbose=False,
):
    warmstart_top_k = max(0, int(warmstart_top_k))
    previous_best_candidates = list(previous_best_candidates or [])
    previous_best = previous_best_candidates[0] if previous_best_candidates else None
    enqueued_candidates = previous_best_candidates[:min(warmstart_top_k, int(n_trials))]

    study = _create_fresh_checkpoint_study(
        checkpoint_metadata["study_name"],
        storage_url=storage_url,
        seed=seed,
    )
    for candidate in enqueued_candidates:
        study.enqueue_trial({
            bo_conf_param_name: int(round(float(candidate["conf_thres"]) * bo_threshold_scale)),
            bo_nms_param_name: int(round(float(candidate["nms_thres"]) * bo_threshold_scale)),
        })

    trial_rows = []

    # Inputs: trial.
    # Purpose: Evaluate one sampled threshold pair for the current checkpoint study.
    # Printing: does not print.
    # Output: returns a value.
    def objective_for_checkpoint(trial):
        conf_thres = trial.suggest_int(
            bo_conf_param_name,
            int(bo_conf_thres_min * bo_threshold_scale),
            int(bo_conf_thres_max * bo_threshold_scale),
            log=True,
        ) / bo_threshold_scale
        nms_thres = trial.suggest_int(
            bo_nms_param_name,
            int(bo_nms_thres_min * bo_threshold_scale),
            int(bo_nms_thres_max * bo_threshold_scale),
        ) / bo_threshold_scale
        trial_source = "sampled"
        if trial.number < len(enqueued_candidates):
            trial_source = f"previous_checkpoint_top_{trial.number + 1}_enqueue"

        metric_payload = evaluate_checkpoint_thresholds(
            raw_prediction_cache,
            ground_truth_cache,
            conf_thres=conf_thres,
            nms_thres=nms_thres,
            accepted_distance=accepted_distance,
            beta=bo_beta,
        )
        objective_value = round_bo_value(metric_payload["objective_value"])
        metric_payload["objective_value"] = objective_value

        trial.set_user_attr("trial_source", trial_source)
        trial.set_user_attr("conf_thres", round_bo_value(conf_thres))
        trial.set_user_attr("nms_thres", round_bo_value(nms_thres))
        trial.set_user_attr("objective_value", objective_value)
        trial.set_user_attr("objective_metric", bo_performance_metric)
        trial.set_user_attr("objective_beta", bo_beta)
        trial.set_user_attr("loc_precision", round_bo_value(metric_payload.get("Precision_loc", 0)))
        trial.set_user_attr("loc_recall", round_bo_value(metric_payload.get("Recall_loc", 0)))
        trial.set_user_attr("loc_f1", round_bo_value(metric_payload.get("F1_loc", 0)))
        trial.set_user_attr("loc_fb", round_bo_value(metric_payload.get("Fb_loc", 0)))
        trial.set_user_attr("micro_fb", round_bo_value(metric_payload.get("micro_Fb", 0)))
        trial.set_user_attr("macro_fb", round_bo_value(metric_payload.get("macro_Fb", 0)))
        trial.set_user_attr("weighted_macro_fb", round_bo_value(metric_payload.get("weighted_macro_Fb", 0)))
        trial.set_user_attr("tp_loc", int(metric_payload.get("TP_loc", 0)))
        trial.set_user_attr("fp", int(metric_payload.get("FP", 0)))
        trial.set_user_attr("fn", int(metric_payload.get("FN", 0)))

        trial_row = _bo_progress_trial_row(trial, checkpoint_metadata, metric_payload, previous_best)
        trial_rows.append(trial_row)
        if verbose:
            log_verbose(
                "trial "
                f"{len(trial_rows)}/{n_trials} | obj={fmt4(objective_value)} | "
                f"conf={fmt4(conf_thres)} | nms={fmt4(nms_thres)} | "
                f"source={trial_source}",
                verbose=verbose,
            )
        else:
            log_bo_trial_progress(trial_rows, n_trials)
        return objective_value

    study.optimize(objective_for_checkpoint, n_trials=n_trials, gc_after_trial=True)
    if not verbose:
        finish_progress_line()
    best_trial_row = max(trial_rows, key=lambda row: row["objective_value"])
    next_previous_best_candidates = _top_unique_checkpoint_candidates(trial_rows, warmstart_top_k)
    if val_raw_prediction_cache is not None and val_ground_truth_cache is not None:
        val_metric_payload = evaluate_checkpoint_thresholds(
            val_raw_prediction_cache,
            val_ground_truth_cache,
            conf_thres=best_trial_row["eval_conf_thres"],
            nms_thres=best_trial_row["eval_nms_thres"],
            accepted_distance=accepted_distance,
            beta=bo_beta,
        )
        best_trial_row = _with_val_metrics(best_trial_row, val_metric_payload)
    else:
        best_trial_row = _with_empty_val_metrics(best_trial_row)
    return study, trial_rows, _bo_progress_best_row(best_trial_row), next_previous_best_candidates


# Inputs: checkpoint_dir, train_file, val_file, split_file, image_dir, label_dir, model_config, training_csv_path, progress_csv_path, best_csv_path, checkpoint_epochs, every_n_epochs, min_epoch, max_epoch, n_trials, seed, accepted_distance, img_size, storage_url, overwrite_csv, skip_unreadable_checkpoints, study_prefix, warmstart_top_k, verbose.
# Purpose: Run short BO studies across checkpoints and write trial/best CSVs.
# Printing: prints status/messages.
# Output: returns a value.
def bo_progress_epoch(
    checkpoint_dir,
    train_file="data/custom_rot/valid.txt",
    val_file="data/custom_rot/valid.txt",
    split_file=None,
    image_dir="data/custom_rot/images",
    label_dir="data/custom_rot/labels",
    model_config="config/yolov3-tiny-custom.cfg",
    training_csv_path=None,
    progress_csv_path=BO_PROGRESS_EPOCH_CSV,
    best_csv_path=BO_PROGRESS_EPOCH_BEST_CSV,
    checkpoint_epochs=None,
    every_n_epochs=5,
    min_epoch=5,
    max_epoch=100,
    n_trials=12,
    seed=42,
    accepted_distance=None,
    img_size=416,
    storage_url=None,
    overwrite_csv=True,
    skip_unreadable_checkpoints=True,
    study_prefix=None,
    warmstart_top_k=1,
    initial_previous_best_candidates=None,
    verbose=False,
):
    _set_bo_console_verbosity(verbose=verbose)
    warmstart_top_k = max(0, int(warmstart_top_k))
    run_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if split_file is not None:
        train_file = split_file
    study_prefix = _checkpoint_study_prefix(checkpoint_dir, study_prefix=study_prefix)
    checkpoint_records = checkpoint_epoch_paths(
        checkpoint_dir=checkpoint_dir,
        every_n_epochs=every_n_epochs,
        min_epoch=min_epoch,
        max_epoch=max_epoch,
        checkpoint_epochs=checkpoint_epochs,
    )
    if not checkpoint_records:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    checkpoint_records, unreadable_records = filter_readable_checkpoint_records(
        checkpoint_records,
        skip_unreadable=skip_unreadable_checkpoints,
    )
    if not checkpoint_records:
        unreadable_epochs = [epoch for epoch, _ in unreadable_records]
        raise RuntimeError(
            "No readable checkpoints remain after validation. "
            f"Unreadable epochs: {unreadable_epochs}. "
            "The files look truncated/corrupt; recopy them from the original training output or make sure Dropbox has fully synced them."
        )

    train_split_path = _resolve_path(train_file)
    val_split_path = None if val_file is None else _resolve_path(val_file)
    val_uses_train_split = (
        val_split_path is not None
        and val_split_path.resolve() == train_split_path.resolve()
    )

    train_image_paths = _resolve_split_image_paths(read_split_image_paths(train_file), image_dir)
    if not train_image_paths:
        raise ValueError(f"No image paths found in train file: {train_file}")

    train_ground_truth_cache = _load_ground_truth_cache(train_image_paths, label_dir)
    val_image_paths = None
    val_ground_truth_cache = None
    if val_file is not None:
        if val_uses_train_split:
            val_image_paths = train_image_paths
            val_ground_truth_cache = train_ground_truth_cache
        else:
            val_image_paths = _resolve_split_image_paths(read_split_image_paths(val_file), image_dir)
            if not val_image_paths:
                raise ValueError(f"No image paths found in val file: {val_file}")
            val_ground_truth_cache = _load_ground_truth_cache(val_image_paths, label_dir)

    split_name = Path(train_file).name
    progress_rows = []
    best_rows = []
    previous_best_candidates = list(initial_previous_best_candidates or [])
    first_training_params = _checkpoint_training_params(checkpoint_records[0][0], training_csv_path=training_csv_path)
    train_conf_display = first_training_params.get("train_conf_thres") or "n/a"
    val_count_display = 0 if val_image_paths is None else len(val_image_paths)
    log_info(
        f"[BO] train_conf={train_conf_display} | trials={n_trials} | "
        f"train={len(train_image_paths)} | val={val_count_display}"
    )
    log_verbose(f"train split: {display_path(train_file, verbose=True)}", verbose=verbose)
    if val_file is not None:
        log_verbose(f"val split: {display_path(val_file, verbose=True)}", verbose=verbose)

    _write_dict_rows([], progress_csv_path, BO_PROGRESS_EPOCH_COLUMNS, append=not overwrite_csv)
    _write_dict_rows([], best_csv_path, BO_PROGRESS_EPOCH_BEST_COLUMNS, append=not overwrite_csv)

    for epoch, checkpoint_path in checkpoint_records:
        epoch_start = time.perf_counter()
        training_params = _checkpoint_training_params(epoch, training_csv_path=training_csv_path)
        effective_accepted_distance = (
            _float_or_default(training_params.get("accepted_dist"), 5)
            if accepted_distance is None
            else float(accepted_distance)
        )
        study_name = f"{study_prefix}_epoch_{epoch:03d}_bo"
        checkpoint_metadata = {
            "run_started_at": run_started_at,
            "checkpoint_epoch": epoch,
            "checkpoint_path": str(checkpoint_path),
            "study_name": study_name,
            "n_trials_requested": n_trials,
            "bo_every_n_epochs": every_n_epochs,
            "warmstart_top_k": warmstart_top_k,
            "img_size": img_size,
            "sampler_name": "GPSampler",
            "split": split_name,
            "n_validation_images": len(train_image_paths),
            "train_file": str(train_file),
            "n_train_images": len(train_image_paths),
            "val_file": "" if val_file is None else str(val_file),
            "n_val_images": "" if val_image_paths is None else len(val_image_paths),
            "train_model": training_params["train_model"],
            "train_epochs": training_params["train_epochs"],
            "train_pretrained_weights": training_params["train_pretrained_weights"],
            "train_multiscale_training": training_params["train_multiscale_training"],
            "train_iou_thres": training_params["train_iou_thres"],
            "train_conf_thres": training_params["train_conf_thres"],
            "train_nms_thres": training_params["train_nms_thres"],
            "seed": training_params["seed"] or seed,
            "accepted_distance": effective_accepted_distance,
        }

        checkpoint_display = display_path(checkpoint_path, verbose=True) if verbose else Path(checkpoint_path).name
        log_info(f"epoch {epoch}: {checkpoint_display}")
        log_verbose(
            f"train={display_path(train_file, verbose=True)} ({len(train_image_paths)} images) | "
            f"trials={n_trials}",
            verbose=verbose,
        )
        if val_file is not None:
            log_verbose(
                f"val={display_path(val_file, verbose=True)} ({len(val_image_paths)} images) | "
                "evaluated once with best train thresholds",
                verbose=verbose,
            )
        if previous_best_candidates:
            previous_best = previous_best_candidates[0]
            top_candidates = previous_best_candidates[:warmstart_top_k]
            log_info(f"warmstart: best previous {_format_bo_candidate(previous_best)}")
            log_verbose(
                "warmstart top"
                f"{len(top_candidates)}: "
                + "; ".join(
                    f"top_{index + 1}: {_format_bo_candidate(candidate)}"
                    for index, candidate in enumerate(top_candidates)
                ),
                verbose=verbose,
            )

        raw_prediction_cache = _raw_prediction_cache_for_checkpoint(
            checkpoint_path=checkpoint_path,
            image_paths=train_image_paths,
            model_config=model_config,
            img_size=img_size,
            cache_on_cpu=True,
            cache_role="train",
        )
        val_raw_prediction_cache = None
        if val_image_paths is not None:
            if val_uses_train_split:
                val_raw_prediction_cache = raw_prediction_cache
            else:
                val_raw_prediction_cache = _raw_prediction_cache_for_checkpoint(
                    checkpoint_path=checkpoint_path,
                    image_paths=val_image_paths,
                    model_config=model_config,
                    img_size=img_size,
                    cache_on_cpu=True,
                    cache_role="val",
                )
        _, trial_rows, best_row, previous_best_candidates = _run_single_checkpoint_bo(
            checkpoint_metadata=checkpoint_metadata,
            raw_prediction_cache=raw_prediction_cache,
            ground_truth_cache=train_ground_truth_cache,
            accepted_distance=effective_accepted_distance,
            previous_best_candidates=previous_best_candidates,
            n_trials=n_trials,
            seed=seed + epoch,
            warmstart_top_k=warmstart_top_k,
            storage_url=storage_url,
            val_raw_prediction_cache=val_raw_prediction_cache,
            val_ground_truth_cache=val_ground_truth_cache,
            verbose=verbose,
        )

        progress_rows.extend(trial_rows)
        best_rows.append(best_row)
        _write_dict_rows(trial_rows, progress_csv_path, BO_PROGRESS_EPOCH_COLUMNS, append=True)
        _write_dict_rows([best_row], best_csv_path, BO_PROGRESS_EPOCH_BEST_COLUMNS, append=True)
        duration = time.perf_counter() - epoch_start
        if best_row.get("val_objective_value", "") != "":
            log_success(
                f"\n"
                f"epoch {epoch} done | train_best={fmt4(best_row['best_objective_value'])} | "
                f"val={fmt4(best_row['val_objective_value'])} | "
                f"conf={fmt4(best_row['best_conf_thres'])} | "
                f"nms={fmt4(best_row['best_nms_thres'])} | {duration:.1f}s"
            )
        else:
            log_success(
                f"epoch {epoch} done | best={fmt4(best_row['best_objective_value'])} | "
                f"conf={fmt4(best_row['best_conf_thres'])} | "
                f"nms={fmt4(best_row['best_nms_thres'])} | {duration:.1f}s"
            )

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    log_bo_diagnostics_table(best_rows)
    return pd.DataFrame(progress_rows), pd.DataFrame(best_rows)


def _checkpoint_bo_csv_paths(config):
    progress_csv_path = config.progress_csv_path
    best_csv_path = config.best_csv_path

    if config.output_dir is not None:
        output_dir = _resolve_path(config.output_dir)
        if progress_csv_path is None:
            progress_csv_path = str(output_dir / "bo_progress_epoch.csv")
        if best_csv_path is None:
            best_csv_path = str(output_dir / "bo_progress_epoch_best.csv")

    if progress_csv_path is None:
        progress_csv_path = BO_PROGRESS_EPOCH_CSV
    if best_csv_path is None:
        best_csv_path = BO_PROGRESS_EPOCH_BEST_CSV

    return progress_csv_path, best_csv_path


def _completed_checkpoint_epochs(best_csv_path):
    best_csv_path = _resolve_path(best_csv_path)
    if not best_csv_path.exists() or best_csv_path.stat().st_size == 0:
        return set()

    try:
        best_df = pd.read_csv(best_csv_path, usecols=["checkpoint_epoch"])
    except (ValueError, pd.errors.EmptyDataError):
        return set()

    return set(best_df["checkpoint_epoch"].dropna().astype(int).tolist())


def _previous_candidates_from_best_csv(best_csv_path, warmstart_top_k=1):
    best_csv_path = _resolve_path(best_csv_path)
    warmstart_top_k = max(0, int(warmstart_top_k))
    if warmstart_top_k == 0 or not best_csv_path.exists() or best_csv_path.stat().st_size == 0:
        return []

    try:
        best_df = pd.read_csv(best_csv_path)
    except pd.errors.EmptyDataError:
        return []

    required_columns = {"checkpoint_epoch", "best_conf_thres", "best_nms_thres", "best_objective_value"}
    if best_df.empty or not required_columns.issubset(best_df.columns):
        return []

    best_df = best_df.dropna(subset=["checkpoint_epoch", "best_conf_thres", "best_nms_thres", "best_objective_value"])
    if best_df.empty:
        return []

    latest_epoch = best_df["checkpoint_epoch"].astype(int).max()
    latest_rows = best_df[best_df["checkpoint_epoch"].astype(int) == latest_epoch]
    latest_rows = latest_rows.sort_values("best_objective_value", ascending=False).head(warmstart_top_k)

    return [
        {
            "conf_thres": row["best_conf_thres"],
            "nms_thres": row["best_nms_thres"],
            "objective_value": row["best_objective_value"],
        }
        for _, row in latest_rows.iterrows()
    ]


def run_checkpoint_bo_progress(config):
    """Run checkpoint BO from a script-friendly config object.

    This is a thin wrapper around bo_progress_epoch(). It centralizes output CSV
    path defaults, resume behavior, and optional warmstart from the latest
    existing best CSV row.
    """
    if not isinstance(config, CheckpointBOConfig):
        raise TypeError("run_checkpoint_bo_progress expects a CheckpointBOConfig instance.")

    progress_csv_path, best_csv_path = _checkpoint_bo_csv_paths(config)
    requested_epochs = None if config.checkpoint_epochs is None else [int(epoch) for epoch in config.checkpoint_epochs]
    initial_previous_best_candidates = []

    if config.resume:
        completed_epochs = _completed_checkpoint_epochs(best_csv_path)
        if requested_epochs is None:
            discovered_records = checkpoint_epoch_paths(
                checkpoint_dir=config.checkpoint_dir,
                every_n_epochs=config.every_n_epochs,
                min_epoch=config.min_epoch,
                max_epoch=config.max_epoch,
                checkpoint_epochs=None,
            )
            requested_epochs = [epoch for epoch, _ in discovered_records if epoch not in completed_epochs]
        else:
            requested_epochs = [epoch for epoch in requested_epochs if epoch not in completed_epochs]

        initial_previous_best_candidates = _previous_candidates_from_best_csv(
            best_csv_path,
            warmstart_top_k=config.warmstart_top_k,
        )

        if not requested_epochs:
            progress_path = _resolve_path(progress_csv_path)
            best_path = _resolve_path(best_csv_path)
            progress_df = pd.read_csv(progress_path) if progress_path.exists() and progress_path.stat().st_size > 0 else pd.DataFrame()
            best_df = pd.read_csv(best_path) if best_path.exists() and best_path.stat().st_size > 0 else pd.DataFrame()
            log_info("No pending checkpoint epochs for checkpoint BO resume.")
            return progress_df, best_df

    return bo_progress_epoch(
        checkpoint_dir=config.checkpoint_dir,
        train_file=config.train_file,
        val_file=config.val_file,
        image_dir=config.image_dir,
        label_dir=config.label_dir,
        model_config=config.model_config,
        training_csv_path=config.training_csv_path,
        progress_csv_path=progress_csv_path,
        best_csv_path=best_csv_path,
        checkpoint_epochs=requested_epochs,
        every_n_epochs=config.every_n_epochs,
        min_epoch=config.min_epoch,
        max_epoch=config.max_epoch,
        n_trials=config.n_trials,
        seed=config.seed,
        accepted_distance=config.accepted_distance,
        img_size=config.img_size,
        storage_url=config.storage_url,
        overwrite_csv=not config.resume,
        skip_unreadable_checkpoints=config.skip_unreadable_checkpoints,
        study_prefix=config.study_prefix,
        warmstart_top_k=config.warmstart_top_k,
        initial_previous_best_candidates=initial_previous_best_candidates,
        verbose=config.verbose,
    )


# Inputs: best_csv_path, progress_csv_path, return_results.
# Purpose: Plot best checkpoint BO metrics over epochs for notebook plausibility checks.
# Printing: may display notebook output.
# Output: returns plot objects only when return_results=True.
def plot_bo_progress_epoch(
    best_csv_path=BO_PROGRESS_EPOCH_BEST_CSV,
    progress_csv_path=None,
    return_results=False,
):
    import matplotlib.pyplot as plt

    best_csv_path = _resolve_path(best_csv_path)
    best_df = pd.read_csv(best_csv_path).sort_values("checkpoint_epoch").reset_index(drop=True)
    if progress_csv_path is None:
        inferred_progress_path = best_csv_path.with_name("bo_progress_epoch.csv")
        progress_csv_path = inferred_progress_path if inferred_progress_path.exists() else BO_PROGRESS_EPOCH_CSV
    progress_csv_path = _resolve_path(progress_csv_path)
    progress_df = None
    if progress_csv_path.exists() and progress_csv_path.stat().st_size > 0:
        progress_df = pd.read_csv(progress_csv_path).sort_values(["checkpoint_epoch", "trial_number"]).reset_index(drop=True)

    best_numeric_columns = [
        "checkpoint_epoch",
        "best_objective_value",
        "val_objective_value",
        "best_conf_thres",
        "best_nms_thres",
        "best_precision_loc",
        "best_recall_loc",
        "best_f1_loc",
        "best_fb_loc",
        "val_f1_loc",
        "val_fb_loc",
        "train_val_objective_gap",
        "train_val_f1_loc_gap",
        "train_val_fb_loc_gap",
        "previous_best_conf_thres",
        "previous_best_nms_thres",
    ]
    for column in best_numeric_columns:
        if column in best_df.columns:
            best_df[column] = pd.to_numeric(best_df[column], errors="coerce")
    if progress_df is not None:
        for column in ["checkpoint_epoch", "trial_number", "objective_value", "eval_conf_thres", "eval_nms_thres"]:
            if column in progress_df.columns:
                progress_df[column] = pd.to_numeric(progress_df[column], errors="coerce")

    objective_label = (
        str(best_df["objective_metric"].dropna().iloc[0])
        if "objective_metric" in best_df.columns and best_df["objective_metric"].notna().any()
        else "objective"
    )
    global_best = best_df.loc[best_df["best_objective_value"].idxmax()]

    summary_fig, axes = plt.subplots(3, 2, figsize=(16, 13), dpi=130)

    axes[0, 0].plot(best_df["checkpoint_epoch"], best_df["best_objective_value"], marker="o", linewidth=2, label="train best")
    if "val_objective_value" in best_df.columns and best_df["val_objective_value"].notna().any():
        axes[0, 0].plot(best_df["checkpoint_epoch"], best_df["val_objective_value"], marker="o", linewidth=2, label="validation")
    axes[0, 0].scatter(global_best["checkpoint_epoch"], global_best["best_objective_value"], s=150, marker="*", color="crimson", zorder=5)
    axes[0, 0].set_title("Best objective by checkpoint")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel(objective_label)
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(best_df["checkpoint_epoch"], best_df["best_conf_thres"], marker="o", linewidth=2, label="conf")
    axes[0, 1].plot(best_df["checkpoint_epoch"], best_df["best_nms_thres"], marker="o", linewidth=2, label="nms")
    if "previous_best_conf_thres" in best_df.columns and best_df["previous_best_conf_thres"].notna().any():
        axes[0, 1].plot(best_df["checkpoint_epoch"], best_df["previous_best_conf_thres"], linestyle=":", color="tab:blue", alpha=0.7, label="previous conf")
    if "previous_best_nms_thres" in best_df.columns and best_df["previous_best_nms_thres"].notna().any():
        axes[0, 1].plot(best_df["checkpoint_epoch"], best_df["previous_best_nms_thres"], linestyle=":", color="tab:orange", alpha=0.7, label="previous nms")
    axes[0, 1].set_title("Best threshold trajectory")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Threshold")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(best_df["checkpoint_epoch"], best_df["best_f1_loc"], marker="o", label="train F1 loc")
    axes[1, 0].plot(best_df["checkpoint_epoch"], best_df["best_fb_loc"], marker="o", label="train Fb loc")
    if "val_f1_loc" in best_df.columns and best_df["val_f1_loc"].notna().any():
        axes[1, 0].plot(best_df["checkpoint_epoch"], best_df["val_f1_loc"], marker="o", linestyle="--", label="val F1 loc")
    if "val_fb_loc" in best_df.columns and best_df["val_fb_loc"].notna().any():
        axes[1, 0].plot(best_df["checkpoint_epoch"], best_df["val_fb_loc"], marker="o", linestyle="--", label="val Fb loc")
    axes[1, 0].set_title("Best localisation metrics")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(best_df["checkpoint_epoch"], best_df["best_precision_loc"], marker="o", label="precision")
    axes[1, 1].plot(best_df["checkpoint_epoch"], best_df["best_recall_loc"], marker="o", label="recall")
    axes[1, 1].set_title("Precision and recall at best thresholds")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)

    gap_plotted = False
    for column, label in [
        ("train_val_objective_gap", "objective gap"),
        ("train_val_f1_loc_gap", "F1 gap"),
        ("train_val_fb_loc_gap", "Fb gap"),
    ]:
        if column in best_df.columns and best_df[column].notna().any():
            axes[2, 0].plot(best_df["checkpoint_epoch"], best_df[column], marker="o", label=label)
            gap_plotted = True
    if gap_plotted:
        axes[2, 0].axhline(0, color="black", linewidth=1, alpha=0.45)
        axes[2, 0].legend()
    axes[2, 0].set_title("Train - validation gap")
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].grid(alpha=0.25)

    if progress_df is not None and not progress_df.empty:
        scatter = axes[2, 1].scatter(
            progress_df["eval_conf_thres"],
            progress_df["eval_nms_thres"],
            c=progress_df["objective_value"],
            cmap="viridis",
            s=55,
            alpha=0.78,
            edgecolor="black",
            linewidth=0.25,
        )
        axes[2, 1].scatter(global_best["best_conf_thres"], global_best["best_nms_thres"], s=180, marker="*", color="crimson", edgecolor="white", zorder=6)
        axes[2, 1].set_title("All tried threshold pairs")
        summary_fig.colorbar(scatter, ax=axes[2, 1], label=objective_label)
    else:
        scatter = axes[2, 1].scatter(
            best_df["best_conf_thres"],
            best_df["best_nms_thres"],
            c=best_df["checkpoint_epoch"],
            cmap="plasma",
            s=85,
            edgecolor="black",
            linewidth=0.35,
        )
        axes[2, 1].scatter(global_best["best_conf_thres"], global_best["best_nms_thres"], s=180, marker="*", color="crimson", edgecolor="white")
        axes[2, 1].set_title("Best threshold pairs")
        summary_fig.colorbar(scatter, ax=axes[2, 1], label="epoch")
    axes[2, 1].set_xscale("log")
    axes[2, 1].set_xlabel("conf_thres")
    axes[2, 1].set_ylabel("nms_thres")
    axes[2, 1].grid(alpha=0.25)

    summary_fig.suptitle(
        f"Checkpoint BO summary | best epoch {int(global_best['checkpoint_epoch'])}: "
        f"obj={global_best['best_objective_value']:.4f}, "
        f"conf={global_best['best_conf_thres']:.4f}, nms={global_best['best_nms_thres']:.4f}",
        fontsize=14,
    )
    summary_fig.tight_layout()
    plt.show()

    trial_fig = None
    trial_axes = None
    if progress_df is not None and not progress_df.empty:
        trial_fig, trial_axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=130)
        for epoch, epoch_df in progress_df.groupby("checkpoint_epoch"):
            epoch_df = epoch_df.sort_values("trial_number").copy()
            epoch_df["best_so_far"] = epoch_df["objective_value"].cummax()
            trial_axes[0].plot(
                epoch_df["trial_number"] + 1,
                epoch_df["best_so_far"],
                marker="o",
                linewidth=1.6,
                alpha=0.8,
                label=f"epoch {int(epoch)}",
            )
        trial_axes[0].set_title("Within-epoch BO convergence")
        trial_axes[0].set_xlabel("Trial")
        trial_axes[0].set_ylabel(f"best {objective_label}")
        trial_axes[0].legend(ncol=2, fontsize=8)
        trial_axes[0].grid(alpha=0.25)

        size_values = np.clip(350 * progress_df["objective_value"].fillna(0).to_numpy(), 25, 140)
        epoch_scatter = trial_axes[1].scatter(
            progress_df["eval_conf_thres"],
            progress_df["eval_nms_thres"],
            c=progress_df["checkpoint_epoch"],
            cmap="plasma",
            s=size_values,
            alpha=0.75,
            edgecolor="black",
            linewidth=0.25,
        )
        trial_axes[1].scatter(global_best["best_conf_thres"], global_best["best_nms_thres"], s=190, marker="*", color="crimson", edgecolor="white", zorder=6)
        trial_axes[1].set_xscale("log")
        trial_axes[1].set_title("Search movement across epochs")
        trial_axes[1].set_xlabel("conf_thres")
        trial_axes[1].set_ylabel("nms_thres")
        trial_fig.colorbar(epoch_scatter, ax=trial_axes[1], label="checkpoint epoch")
        trial_axes[1].grid(alpha=0.25)
        trial_fig.tight_layout()
        plt.show()

    if return_results:
        return {
            "summary_fig": summary_fig,
            "summary_axes": axes,
            "trial_fig": trial_fig,
            "trial_axes": trial_axes,
            "best_df": best_df,
            "progress_df": progress_df,
        }
    return None
