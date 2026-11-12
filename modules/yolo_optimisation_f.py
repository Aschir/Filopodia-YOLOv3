# Functions for YOLOv3 optimisation exported from yolov3_optimisation.ipynb.
# Slider helpers live in slidebar_f.py; Bayesian optimisation helpers live in bo_eval_f.py.

import os
import cv2
import numpy as np
import pandas as pd
import glob
import warnings
import json
import shutil
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pytorchyolo import detect, models
try:
    from tools import vis_picture
except ImportError:
    vis_picture = None
try:
    from .csv_f import format_duration
    from .console_logging_f import display_path, log_info, log_section
except ImportError:
    from csv_f import format_duration
    from console_logging_f import display_path, log_info, log_section

xseed = 42
warnings.filterwarnings('ignore')
_sampling_section_printed = False

# Inputs: filename, img_dir, model, pred_dir, ev_conf_thres, ev_nms_thres.
# Purpose: this function returns the predicted labels for a given image and saves them in the pred_dir.
# Printing: prints status/messages.
# Output: returns a value.
def predict_img(
        filename,
        img_dir,
        model,
        pred_dir=None,
        ev_conf_thres= 0.5, ev_nms_thres= 0.5):
    """ this function returns the predicted labels for a given image and saves them in the pred_dir."""
    #error handling
    filename = filename.replace('.jpg', '').replace('.png', '').replace('.txt', '')
    img_file = os.path.join(img_dir, filename + ".jpg")
    if not os.path.exists(img_file):
        raise FileNotFoundError(f"Image not found: {img_file}")
    if pred_dir is not None:
        os.makedirs(pred_dir, exist_ok=True)

    img = cv2.imread(img_file)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    boxes = detect.detect_image(model, img, conf_thres=ev_conf_thres, nms_thres=ev_nms_thres)
    # output: [x1 y1 x2 y2 conf class]

    if boxes is None or len(boxes) == 0:
        print(f"No detections for {filename}.")
        pred_labels = np.empty((0, 5), dtype=float)
    else:
        h, w = img.shape[:2]

        # Write predicted labels in YOLO format
        pred_labels = np.zeros((len(boxes), 5))
        pred_labels[:, 0] = boxes[:, 5]
        pred_labels[:, 1] = (boxes[:, 0] + boxes[:, 2]) / (2 * w)
        pred_labels[:, 2] = (boxes[:, 1] + boxes[:, 3]) / (2 * h)
        pred_labels[:, 3] = (boxes[:, 2] - boxes[:, 0]) / w
        pred_labels[:, 4] = (boxes[:, 3] - boxes[:, 1]) / h

    if pred_dir is not None:
        pred_file = os.path.join(pred_dir, filename + ".txt")
        np.savetxt(pred_file, pred_labels, fmt="%d %.6f %.6f %.2f %.2f")

    return pred_labels

# Inputs: boxes, image_shape.
# Purpose: Convert [x1, y1, x2, y2, conf, class] boxes to YOLO label format.
# Printing: does not print.
# Output: returns a value.
def boxes_to_yolo_labels(boxes, image_shape):
    """Convert [x1, y1, x2, y2, conf, class] boxes to YOLO label format."""
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 5), dtype=float)

    boxes = np.asarray(boxes, dtype=float)
    h, w = image_shape[:2]

    pred_labels = np.zeros((len(boxes), 5), dtype=float)
    pred_labels[:, 0] = boxes[:, 5]
    pred_labels[:, 1] = (boxes[:, 0] + boxes[:, 2]) / (2 * w)
    pred_labels[:, 2] = (boxes[:, 1] + boxes[:, 3]) / (2 * h)
    pred_labels[:, 3] = (boxes[:, 2] - boxes[:, 0]) / w
    pred_labels[:, 4] = (boxes[:, 3] - boxes[:, 1]) / h
    return pred_labels

# Inputs: predicted_labels, output_path.
# Purpose: Save predicted YOLO labels to a text file.
# Printing: does not print.
# Output: writes output_path and returns None.
def save_predicted_labels(predicted_labels, output_path):
    """<details>
    <summary>Write predicted labels in YOLO text format.</summary>

    Inputs:
      - predicted_labels: array-like rows of class, x_center, y_center, width,
        height.
      - output_path: destination .txt path.
    Purpose:
      Persist model predictions so they can be inspected or re-used by file-based
      evaluation helpers.
    Method:
      Create the destination directory when needed and write one YOLO row per
      prediction; empty predictions create an empty file.
    Printed output:
      - none
    Return value:
      - None.
    Previous names:
      - breakdown2_yolo.save_predicted_labels
    </details>"""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    predicted_labels = normalize_yolo_label_array(predicted_labels)
    with open(output_path, "w") as file:
        for row in predicted_labels:
            file.write(f"{int(row[0])} {row[1]:.6f} {row[2]:.6f} {row[3]:.6f} {row[4]:.6f}\n")

# Inputs: image_path, model, pred_dir, ev_conf_thres, ev_nms_thres.
# Purpose: Predict one image path and return YOLO labels plus image shape.
# Printing: does not print.
# Output: returns predicted labels and image shape.
def predict_img_from_path(image_path, model, pred_dir=None, ev_conf_thres=0.5, ev_nms_thres=0.5):
    """<details>
    <summary>Run YOLO prediction for a concrete image path.</summary>

    Inputs:
      - image_path: path to an image file.
      - model: loaded PyTorch YOLO model.
      - pred_dir: optional directory where predicted .txt labels are written.
      - ev_conf_thres: confidence threshold for detection.
      - ev_nms_thres: non-maximum suppression threshold.
    Purpose:
      Adapt path-based split files to the existing predict_img /
      boxes_to_yolo_labels prediction workflow.
    Method:
      Read the image, run detect.detect_image(), convert boxes to YOLO labels,
      optionally save them, and return the labels with pixel image shape.
    Printed output:
      - none.
    Return value:
      - tuple of (predicted_labels, (height, width)).
    Previous names:
      - breakdown2_yolo.predict_labels_for_image
    </details>"""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"image not found or unreadable: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_shape = image_rgb.shape[:2]
    boxes = detect.detect_image(model, image_rgb, conf_thres=ev_conf_thres, nms_thres=ev_nms_thres)
    predicted_labels = boxes_to_yolo_labels(boxes, image_shape)

    if pred_dir is not None:
        filename = os.path.splitext(os.path.basename(str(image_path)))[0]
        save_predicted_labels(predicted_labels, os.path.join(pred_dir, filename + ".txt"))

    return predicted_labels, image_shape

# Inputs: filename, img_dir, model, img_size, cache_on_cpu.
# Purpose: Run only the YOLO forward pass once and return cacheable raw predictions.
# Printing: does not print.
# Output: returns a value.
def predict_img_raw(filename, img_dir, model, img_size=416, cache_on_cpu=True):
    """Run only the YOLO forward pass once and return cacheable raw predictions."""
    filename = filename.replace('.jpg', '').replace('.png', '').replace('.txt', '')
    img_file = os.path.join(img_dir, filename + ".jpg")
    if not os.path.exists(img_file):
        raise FileNotFoundError(f"Image not found: {img_file}")

    img = cv2.imread(img_file)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raw_predictions = detect.detect_image_raw(model, img, img_size=img_size)

    if cache_on_cpu:
        raw_predictions = raw_predictions.detach().cpu()

    return {
        "filename": filename,
        "raw_predictions": raw_predictions,
        "image_shape": img.shape[:2],
        "img_size": img_size,
    }

# Inputs: raw_prediction_record, ev_conf_thres, ev_nms_thres, pred_dir.
# Purpose: Apply confidence/NMS thresholds to cached raw predictions and return predict_img-style labels.
# Printing: does not print.
# Output: returns a value.
def filter_from_raw(raw_prediction_record, ev_conf_thres=0.5, ev_nms_thres=0.5, pred_dir=None):
    """Apply confidence/NMS thresholds to cached raw predictions and return predict_img-style labels."""
    raw_predictions = raw_prediction_record["raw_predictions"]
    image_shape = raw_prediction_record["image_shape"]
    img_size = raw_prediction_record.get("img_size", 416)
    filename = raw_prediction_record.get("filename", "prediction")

    boxes = detect.filter_non_max_suppression(
        raw_predictions.clone(),
        img_size=img_size,
        image_shape=image_shape,
        conf_thres=ev_conf_thres,
        nms_thres=ev_nms_thres,
    )
    pred_labels = boxes_to_yolo_labels(boxes.numpy(), image_shape)

    if pred_dir is not None:
        os.makedirs(pred_dir, exist_ok=True)
        pred_file = os.path.join(pred_dir, filename + ".txt")
        np.savetxt(pred_file, pred_labels, fmt="%d %.6f %.6f %.2f %.2f")

    return pred_labels

# Inputs: label_file.
# Purpose: Load YOLO labels from txt into shape (N, 5).
# Printing: does not print.
# Output: returns a value.
def load_yolo_labels(label_file):
    """Load YOLO labels from txt into shape (N, 5)."""
    if not os.path.exists(label_file) or os.path.getsize(label_file) == 0:
        return np.empty((0, 5), dtype=float)
    arr = np.loadtxt(label_file, ndmin=2)
    if arr.shape[1] < 3:
        raise ValueError(f"Label file has too few columns: {label_file}")
    return arr

# Inputs: labels, image_shape.
# Purpose: Convert YOLO label center coordinates into a stable 2D point array.
#          If image_shape is supplied, the result is returned in pixel coordinates;
#          otherwise it stays in normalized YOLO units.
# Printing: does not print.
# Output: returns a (N, 2) float array containing object center points.
def _yolo_center_points(labels, image_shape=None):
    labels = normalize_yolo_label_array(labels) if "normalize_yolo_label_array" in globals() else np.atleast_2d(np.asarray(labels, dtype=float))
    points = labels[:, 1:3].astype(float).copy()
    if image_shape is not None:
        h, w = image_shape[:2]
        points[:, 0] *= w
        points[:, 1] *= h
    return points

# Inputs: gt, pred, accepted_distance, image_shape.
# Purpose: Validate whether the supplied distance threshold matches label units.
#          If labels are normalized and accepted_distance appears to be in pixels,
#          this raises an informative error so evaluation thresholds are not misapplied.
# Printing: does not print.
# Output: returns None if units are consistent; raises ValueError on mismatch.
def _check_distance_units(gt, pred, accepted_distance, image_shape=None):
    if image_shape is None and accepted_distance > 1:
        gt = normalize_yolo_label_array(gt) if "normalize_yolo_label_array" in globals() else np.atleast_2d(np.asarray(gt, dtype=float))
        pred = normalize_yolo_label_array(pred) if "normalize_yolo_label_array" in globals() else np.atleast_2d(np.asarray(pred, dtype=float))
        coords = []
        if len(gt):
            coords.append(gt[:, 1:3])
        if len(pred):
            coords.append(pred[:, 1:3])
        if coords and np.nanmax(np.vstack(coords)) <= 1.0:
            raise ValueError(
                "accepted_distance looks like pixels, but labels are YOLO-normalized and no image_shape was supplied. "
                "Pass image_shape=(height, width), or call evaluate_prediction_from_files(..., image_dir=...)."
            )

# Inputs: filename, image_dir.
# Purpose: Find the matching image file for a label and return its pixel shape.
#          This is used when evaluation requires converting normalized label centers
#          into absolute pixel distances.
# Printing: does not print.
# Output: returns a (height, width) tuple for the resolved image.
def image_shape_for_label(filename, image_dir):
    filename = filename.replace('.jpg', '').replace('.png', '').replace('.txt', '')
    for ext in (".jpg", ".png", ".tif", ".tiff"):
        img_file = os.path.join(image_dir, filename + ext)
        if os.path.exists(img_file):
            img = cv2.imread(img_file)
            if img is None:
                raise ValueError(f"Could not read image: {img_file}")
            return img.shape[:2]
    raise FileNotFoundError(f"No image found for {filename} in {image_dir}")

# Inputs: filename, gt_dir, pred_dir, image_dir.
# Purpose: Infer the corresponding image shape from ground-truth/prediction directories.
#          This allows evaluation to work without always passing image_dir explicitly.
# Printing: does not print.
# Output: returns a (height, width) tuple when found, otherwise None.
def infer_image_shape_from_dirs(filename, gt_dir=None, pred_dir=None, image_dir=None):
    if image_dir is not None:
        return image_shape_for_label(filename, image_dir)
    for label_dir in (gt_dir, pred_dir):
        if label_dir is None:
            continue
        candidate = os.path.join(os.path.dirname(label_dir), "images")
        if os.path.isdir(candidate):
            return image_shape_for_label(filename, candidate)
    return None

# Inputs: gt, pred, metric, image_shape.
# Purpose: Compute pairwise center-point distances between ground truth and predictions.
#          When image_shape is supplied, the distances are expressed in pixels;
#          otherwise the distances remain in YOLO-normalized units.
# Printing: does not print.
# Output: returns a pandas DataFrame of distances indexed by gt and pred identifiers.
def distance_matrix_multiclass(gt, pred, metric="euclidean", image_shape=None):
    from sklearn.metrics import pairwise_distances

    _check_distance_units(gt, pred, accepted_distance=1 if image_shape is not None else 2, image_shape=image_shape)
    gt = normalize_yolo_label_array(gt) if "normalize_yolo_label_array" in globals() else np.atleast_2d(np.asarray(gt, dtype=float))
    pred = normalize_yolo_label_array(pred) if "normalize_yolo_label_array" in globals() else np.atleast_2d(np.asarray(pred, dtype=float))

    # Use only x_center, y_center for localisation. If image_shape is supplied,
    # distances are in pixels; otherwise they remain in normalized YOLO units.
    D = pairwise_distances(
        _yolo_center_points(gt, image_shape=image_shape),
        _yolo_center_points(pred, image_shape=image_shape),
        metric=metric,
    )

    gt_index = [f"{i}_{int(c)}" for i, c in enumerate(gt[:, 0])]
    pred_index = [f"{j}_{int(c)}" for j, c in enumerate(pred[:, 0])]

    return pd.DataFrame(D, index=gt_index, columns=pred_index)

# Inputs: labels.
# Purpose: Return YOLO labels as a stable (N, 5) float array.
# Printing: does not print.
# Output: returns a value.
def normalize_yolo_label_array(labels):
    """Return YOLO labels as a stable (N, 5) float array."""
    labels = np.asarray(labels, dtype=float)
    if labels.size == 0:
        return np.empty((0, 5), dtype=float)
    return np.atleast_2d(labels)

# Inputs: gt, pred, accepted_distance, image_shape.
# Purpose: Fast NumPy-only version of the per-image matching logic.
# Printing: does not print.
# Output: returns a value.
def evaluate_prediction_fast_arrays(gt, pred, accepted_distance=5, image_shape=None):
    """Fast NumPy-only version of the per-image matching logic.

    We use this inside Bayesian optimisation because the BO loop evaluates many
    threshold combinations. Avoiding pandas DataFrames and string class indices
    keeps the metric calculation much cheaper while preserving the same counts.
    """
    gt = normalize_yolo_label_array(gt)
    pred = normalize_yolo_label_array(pred)
    _check_distance_units(gt, pred, accepted_distance, image_shape=image_shape)

    n_gt = len(gt)
    n_pred = len(pred)
    if n_gt == 0:
        raise ValueError("Fast evaluation expects at least one manual point.")

    pic_stats = stat_pic()
    pic_stats.manual_p = n_gt
    pic_stats.pred_p = n_pred

    classes_manual = gt[:, 0].astype(int)
    pic_stats.manual_class_0 = int(np.sum(classes_manual == 0))
    pic_stats.manual_class_1 = int(np.sum(classes_manual == 1))

    if n_pred == 0:
        pic_stats.set_annotated()
        pic_stats.manual_p = n_gt
        pic_stats.manual_class_0 = int(np.sum(classes_manual == 0))
        pic_stats.manual_class_1 = int(np.sum(classes_manual == 1))
        pic_stats.FN = n_gt
        return pic_stats

    classes_pred = pred[:, 0].astype(int)
    pic_stats.pred_class_counts = {int(cls): int(np.sum(classes_pred == cls)) for cls in np.unique(classes_pred)}
    gt_points = _yolo_center_points(gt, image_shape=image_shape)
    pred_points = _yolo_center_points(pred, image_shape=image_shape)
    diff = gt_points[:, None, :] - pred_points[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=2))

    pred_assigned = np.zeros(n_pred, dtype=bool)
    manual_matched = np.zeros(n_gt, dtype=bool)

    candidate_indices = np.argwhere(distances <= accepted_distance)
    if len(candidate_indices) > 0:
        candidate_distances = distances[candidate_indices[:, 0], candidate_indices[:, 1]]
        for order_idx in np.argsort(candidate_distances):
            manual_idx, pred_idx = candidate_indices[order_idx]
            if manual_matched[manual_idx] or pred_assigned[pred_idx]:
                continue

            manual_matched[manual_idx] = True
            pred_assigned[pred_idx] = True
            pic_stats.TP_loc += 1

            manual_class = classes_manual[manual_idx]
            pred_class = classes_pred[pred_idx]

            key = (int(manual_class), int(pred_class))
            pic_stats.class_assign[key] = pic_stats.class_assign.get(key, 0) + 1

            if manual_class == pred_class:
                pic_stats.TP += 1
            elif manual_class == 0 and pred_class == 1:
                pic_stats.teen += 1
            elif manual_class == 1 and pred_class == 0:
                pic_stats.childish += 1
            else:
                pic_stats.out_of_class += 1

    pic_stats.FN = int(np.sum(~manual_matched))

    unmatched_pred_idx = np.where(~pred_assigned)[0]
    if len(unmatched_pred_idx) > 0:
        close_to_any_manual = np.any(distances[:, unmatched_pred_idx] <= accepted_distance, axis=0)
        pic_stats.OD = int(np.sum(close_to_any_manual))
        pic_stats.NH = int(np.sum(~close_to_any_manual))

    pic_stats.FP = pic_stats.OD + pic_stats.NH
    return pic_stats

class statistix:
    """Stores aggregated evaluation statistics over multiple images."""

    # Inputs: self.
    # Purpose: Initialize the aggregate statistics container for a multi-image evaluation.
    #          It tracks detection counts, false alarms, missed points, and class assignment totals.
    # Printing: does not print.
    # Output: no explicit return value.
    def __init__(self):
        self.num_pic = 0
        self.n_not_annotated_pics = 0

        # Class assignment matrix stored as a flat dict {(gt_class, pred_class): count}.
        # This replaces the previous pd.DataFrame approach.
        # Working on pandas arrays is very convenient for various multiclass assignment
        # within one matrix, but not very computationally fast.
        # The dict avoids the O(n²) reindex + addition on every image merge,
        # reducing the cost to O(k) where k is the number of non-zero cells (usually 2–4
        # for a binary problem). The full confusion matrix is reconstructed on demand
        # for printing only.
        self.class_assign = {}
        self.pred_class_counts = {}

        # totals
        self.total_manual_points = 0
        self.total_predicted_points = 0
        self.total_TP = 0
        self.total_TP_loc = 0
        self.total_FP = 0
        self.total_FN = 0
        self.total_OD = 0
        self.total_NH = 0
        self.total_new_class = 0

        # classification special
        self.total_teen = 0
        self.total_childish = 0
        self.total_class_0 = 0
        self.total_class_1 = 0

    # Inputs: self, pic.
    # Purpose: Accumulate one image-level evaluation result into the global aggregate.
    #          This updates counts, matched/unmatched statistics, and class assignment totals.
    # Printing: does not print.
    # Output: no explicit return value.
    def add_pic(self, pic: "stat_pic"):
        """Add one image's statistics to the aggregated totals."""
        self.num_pic += 1
        self.n_not_annotated_pics += pic.annotated_pic

        self.total_manual_points += pic.manual_p
        self.total_predicted_points += pic.pred_p

        self.total_TP += pic.TP
        self.total_TP_loc += pic.TP_loc
        self.total_FP += pic.FP
        self.total_FN += pic.FN
        self.total_OD += pic.OD
        self.total_NH += pic.NH

        self.total_new_class += pic.out_of_class

        self.total_teen += pic.teen
        self.total_childish += pic.childish
        self.total_class_0 += pic.manual_class_0
        self.total_class_1 += pic.manual_class_1

        # add the class assignment matrix to a global context.
        # O(k) dict merge instead of O(n²) DataFrame reindex + addition.
        if pic.class_assign:
            for key, v in pic.class_assign.items():
                self.class_assign[key] = self.class_assign.get(key, 0) + v
        if pic.pred_class_counts:
            for key, v in pic.pred_class_counts.items():
                self.pred_class_counts[key] = self.pred_class_counts.get(key, 0) + v

    # Inputs: self, pic.
    # Purpose: Add one image result using the faster dict-based merge path.
    #          This avoids pandas overhead during repeated Bayesian optimisation runs.
    # Printing: does not print.
    # Output: no explicit return value.
    def add_pic_fast(self, pic: "stat_pic"):
        """Add one picture with cheap dict-based class-assignment merging.

        This is meant for repeated BO evaluations where pandas class-assignment
        matrices would add overhead.
        """
        self.num_pic += 1
        self.n_not_annotated_pics += pic.annotated_pic
        self.total_manual_points += pic.manual_p
        self.total_predicted_points += pic.pred_p
        self.total_TP += pic.TP
        self.total_TP_loc += pic.TP_loc
        self.total_FP += pic.FP
        self.total_FN += pic.FN
        self.total_OD += pic.OD
        self.total_NH += pic.NH
        self.total_new_class += pic.out_of_class
        self.total_teen += pic.teen
        self.total_childish += pic.childish
        self.total_class_0 += pic.manual_class_0
        self.total_class_1 += pic.manual_class_1
        if pic.class_assign:
            for key, v in pic.class_assign.items():
                self.class_assign[key] = self.class_assign.get(key, 0) + v
        if pic.pred_class_counts:
            for key, v in pic.pred_class_counts.items():
                self.pred_class_counts[key] = self.pred_class_counts.get(key, 0) + v

    # Inputs: self, beta.
    # Purpose: Compute aggregated metrics over all images.
    # Printing: does not print.
    # Output: returns a value.
    def compute_metrics(self, beta=0.5):
        """Compute aggregated metrics over all images.

        Parameters
        ----------
        beta : float
            The β parameter for the Fβ score. β < 1 weights precision more strongly,
            β > 1 weights recall more strongly. Defaults to 0.5 (precision-weighted),
            which is appropriate when over-detection is more costly than missing a point.
        """
        precision_loc = self.total_TP_loc / (self.total_TP_loc + self.total_FP) if (self.total_TP_loc + self.total_FP) > 0 else 0
        recall_loc    = self.total_TP_loc / (self.total_TP_loc + self.total_FN) if (self.total_TP_loc + self.total_FN) > 0 else 0
        f1_loc        = 2 * precision_loc * recall_loc / (precision_loc + recall_loc) if (precision_loc + recall_loc) > 0 else 0

        # Fβ: generalised harmonic mean of precision and recall with tunable weight.
        b2 = beta ** 2
        fb_loc = (1 + b2) * precision_loc * recall_loc / (b2 * precision_loc + recall_loc) if (b2 * precision_loc + recall_loc) > 0 else 0

        over_detection_rate = self.total_OD / self.total_predicted_points if self.total_predicted_points > 0 else 0
        no_hit_point_rate   = self.total_NH / self.total_predicted_points if self.total_predicted_points > 0 else 0
        teen_ratio          = self.total_teen     / self.total_class_0 if self.total_class_0 > 0 else 0
        childish_ratio      = self.total_childish / self.total_class_1 if self.total_class_1 > 0 else 0

        return {
            "beta": beta,
            "num_pic": self.num_pic,
            "not_annotated_pics": self.n_not_annotated_pics,
            "TP_loc": self.total_TP_loc,
            "TP": self.total_TP,
            "FN": self.total_FN,
            "OD": self.total_OD,
            "NH": self.total_NH,
            "FP": self.total_FP,
            "New_Class": self.total_new_class,
            "Precision_loc": precision_loc,
            "Recall_loc": recall_loc,
            "F1_loc": f1_loc,
            "Fb_loc": fb_loc,
            "Over_detection_rate": over_detection_rate,
            "No_hit_point_rate": no_hit_point_rate,
            "Teen_ratio": teen_ratio,
            "Childish_ratio": childish_ratio,
        }

    # Inputs: self.
    # Purpose: Reconstruct and print the confusion matrix from the tuple-dict on demand.
    # Printing: prints status/messages.
    # Output: no explicit return value.
    def print_class_matrix(self):
        """Reconstruct and print the confusion matrix from the tuple-dict on demand."""
        if not self.class_assign:
            print("No class assignment data available.")
            return
        all_classes = sorted(set(gt for gt, _ in self.class_assign) | set(p for _, p in self.class_assign))
        header = "GT \\ Pred  " + "  ".join(f"{c:>6}" for c in all_classes)
        print(header)
        for gt in all_classes:
            row = "  ".join(f"{self.class_assign.get((gt, p), 0):>6}" for p in all_classes)
            print(f"  {gt:<9}{row}")

    # Inputs: self, definitions, beta.
    # Purpose: Print aggregated evaluation metrics and interpret the key statistics.
    #          Useful for observing total TP/FN/FP counts and class-level scoring.
    # Printing: prints status/messages.
    # Output: no explicit return value.
    def print_values(self, definitions=True, beta=0.5):
        metrics = self.compute_metrics(beta=beta)
        print("\n========== Aggregated Results ==========")

        print("\n-- Counts --")
        print(f"Number of pictures: {metrics['num_pic']}")
        print(f"Not annotated pictures: {metrics['not_annotated_pics']}")
        print(f"TP_loc: {metrics['TP_loc']}, TP: {metrics['TP']}, FN: {metrics['FN']}, OD: {metrics['OD']}, NH: {metrics['NH']}, FP: {metrics['FP']}, New_Class: {metrics['New_Class']}")

        print("\n-- Rates --")
        print(f"Precision_loc: {metrics['Precision_loc']:.3f}, Recall_loc: {metrics['Recall_loc']:.3f}, F1_loc: {metrics['F1_loc']:.3f}")
        print(f"Fb_loc (β={beta}): {metrics['Fb_loc']:.3f}  ({'precision-weighted' if beta < 1 else 'recall-weighted' if beta > 1 else 'balanced'})")
        print(f"Over_detection_rate: {metrics['Over_detection_rate']:.3f}, No_hit_point_rate: {metrics['No_hit_point_rate']:.3f}")
        print(f"Teen_ratio: {metrics['Teen_ratio']:.3f}, Childish_ratio: {metrics['Childish_ratio']:.3f}")

        if self.class_assign:
            class_metrics = self.class_assign_eval(beta=beta)
            print(f"micro_Fb (β={beta}): {class_metrics['__micro__'][f'F{beta}']:.3f}")
            print(f"macro_Fb (β={beta}): {class_metrics['__macro__'][f'F{beta}']:.3f}")
            print(f"weighted_macro_Fb (β={beta}): {class_metrics['__weighted_macro__'][f'F{beta}']:.3f}")
            print("\n-- Class Assignment Matrix (Aggregated) --")
            self.print_class_matrix()

        if definitions:
            print("\n-- Definitions --")
            print("TP_loc: matched pairs within accepted distance threshold (localisation correct, class ignored)")
            print("TP: classification was correct among matched pairs")
            print("FN: manual points not matched to any prediction within threshold")
            print("OD: unmatched predictions that were close to at least one manual point")
            print("NH: unmatched predictions not close to any manual point")
            print("FP: total unmatched predictions (OD + NH)")
            print("New_Class: predictions matched to a class not present in manual annotation")
            print("Over_detection_rate: proportion of predictions that were over-detections (OD) relative to all predictions")
            print("No_hit_point_rate: proportion of predictions not matched to any manual point")
            print("Teen_ratio: proportion of class 0 (grown) manual points predicted as class 1 (baby)")
            print("Childish_ratio: proportion of class 1 (baby) manual points predicted as class 0 (grown)")
            print(f"Fb_loc: Fβ score with β={beta}. β < 1 weights precision more, β > 1 weights recall more.")
            print(f"weighted_macro_Fb: per-class Fβ at β={beta} averaged with GT class-frequency weights; can be included in bo_objective_components.")

    # Inputs: self, beta.
    # Purpose: Compute per-class precision, recall, and Fβ from aggregated class assignment counts.
    # Printing: does not print.
    # Output: returns a dictionary of per-class metrics and macro/micro summaries.
    def class_assign_eval(self, beta=0.5):
        """Compute per-class precision, recall, and Fβ from the assignment dict.

        The Fβ score is the generalised F-score with tunable β.
        β < 1 weights precision more strongly, β > 1 weights recall more strongly.
        Defaults to 0.5 (precision-weighted), appropriate when over-detection is more
        costly than missing a point.

        Also computes a micro-average across all classes under the key '__micro__'.
        The micro-average pools all TP, FP, FN before computing the score, so it
        naturally reflects imbalance: if the baby class is never predicted, its TP=0
        drags the score down immediately without requiring manual class weighting.
        Weighted macro Fβ can be used as the BO objective when selected by
        bo_performance_metric; the beta value is supplied by the caller.
        """
        if not self.class_assign and not self.pred_class_counts:
            raise ValueError("Class assignment matrix not computed yet.")

        b2 = beta ** 2
        gt_class_counts = {
            0: getattr(self, "total_class_0", getattr(self, "manual_class_0", 0)),
            1: getattr(self, "total_class_1", getattr(self, "manual_class_1", 0)),
        }
        pred_class_counts = getattr(self, "pred_class_counts", {})
        all_classes = sorted(
            set(gt for gt, _ in self.class_assign) |
            set(p for _, p in self.class_assign) |
            set(cls for cls, count in gt_class_counts.items() if count > 0) |
            set(pred_class_counts)
        )
        class_metrics = {}

        total_TP = total_FP = total_FN = 0

        for cls in all_classes:
            tp = self.class_assign.get((cls, cls), 0)
            pred_count = pred_class_counts.get(cls, sum(v for (gt, p), v in self.class_assign.items() if p == cls))
            gt_count = gt_class_counts.get(cls, sum(v for (gt, p), v in self.class_assign.items() if gt == cls))
            fp = max(pred_count - tp, 0)
            fn = max(gt_count - tp, 0)

            total_TP += tp
            total_FP += fp
            total_FN += fn

            p_  = tp / pred_count if pred_count > 0 else 0
            r   = tp / gt_count if gt_count > 0 else 0
            fb  = (1 + b2) * p_ * r / (b2 * p_ + r) if (b2 * p_ + r) > 0 else 0

            class_metrics[cls] = {
                "precision": p_,
                "recall":    r,
                f"F{beta}":  fb,
            }

        # micro average
        mp  = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
        mr  = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
        mfb = (1 + b2) * mp * mr / (b2 * mp + mr) if (b2 * mp + mr) > 0 else 0

        class_metrics["__micro__"] = {
            "precision": mp,
            "recall":    mr,
            f"F{beta}":  mfb,
        }

        if all_classes:
            class_metrics["__macro__"] = {
                "precision": sum(class_metrics[cls]["precision"] for cls in all_classes) / len(all_classes),
                "recall":    sum(class_metrics[cls]["recall"] for cls in all_classes) / len(all_classes),
                f"F{beta}":  sum(class_metrics[cls][f"F{beta}"] for cls in all_classes) / len(all_classes),
            }
        else:
            class_metrics["__macro__"] = {"precision": 0.0, "recall": 0.0, f"F{beta}": 0.0}

        total_gt_assignments = sum(gt_class_counts.get(cls, 0) for cls in all_classes)
        wp = wr = wfb = 0

        for cls in all_classes:
            gt_count = gt_class_counts.get(cls, 0)
            weight = gt_count / total_gt_assignments if total_gt_assignments > 0 else 0  # GT class frequency
            wp  += weight * class_metrics[cls]["precision"]
            wr  += weight * class_metrics[cls]["recall"]
            wfb += weight * class_metrics[cls][f"F{beta}"]

        class_metrics["__weighted_macro__"] = {
            "precision": wp,
            "recall":    wr,
            f"F{beta}":  wfb,
        }

        return class_metrics

class stat_pic(statistix):

    # Inputs: self.
    # Purpose: Initialize per-image evaluation counters and class assignment bookkeeping.
    #          This object stores one picture's matched/unmatched statistics and classification errors.
    # Printing: does not print.
    # Output: no explicit return value.
    def __init__(self):

        # Class assignment stored as a flat dict {(gt_class, pred_class): count}.
        # Replaces the pd.DataFrame for cheaper accumulation — reconstructed on demand for printing.
        self.class_assign = {}
        self.pred_class_counts = {}

        self.annotated_pic = 0

        # counts
        self.pred_p = 0
        self.manual_p = 0

        # detection
        self.TP_loc = 0      # all matched pairs (class ignored)
        self.FP = 0
        self.FN = 0
        self.OD = 0
        self.NH = 0

        # classification (only matched pairs)
        self.TP = 0          # correctly classified
        self.childish = 0
        self.teen = 0
        self.out_of_class = 0

        # manual class counts (real GT distribution)
        self.manual_class_0 = 0
        self.manual_class_1 = 0

    # Inputs: self.
    # Purpose: Reset all per-image statistics to zero.
    #          Used when starting a new picture evaluation or clearing state before reuse.
    # Printing: does not print.
    # Output: no explicit return value.
    def set_0(self):

        self.class_assign = {}
        self.pred_class_counts = {}
        self.pred_p = 0
        self.manual_p = 0

        self.TP_loc = 0
        self.TP = 0
        self.FP = 0
        self.FN = 0
        self.OD = 0
        self.NH = 0

        self.childish = 0
        self.teen = 0
        self.out_of_class = 0

        self.manual_class_0 = 0
        self.manual_class_1 = 0

    # Inputs: self.
    # Purpose: Reset the per-image statistics and mark this picture as annotated with no ground truth points.
    #          This indicates that the image contained labels that were intentionally omitted or unavailable.
    # Printing: does not print.
    # Output: no explicit return value.
    def set_annotated(self):
        self.set_0()
        self.annotated_pic = 1

    # Inputs: self, distance_df, accepted_distance.
    # Purpose: Perform greedy matching between manual and predicted points using the distance matrix.
    #          Updates TP, FN, OD, NH, FP and class assignment counts for the image.
    # Printing: prints warnings only when matching candidates overflow expected thresholds.
    # Output: no explicit return value.
    def calculate(self, distance_df, accepted_distance):

        D = distance_df.values
        self.manual_p, self.pred_p = D.shape

        if self.manual_p == 0:
            raise ValueError("There are no manual points in this picture.")
        if self.pred_p == 0:
            self.set_annotated()

        pred_assigned   = np.zeros(self.pred_p,   dtype=bool)
        manual_matched  = np.zeros(self.manual_p,  dtype=bool)

        classes_pred   = distance_df.columns.str.split("_").str[1].astype(int)
        classes_manual = distance_df.index.str.split("_").str[1].astype(int)
        self.pred_class_counts = {int(cls): int(np.sum(classes_pred == cls)) for cls in np.unique(classes_pred)}

        # --- real GT distribution (all GT, not only matched ones)
        self.manual_class_0 = np.sum(classes_manual == 0)
        self.manual_class_1 = np.sum(classes_manual == 1)

        # ---- greedy matching ----
        candidates = [
            (i, j, D[i, j])
            for i in range(self.manual_p)
            for j in range(self.pred_p)
            if D[i, j] <= accepted_distance
        ]

        # Warning: too many candidates for one GT
        candidate_counts = np.sum(D <= accepted_distance, axis=1)
        overflow = candidate_counts[candidate_counts >= 3]

        if len(overflow) > 0:
            mean_ratio = (overflow / self.pred_p).mean()  # ratio relative to all predictions
            warnings.warn(
                f"{len(overflow)} GT points have ≥3 candidates within threshold {accepted_distance}. "
                f"Mean candidates per GT: {overflow.mean():.2f}, Mean ratio/all predictions: {mean_ratio:.2f}",
                UserWarning
            )

        # Assignment of candidates:
        candidates.sort(key=lambda x: x[2])

        for i, j, dist in candidates:

            if not manual_matched[i] and not pred_assigned[j]:

                manual_matched[i] = True
                pred_assigned[j]  = True

                self.TP_loc += 1

                c_manual = int(classes_manual[i])
                c_pred   = int(classes_pred[j])

                # store in flat dict — same information as the old DataFrame,
                # reconstructed on demand for printing
                key = (c_manual, c_pred)
                self.class_assign[key] = self.class_assign.get(key, 0) + 1

                if c_manual == c_pred:
                    self.TP += 1
                elif c_manual == 0 and c_pred == 1:
                    self.teen += 1
                elif c_manual == 1 and c_pred == 0:
                    self.childish += 1
                else:
                    self.out_of_class += 1

        # unmatched GT
        self.FN = int(np.sum(~manual_matched))

        # unmatched predictions → OD / NH
        unmatched_pred_idx = np.where(~pred_assigned)[0]

        if len(unmatched_pred_idx) > 0:
            close_to_any_manual = np.any(
                D[:, unmatched_pred_idx] <= accepted_distance,
                axis=0
            )
            self.OD = int(np.sum(close_to_any_manual))
            self.NH = int(np.sum(~close_to_any_manual))
        else:
            self.OD = 0
            self.NH = 0

        self.FP = self.OD + self.NH

        if self.TP_loc + self.FN != self.manual_p:
            raise AssertionError("Bijective matching invariant failed: TP_loc + FN must equal manual points.")
        if self.TP_loc + self.FP != self.pred_p:
            raise AssertionError("Bijective matching invariant failed: TP_loc + FP must equal predicted points.")

        # warning if OD too high (relative to predictions)
        if self.pred_p > 0:
            od_ratio = self.OD / self.pred_p
            if od_ratio > 0.3:
                print(
                    f"[Warning] High proportion of over-detections ({od_ratio:.2f}). "
                    f"Consider lowering accepted_distance."
                )

    # Inputs: self, verbose, beta.
    # Purpose: Helper used by this workflow.
    # Printing: prints status/messages.
    # Output: no explicit return value.
    def stats(self, verbose=True, beta=0.5):

        # ----- Detection metrics (localisation only) -----

        precision_loc = (
            self.TP_loc / (self.TP_loc + self.FP)
            if (self.TP_loc + self.FP) > 0 else 0
        )

        recall_loc = (
            self.TP_loc / (self.TP_loc + self.FN)
            if (self.TP_loc + self.FN) > 0 else 0
        )

        f1_loc = (
            2 * precision_loc * recall_loc /
            (precision_loc + recall_loc)
            if (precision_loc + recall_loc) > 0 else 0
        )

        # Fβ for localisation
        b2 = beta ** 2
        fb_loc = (
            (1 + b2) * precision_loc * recall_loc /
            (b2 * precision_loc + recall_loc)
            if (b2 * precision_loc + recall_loc) > 0 else 0
        )

        over_detection_rate = (
            self.OD / self.pred_p if self.pred_p > 0 else 0
        )

        # ----- Classification error ratios (relative to real GT counts) -----

        teen_rate = (
            self.teen / self.manual_class_0
            if self.manual_class_0 > 0 else 0
        )

        childish_rate = (
            self.childish / self.manual_class_1
            if self.manual_class_1 > 0 else 0
        )

        if verbose:

            print("\n========== Results ==========")

            # Numbers

            print("\n-- Detection --")
            print(f"TP_loc: {self.TP_loc}")
            print(f"TP: {self.TP}")
            print(f"FN: {self.FN}")
            print(f"OD: {self.OD}")
            print(f"NH: {self.NH}")
            print(f"FP: {self.FP}")
            print(f"New_Class: {self.out_of_class}")

            print("\n-- Rates --")
            print(f"Over_detection_rate: {round(over_detection_rate,4)}")
            print(f"Teen_ratio: {round(teen_rate,4)}")
            print(f"Childish_ratio: {round(childish_rate,4)}")

            print("\n-- Localisation --")
            print(f"Precision_loc: {round(precision_loc,4)}")
            print(f"Recall_loc: {round(recall_loc,4)}")
            print(f"F1_loc: {round(f1_loc,4)}")
            print(f"Fb_loc (β={beta}): {round(fb_loc,4)}  ({'precision-weighted' if beta < 1 else 'recall-weighted' if beta > 1 else 'balanced'})")
            if self.class_assign:
                class_metrics = self.class_assign_eval(beta=beta)
                print(f"micro_Fb (β={beta}): {round(class_metrics['__micro__'][f'F{beta}'],4)}")
                print(f"macro_Fb (β={beta}): {round(class_metrics['__macro__'][f'F{beta}'],4)}")
                print(f"weighted_macro_Fb (β={beta}): {round(class_metrics['__weighted_macro__'][f'F{beta}'],4)}")

            print("\n========== Definitions ==========")

            print("TP_loc: matched pairs within the accepted distance threshold (localisation correct, class ignored).")
            print("TP: classification was correct among the matched pairs.")
            print("FN: manual points that were not matched to any prediction within the accepted distance threshold.")
            print("OD: unmatched predictions that were close to at least one manual point (greedy over-assignment).")
            print("NH: unmatched predictions that were not close to any manual point.")
            print("FP: total unmatched predictions (OD + NH).")
            print("New_Class: predictions matched to a class not present in the corresponding manual annotation.")
            print("Over_detection_rate: proportion of predictions that were over-detections (OD) relative to all predictions.")
            print("Teen_ratio: proportion of class 0 (grown) manual points predicted as class 1 (baby), relative to all class 0 manual points.")
            print("Childish_ratio: proportion of class 1 (baby) manual points predicted as class 0 (grown), relative to all class 1 manual points.")
            print(f"Fb_loc: Fβ score with β={beta}. β < 1 weights precision more, β > 1 weights recall more.")
            print(f"weighted_macro_Fb: per-class Fβ at β={beta} averaged with GT class-frequency weights; can be included in bo_objective_components.")

            print()

# Inputs: pic_or_agg, beta, verbose.
# Purpose: Print or return per-class precision/recall/Fβ metrics based on aggregated assignment data.
#          This is useful for understanding misclassification patterns beyond overall detection scores.
# Printing: prints status/messages when verbose=True.
# Output: returns a dictionary of class-level metrics.
def evaluate_classes(pic_or_agg, beta=0.5, verbose=True):
    class_metrics = pic_or_agg.class_assign_eval(beta=beta)

    if verbose:
        f_key = f"F{beta}"
        print(f"{'class':>18}  {'precision':>10}  {'recall':>10}  {'Fβ':>10}")
        for cls, values in class_metrics.items():
            print(f"{str(cls):>18}  {values['precision']:>10.3f}  {values['recall']:>10.3f}  {values[f_key]:>10.3f}")

    return class_metrics

# Inputs: filename, gt_dir, pred_dir, accepted_distance, definitions, print_results, fast, beta, image_dir, image_shape.
# Purpose: Evaluate one prediction from label files using either the readable or fast path.
# Printing: does not print.
# Output: returns a value.
def evaluate_prediction_from_files(filename, gt_dir, pred_dir, accepted_distance=5, definitions=True, print_results=True, fast=False, beta=0.5, image_dir=None, image_shape=None):
    """Evaluate one prediction from label files using either the readable or fast path."""
    filename = filename.replace('.jpg', '').replace('.png', '').replace('.txt', '')
    gt_file = os.path.join(gt_dir, filename + ".txt")
    pred_file = os.path.join(pred_dir, filename + ".txt")

    gt = load_yolo_labels(gt_file)
    pred = load_yolo_labels(pred_file)
    if image_shape is None:
        image_shape = infer_image_shape_from_dirs(filename, gt_dir=gt_dir, pred_dir=pred_dir, image_dir=image_dir)

    return evaluate_prediction(
        gt,
        pred,
        accepted_distance=accepted_distance,
        definitions=definitions,
        filename=filename,
        print_results=print_results,
        fast=fast,
        beta=beta,
        image_shape=image_shape,
    )

# Inputs: gt, pred, accepted_distance, definitions, filename, print_results, fast, beta, image_shape.
# Purpose: Evaluate one prediction from in-memory YOLO label arrays.
# Printing: prints status/messages.
# Output: returns a value.
def evaluate_prediction(gt, pred, accepted_distance=5, definitions=True, filename="prediction", print_results=True, fast=False, beta=0.5, image_shape=None):
    """Evaluate one prediction from in-memory YOLO label arrays.

    Parameters
    ----------
    gt : array-like
        Ground-truth labels in YOLO format: class, x_center, y_center, width, height.
    pred : array-like
        Predicted labels in YOLO format, for example the return value of predict_img().
    accepted_distance : float
        Maximum center-point distance accepted as a localization match.
    definitions : bool
        Whether statistix.print_values prints metric definitions.
    filename : str
        Optional label used only for printed messages.
    print_results : bool
        Whether to print per-image evaluation messages and aggregated metrics.
    fast : bool
        If True, use a NumPy-only matching path for repeated BO evaluations.
    beta : float
        The beta parameter used for printed F-beta metrics.
    image_shape : tuple, optional
        Image shape as (height, width). Required when using pixel accepted_distance with YOLO-normalized labels.
    """
    if "stat_pic" not in globals() or "statistix" not in globals():
        raise RuntimeError(
            "stat_pic/statistix are not defined yet. Run the statistics class cell first."
        )

    gt = normalize_yolo_label_array(gt)
    pred = normalize_yolo_label_array(pred)

    _check_distance_units(gt, pred, accepted_distance, image_shape=image_shape)

    n_gt = len(gt)
    n_pred = len(pred)

    if n_gt == 0 and n_pred == 0:
        if print_results:
            print(f"Evaluation {filename}: no GT and no predictions.")
        return None, None

    if n_gt == 0:
        if print_results:
            print(f"Evaluation {filename}: GT empty and all predictions are FP ({n_pred}).")
        return None, None

    if fast:
        pic_stats = evaluate_prediction_fast_arrays(gt, pred, accepted_distance=accepted_distance, image_shape=image_shape)
    else:
        pic_stats = stat_pic()

        if n_pred == 0:
            # Keep behavior consistent with evaluate_prediction_from_files for missing predictions.
            pic_stats.set_annotated()
            pic_stats.manual_p = n_gt
            if gt.shape[1] >= 1:
                pic_stats.manual_class_0 = int(np.sum(gt[:, 0] == 0))
                pic_stats.manual_class_1 = int(np.sum(gt[:, 0] == 1))
            pic_stats.FN = n_gt
        else:
            distance_df = distance_matrix_multiclass(gt, pred, image_shape=image_shape)
            pic_stats.calculate(distance_df, accepted_distance)

    agg_stats = statistix()
    if fast:
        agg_stats.add_pic_fast(pic_stats)
    else:
        agg_stats.add_pic(pic_stats)

    if print_results:
        agg_stats.print_values(definitions, beta=beta)

    return pic_stats, agg_stats

# Inputs: dataset_stats, beta.
# Purpose: Map statistix metrics to the breakdown2_yolo CSV metric keys.
# Printing: does not print.
# Output: returns a dictionary.
def _csv_metrics_from_stats(dataset_stats, beta=0.5):
    """<details>
    <summary>Convert aggregate statistics to breakdown2_yolo CSV metric keys.</summary>

    Inputs:
      - dataset_stats: statistix object containing aggregate evaluation counts.
      - beta: beta value used for the F-beta localization score.
    Purpose:
      Keep breakdown2_yolo CSV rows stable while using the shared evaluation
      classes from this module.
    Method:
      Compute shared metrics, add legacy count aliases, and derive rates that
      are not named directly by statistix.compute_metrics().
    Printed output:
      - none
    Return value:
      - dictionary with the metric keys expected by breakdown2_yolo.py.
    Previous names:
      - breakdown2_yolo.Statistix.compute_metrics
    </details>"""
    metrics = dataset_stats.compute_metrics(beta=beta)
    new_class_rate = dataset_stats.total_new_class / dataset_stats.total_TP_loc if dataset_stats.total_TP_loc > 0 else 0

    return {
        "not_annotated_pics": metrics["not_annotated_pics"],
        "Recall_loc": metrics["Recall_loc"],
        "Sensitivity_loc": metrics["Recall_loc"],
        "Specificity_loc": metrics["Precision_loc"],
        "Over_detection_rate": metrics["Over_detection_rate"],
        "No_hit_point_rate": metrics["No_hit_point_rate"],
        "New_Class": metrics["New_Class"],
        "New_Class_Rate": new_class_rate,
        "Precision_loc": metrics["Precision_loc"],
        "F_beta": beta,
        "F_beta_loc": metrics["Fb_loc"],
        "F1_loc": metrics["F1_loc"],
        "TP_loc_Count": metrics["TP_loc"],
        "TP_Count": metrics["TP"],
        "FP_Count": metrics["FP"],
        "FN_Count": metrics["FN"],
        "OD_Count": metrics["OD"],
        "NH_Count": metrics["NH"],
        "Manual_Points": dataset_stats.total_manual_points,
        "Predicted_Points": dataset_stats.total_predicted_points,
        "Teen_ratio": metrics["Teen_ratio"],
        "Childish_ratio": metrics["Childish_ratio"],
    }


# Inputs: predicted_labels.
# Purpose: Build per-image stats for images with missing or empty ground-truth labels.
# Printing: does not print.
# Output: returns a stat_pic.
def _not_annotated_pic_stats(predicted_labels):
    pic_stats = stat_pic()
    pic_stats.annotated_pic = 1
    pic_stats.pred_p = len(predicted_labels)
    pic_stats.NH = len(predicted_labels)
    pic_stats.FP = len(predicted_labels)
    if len(predicted_labels):
        classes_pred = predicted_labels[:, 0].astype(int)
        pic_stats.pred_class_counts = {int(cls): int(np.sum(classes_pred == cls)) for cls in np.unique(classes_pred)}
    return pic_stats


# Inputs: ground_truth_labels.
# Purpose: Build per-image stats for annotated images with no predictions.
# Printing: does not print.
# Output: returns a stat_pic.
def _missed_prediction_pic_stats(ground_truth_labels):
    pic_stats = stat_pic()
    pic_stats.manual_p = len(ground_truth_labels)
    pic_stats.FN = len(ground_truth_labels)
    if len(ground_truth_labels):
        pic_stats.manual_class_0 = int(np.sum(ground_truth_labels[:, 0] == 0))
        pic_stats.manual_class_1 = int(np.sum(ground_truth_labels[:, 0] == 1))
    return pic_stats


# Inputs: model, split_file, gt_dir, pred_dir, accepted_distance, ev_conf_thres, ev_nms_thres, beta, print_results.
# Purpose: Evaluate a YOLO image split from image paths and ground-truth labels.
# Printing: optionally prints aggregate results.
# Output: returns evaluation duration and CSV-compatible metric dictionary.
def evaluate_image_split(
    model,
    split_file,
    gt_dir,
    pred_dir=None,
    accepted_distance=5,
    ev_conf_thres=0.5,
    ev_nms_thres=0.5,
    beta=0.5,
    print_results=True,
):
    """<details>
    <summary>Predict and evaluate every image in a YOLO split file.</summary>

    Inputs:
      - model: loaded PyTorch YOLO model.
      - split_file: text file containing image paths.
      - gt_dir: directory containing matching ground-truth YOLO labels.
      - pred_dir: optional directory for saved predictions.
      - accepted_distance: maximum center-point distance for localization hits.
      - ev_conf_thres: confidence threshold for prediction.
      - ev_nms_thres: NMS threshold for prediction.
      - beta: beta value for the F-beta localization metric.
      - print_results: whether to print aggregate statistics.
    Purpose:
      Replace the split-file evaluation code that used to live in
      breakdown2_yolo.py while preserving its CSV metric shape.
    Method:
      Read image paths, predict each image, load matching ground truth, evaluate
      with evaluate_prediction() while passing image_shape so pixel distances keep
      their meaning, and aggregate all per-image stat_pic results.
    Printed output:
      - aggregate metrics when print_results is True.
    Return value:
      - tuple of (formatted evaluation duration, CSV-compatible metric dict).
    Previous names:
      - breakdown2_yolo.evaluate_single_image
      - breakdown2_yolo.evaluate_test_split
      - breakdown2_yolo.StatPic
      - breakdown2_yolo.Statistix
      - breakdown2_yolo.fbeta_score
    </details>"""
    with open(split_file, "r") as file:
        image_paths = [line.strip() for line in file if line.strip()]

    dataset_stats = statistix()
    start_time = datetime.now()

    for image_path in image_paths:
        filename = os.path.splitext(os.path.basename(image_path))[0]
        gt_path = os.path.join(gt_dir, filename + ".txt")
        predicted_labels, image_shape = predict_img_from_path(
            image_path,
            model,
            pred_dir=pred_dir,
            ev_conf_thres=ev_conf_thres,
            ev_nms_thres=ev_nms_thres,
        )

        ground_truth_labels = load_yolo_labels(gt_path)
        if len(ground_truth_labels) == 0:
            dataset_stats.add_pic(_not_annotated_pic_stats(predicted_labels))
            continue

        if len(predicted_labels) == 0:
            dataset_stats.add_pic(_missed_prediction_pic_stats(ground_truth_labels))
            continue

        pic_stats, _ = evaluate_prediction(
            ground_truth_labels,
            predicted_labels,
            accepted_distance=accepted_distance,
            definitions=False,
            filename=filename,
            print_results=False,
            fast=False,
            beta=beta,
            image_shape=image_shape,
        )
        if pic_stats is not None:
            dataset_stats.add_pic(pic_stats)

    evaluation_time = format_duration(datetime.now() - start_time)
    if print_results:
        dataset_stats.print_values(definitions=False, beta=beta)

    return evaluation_time, _csv_metrics_from_stats(dataset_stats, beta=beta)

# Inputs: gt, pred, accepted_distance, image_shape.
# Purpose: Return the exact greedy assignment table used by evaluation.
# Printing: does not print.
# Output: returns a value.
def prediction_match_debug_table(gt, pred, accepted_distance=5, image_shape=None):
    """Return the exact greedy assignment table used by evaluation."""
    gt = normalize_yolo_label_array(gt)
    pred = normalize_yolo_label_array(pred)
    _check_distance_units(gt, pred, accepted_distance, image_shape=image_shape)

    if len(gt) == 0:
        return pd.DataFrame()

    gt_points = _yolo_center_points(gt, image_shape=image_shape)
    pred_points = _yolo_center_points(pred, image_shape=image_shape)
    distances = np.sqrt(np.sum((gt_points[:, None, :] - pred_points[None, :, :]) ** 2, axis=2)) if len(pred) else np.empty((len(gt), 0))
    candidates = np.argwhere(distances <= accepted_distance) if len(pred) else np.empty((0, 2), dtype=int)

    pred_assigned = np.zeros(len(pred), dtype=bool)
    manual_matched = np.zeros(len(gt), dtype=bool)
    rows = []

    if len(candidates):
        candidate_distances = distances[candidates[:, 0], candidates[:, 1]]
        for order_idx in np.argsort(candidate_distances):
            gt_idx, pred_idx = candidates[order_idx]
            if manual_matched[gt_idx] or pred_assigned[pred_idx]:
                continue
            manual_matched[gt_idx] = True
            pred_assigned[pred_idx] = True
            rows.append({
                "status": "TP_loc",
                "gt_idx": int(gt_idx),
                "pred_idx": int(pred_idx),
                "gt_class": int(gt[gt_idx, 0]),
                "pred_class": int(pred[pred_idx, 0]),
                "distance": float(distances[gt_idx, pred_idx]),
                "gt_x": float(gt_points[gt_idx, 0]),
                "gt_y": float(gt_points[gt_idx, 1]),
                "pred_x": float(pred_points[pred_idx, 0]),
                "pred_y": float(pred_points[pred_idx, 1]),
            })

    for gt_idx in np.where(~manual_matched)[0]:
        rows.append({
            "status": "FN",
            "gt_idx": int(gt_idx),
            "pred_idx": None,
            "gt_class": int(gt[gt_idx, 0]),
            "pred_class": None,
            "distance": None,
            "gt_x": float(gt_points[gt_idx, 0]),
            "gt_y": float(gt_points[gt_idx, 1]),
            "pred_x": None,
            "pred_y": None,
        })

    for pred_idx in np.where(~pred_assigned)[0]:
        if len(gt):
            nearest_gt_idx = int(np.argmin(distances[:, pred_idx]))
            nearest_distance = float(distances[nearest_gt_idx, pred_idx])
            status = "OD" if nearest_distance <= accepted_distance else "NH"
        else:
            nearest_gt_idx = None
            nearest_distance = None
            status = "NH"
        rows.append({
            "status": status,
            "gt_idx": nearest_gt_idx,
            "pred_idx": int(pred_idx),
            "gt_class": int(gt[nearest_gt_idx, 0]) if nearest_gt_idx is not None else None,
            "pred_class": int(pred[pred_idx, 0]),
            "distance": nearest_distance,
            "gt_x": float(gt_points[nearest_gt_idx, 0]) if nearest_gt_idx is not None else None,
            "gt_y": float(gt_points[nearest_gt_idx, 1]) if nearest_gt_idx is not None else None,
            "pred_x": float(pred_points[pred_idx, 0]),
            "pred_y": float(pred_points[pred_idx, 1]),
        })

    return pd.DataFrame(rows).sort_values(["status", "gt_idx", "pred_idx"], na_position="last").reset_index(drop=True)

# Inputs: filename, gt_dir, pred_dir, accepted_distance, image_dir, image_shape.
# Purpose: Build a debug table showing the greedy match decisions for a label file pair.
#          Useful when inspecting why a prediction was classified as TP, OD, NH, or a class error.
# Printing: does not print.
# Output: returns a pandas DataFrame describing each prediction/ground-truth match.
def prediction_match_debug_from_files(filename, gt_dir, pred_dir, accepted_distance=5, image_dir=None, image_shape=None):
    filename = filename.replace('.jpg', '').replace('.png', '').replace('.txt', '')
    gt = load_yolo_labels(os.path.join(gt_dir, filename + ".txt"))
    pred = load_yolo_labels(os.path.join(pred_dir, filename + ".txt"))
    if image_shape is None:
        image_shape = infer_image_shape_from_dirs(filename, gt_dir=gt_dir, pred_dir=pred_dir, image_dir=image_dir)
    return prediction_match_debug_table(gt, pred, accepted_distance=accepted_distance, image_shape=image_shape)

def infer_rotation_group(image_path):
    """
    Purpose:
      Extract the source-image identifier from an image filename.
      Images created by rotate_img_labels() use the suffixes _90, _180, _270;
      those suffixes are removed so the original and its rotations stay together.
    Standard procedure:
      - remove the file extension
      - strip a rotation suffix (_90, _180, _270) when present
      - use the remaining stem as the group key
    Changes:
      - centralizes rotation group extraction for consistent grouping logic
      - handles images without rotation prefixes gracefully
    Inputs:
      - image_path: full or relative path to an image file
    Prints:
      - none
    Outputs:
      - a string representing the rotation group identifier
    """
    stem = os.path.splitext(os.path.basename(image_path))[0]
    for rotation_suffix in ("_90", "_180", "_270"):
        if stem.endswith(rotation_suffix):
            return stem[: -len(rotation_suffix)]
    return stem


# Inputs: directory, train, val, test, seed.
# Purpose: Split images into train/valid/test sets while preserving rotation groups together.
#          Images made by rotate_img_labels() are grouped and split as units to prevent data leakage.
#          Supports flexible ratios; ratios set to 0 are skipped (no file written).
# Printing: prints summary statistics of the split.
# Output: returns a dictionary with counts for each split.
def write_split_dataset_on_rotations(directory="./data/custom_rot", train=0.7, val=0.15, test=0.15, seed=42):
    """
    Split images into train/valid/test sets while preserving rotation groups together.

    Images made by rotate_img_labels() are grouped and split as units to prevent data leakage.
    Supports flexible ratios; ratios set to 0 are skipped (no file written).

    Parameters
    ----------
    directory : str
        Base directory containing images/ subdirectory.
    train : float
        Fraction for training set (0 to 1, or 0 to skip).
    val : float
        Fraction for validation set (0 to 1, or 0 to skip).
    test : float
        Fraction for testing set (0 to 1, or 0 to skip).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary with keys 'total', 'train', 'val', 'test' containing image counts.
    """
    if train < 0 or val < 0 or test < 0:
        raise ValueError("train, val, and test must be non-negative.")

    # Normalize ratios
    total_ratio = train + val + test
    if total_ratio <= 0:
        raise ValueError("At least one of train, val, test must be > 0.")

    train_norm = train / total_ratio if train > 0 else 0
    val_norm = val / total_ratio if val > 0 else 0
    test_norm = test / total_ratio if test > 0 else 0

    images = glob.glob(os.path.join(directory, "images", "*.jpg"))
    if not images:
        raise FileNotFoundError(f"No images found in {directory}/images/")

    # Group images by rotation groups
    groups = {}
    for img_path in images:
        group_id = infer_rotation_group(img_path)
        groups.setdefault(group_id, []).append(img_path)

    # Shuffle groups by seed
    rng = np.random.default_rng(seed)
    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    # Compute split indices
    n_groups = len(group_ids)
    n_train_groups = int(n_groups * train_norm) if train > 0 else 0
    n_val_groups = int((n_groups - n_train_groups) * (val_norm / (val_norm + test_norm))) if (val + test) > 0 else 0

    train_group_ids = set(group_ids[:n_train_groups])
    val_group_ids = set(group_ids[n_train_groups : n_train_groups + n_val_groups])
    test_group_ids = set(group_ids[n_train_groups + n_val_groups :])

    # Prepare file handles only for non-zero splits
    files = {}
    if train > 0:
        files["train"] = open(os.path.join(directory, "train.txt"), "w")
    if val > 0:
        files["val"] = open(os.path.join(directory, "valid.txt"), "w")
    if test > 0:
        files["test"] = open(os.path.join(directory, "test.txt"), "w")

    # Write groups to their respective files
    counts = {"train": 0, "val": 0, "test": 0}
    try:
        for group_id, group_images in groups.items():
            if group_id in train_group_ids and "train" in files:
                for img_path in sorted(group_images):
                    files["train"].write(img_path + "\n")
                    counts["train"] += 1
            elif group_id in val_group_ids and "val" in files:
                for img_path in sorted(group_images):
                    files["val"].write(img_path + "\n")
                    counts["val"] += 1
            elif group_id in test_group_ids and "test" in files:
                for img_path in sorted(group_images):
                    files["test"].write(img_path + "\n")
                    counts["test"] += 1
    finally:
        for f in files.values():
            f.close()

    # Print summary
    total_images = len(images)
    print(f"Total images: {total_images}")
    if train > 0:
        print(f"  Training: {counts['train']} images")
    if val > 0:
        print(f"  Validation: {counts['val']} images")
    if test > 0:
        print(f"  Testing: {counts['test']} images")

    return {"total": total_images, **counts}

# Inputs: input_file, seed, output_file, split_name, verbose.
# Purpose: Sample one representative image per rotated group from a YOLO image list.
#          This reduces repeated evaluation of near-duplicate rotated images during optimisation.
# Printing: prints status/messages.
# Output: returns the sampled list of image paths written to output_file.
def sample_one_variant_per_image(input_file, seed=42, output_file=None, split_name=None, verbose=False):
    """Write a seeded one-representative-per-image file from a YOLO image-list file.

    Original and rotated versions of the same image are grouped together, e.g.
    R1_P30_4.jpg, R1_P30_4_90.jpg, R1_P30_4_180.jpg. From each group, exactly
    one path is selected with the given seed. This avoids evaluating several
    near-identical rotations during threshold optimisation.
    """
    rotation_suffixes = ("_90", "_180", "_270")
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    lines = [line.strip() for line in input_path.read_text().splitlines() if line.strip()]
    groups = {}
    group_order = []

    for path_str in lines:
        path_obj = Path(path_str)
        stem = path_obj.stem
        suffix = path_obj.suffix.lower()

        base_stem = stem
        for rotation_suffix in rotation_suffixes:
            if stem.endswith(rotation_suffix):
                base_stem = stem[: -len(rotation_suffix)]
                break

        group_key = (str(path_obj.parent), base_stem, suffix)
        if group_key not in groups:
            groups[group_key] = []
            group_order.append(group_key)
        groups[group_key].append(path_str)

    rng = np.random.default_rng(seed)
    sampled_lines = []
    for group_key in group_order:
        variants = sorted(groups[group_key])
        selected_idx = int(rng.integers(0, len(variants)))
        sampled_lines.append(variants[selected_idx])

    if output_file is None:
        output_file = str(input_path.with_name(f"{input_path.stem}_one_variant.txt"))

    Path(output_file).write_text("\n".join(sampled_lines) + ("\n" if sampled_lines else ""))
    global _sampling_section_printed
    if not _sampling_section_printed:
        log_section("sampling")
        _sampling_section_printed = True

    if split_name is None:
        name_candidates = [Path(output_file).stem, input_path.stem]
        split_name = next(
            (name for name in ("train", "valid", "val", "test") if any(name in candidate for candidate in name_candidates)),
            input_path.stem,
        )
        if split_name == "val":
            split_name = "valid"

    output_display = display_path(output_file, verbose=verbose)
    if verbose:
        log_info(
            f"  {split_name}: {len(sampled_lines)} variants from {len(lines)} lines "
            f"across {len(groups)} groups -> {output_display}"
        )
    else:
        log_info(f"  {split_name}: {len(sampled_lines)} variants from {len(groups)} groups -> {output_display}")
    return sampled_lines

# Inputs: ac_d, filename, image_path, label_path, pred_label_path, output_path.
# Purpose: Render an annotation consistency diagnostic image for the given accepted-distance threshold.
#          This helps visualise whether predicted points fall correctly within the tolerance window.
# Printing: does not print.
# Output: returns the visualization object from vis_picture.
def render_acd(ac_d: int, filename=None, image_path=None, label_path=None, pred_label_path=None, output_path=None):
    """<details>
    <summary>Render an accepted-distance diagnostic image.</summary>

    Inputs:
      - ac_d: accepted-distance threshold to visualize.
      - filename: image stem/name to render.
      - image_path: directory containing the image.
      - label_path: directory containing ground-truth labels.
      - pred_label_path: directory containing predicted labels.
      - output_path: optional destination for the rendered image.
    Purpose:
      Visualize whether predicted points fall inside the accepted-distance
      tolerance around manual labels.
    Method:
      Use explicit arguments when supplied; otherwise fall back to the original
      notebook globals filename, image_path, label_path, and pred_label_path,
      then delegate rendering to vis_picture().
    Printed output:
      - none.
    Return value:
      - the visualization object returned by vis_picture().
    Previous names:
      - yolov3_optimisation.ipynb render_acd cell helper.
    </details>"""
    filename = filename or globals().get("filename")
    image_path = image_path or globals().get("image_path")
    label_path = label_path or globals().get("label_path")
    pred_label_path = pred_label_path or globals().get("pred_label_path")

    missing = [
        name
        for name, value in {
            "filename": filename,
            "image_path": image_path,
            "label_path": label_path,
            "pred_label_path": pred_label_path,
        }.items()
        if value is None
    ]
    if missing:
        raise ValueError(f"render_acd missing required value(s): {', '.join(missing)}")

    if vis_picture is None:
        raise ImportError("render_acd requires tools.vis_picture, which is not included in the server bundle.")

    return vis_picture(
        filename=filename,
        image_path=image_path,
        label_path=label_path,
        pred_label_path=pred_label_path,
        output_path=output_path,
        show=False,
        bounding_box=False,
        ac_d=ac_d,
        enumerate_predictions=True,
        zoom=1.0,
    )

# Inputs: row, source_df.
# Purpose: Determine whether a row in the experiment table represents a one-class or two-class setup.
# Printing: does not print.
# Output: returns a readable string such as 'one class' or 'two class'.
def get_class_setup(row, source_df=None):
    """<details>
    <summary>Return a readable class setup label for one result row.</summary>

    Inputs:
      - row: pandas Series or dict-like experiment row.
      - source_df: optional DataFrame used to confirm whether class_count exists.
    Purpose:
      Normalize experiment rows into "one class", "two class", or "unknown" for
      plotting and grouping.
    Method:
      Prefer numeric class_count when available; otherwise infer from
      experiment_name text. If source_df is omitted, use the original notebook
      global raw_df when present.
    Printed output:
      - none.
    Return value:
      - string label: "one class", "two class", or "unknown".
    Previous names:
      - yolov3_optimisation.ipynb get_class_setup cell helper.
    </details>"""
    source_df = source_df if source_df is not None else globals().get("raw_df")
    if source_df is not None and "class_count" in source_df.columns and not pd.isna(row.get("class_count")):
        if int(row["class_count"]) == 1:
            return "one class"
        elif int(row["class_count"]) == 2:
            return "two class"

    name = str(row.get("experiment_name", "")).lower()
    if "one" in name:
        return "one class"
    elif "two" in name:
        return "two class"
    return "unknown"

# Inputs: path_str.
# Purpose: Helper used by this workflow.
# Printing: does not print.
# Output: returns a value.
def get_condition(path_str):
    p = str(path_str).lower()
    if "custom_rot_resized" in p:
        return "resized"
    elif "custom_rot" in p:
        return "rotation upsampled"
    elif "custom" in p:
        return "normal"
    return np.nan
