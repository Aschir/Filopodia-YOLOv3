import os
import tempfile
from datetime import datetime


def configure_runtime_cache_dirs():
    cache_dirs = {
        "MPLCONFIGDIR": "aschiv01_mpl_cache",
        "XDG_CACHE_HOME": "aschiv01_xdg_cache",
        "TORCH_HOME": "aschiv01_torch_cache",
        "PYTHONPYCACHEPREFIX": "aschiv01_pycache",
    }
    for env_name, directory_name in cache_dirs.items():
        os.environ.setdefault(env_name, os.path.join(tempfile.gettempdir(), directory_name))
        os.makedirs(os.environ[env_name], exist_ok=True)


configure_runtime_cache_dirs()

import modules.bo_eval_f as bo_eval_f
from modules.checkpoint_f import (
    archive_checkpoints,
    choose_resume_checkpoint,
    checkpoint_epoch,
    expected_checkpoint_epochs,
    list_checkpoint_files,
    reset_checkpoint_directory,
)
from modules.context_managing_f import temporary_argv, temporary_training_labels
from modules.csv_f import (
    CSV_HEADER,
    append_metrics_row,
    ensure_csv_header,
    format_duration,
    get_gpu_name,
    get_logged_checkpoint_epochs,
    write_cv_summary,
)
from modules.data_annotation_f import infer_class_parameters
from modules.run_state_f import is_fold_complete, is_fold_fully_logged
from pytorchyolo import models, train
from modules.yolo_optimisation_f import (
    evaluate_image_split,
    sample_one_variant_per_image,
    write_split_dataset_on_rotations,
)

# global variables that are adjustable and also loged.
# global setup
# ----------------------------

# default dataset for the server run
DATA_DIRECTORY = "./data/custom_rot_rz_mix"
DATA_NAME = "with_rotation_resized_mixed"

DATASET_CONDITIONS = [
    # ("./data/custom", "without_rotation"),
    # ("./data/custom_rot", "with_rotation"),
    # ("./data/custom_rot_resized", "with_rotation_resized"),
    ("./data/custom_rot_rz_mix", "with_rotation_resized_mixed")
]

SEED = 42
ROTATE = True
BOX_SIZE = 0.06
K_CROSS_VAL = [1] # [1, 2, 3, 4]
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

CHECKPOINT_DIRECTORY = "checkpoints"
DEFAULT_DATA_CONFIG = "config/custom_rot.data"

EPOCHS = 700
N_CPU = 3
CHECKPOINT_INTERVAL = 10
EVALUATION_INTERVAL = EPOCHS + 1
MULTI_SCALE = True
TRAIN_IOU_THRES = 0.15
TRAIN_CONF_THRES = 0.025
TRAIN_NMS_THRES = 0.45

EVAL_CONF_THRES = 0.075
EVAL_NMS_THRES = 0.75
ACCEPTED_DISTANCE = 10
F_BETA = 0.9

RUN_CHECKPOINT_BO = True
BO_EVERY_N_EPOCHS = 10
BO_N_TRIALS = 12
BO_WARMSTART_TOP_K = 3
BO_IMG_SIZE = 416
BO_RESUME = True
BO_VERBOSE = False
BO_OUTPUT_SUBDIR = "checkpoint_bo"
BO_CLEAR_RAW_PREDICTION_CACHE_AFTER_SUCCESS = True

TENSORBOARD_LOGGING = True
TENSORBOARD_LOG_DIR = os.path.join(tempfile.gettempdir(), "yolo_tensorboard_logs")
LOSS_LOG_FILENAME = "train_loss.csv"

RESUME_TRAINING = True
RESUME_CHECKPOINT_PATH = None


# ----------------------------
# globals changed in main()
# ----------------------------

EXPERIMENT_CONFIGS = [
    {
        "experiment_name": "two_class",
        "model_name": "YOLOv3 custom 2-class",
        "model_path": "config/yolov3-custom-2cl.cfg",
        "csv_path": "csv/two_class_training.csv",
        "label_dirname": "two_class_labels",
    },
    {
        "experiment_name": "one_class",
        "model_name": "YOLOv3 custom 1-class",
        "model_path": "config/yolov3-custom-1cl.cfg",
        "csv_path": "csv/one_class_training.csv",
        "label_dirname": "one_class_labels",
    },
]
EXPERIMENT_ORDER = ["two_class"]

EXPERIMENT_NAME = "two_class"
MODEL_NAME = "YOLOv3 custom 2-class"
MODEL_PATH = "config/yolov3-custom-2cl.cfg"
CSV_PATH = "csv/two_class_training.csv"
CLASS_COUNT = None
CLASSES_APPEARING = None

TRAIN_LABEL_DIR = os.path.join(DATA_DIRECTORY, "two_class_labels")
EVAL_LABEL_DIR = os.path.join(DATA_DIRECTORY, "two_class_labels")
NAMES_PATH = os.path.join(DATA_DIRECTORY, "classes.names")
DEFAULT_LABEL_DIR = os.path.join(DATA_DIRECTORY, "labels")


# Inputs: none; uses the current global experiment paths.
# Purpose: Fail early if required dataset, label, config, and model paths are missing.
# Printing: does not print.
# Output: returns None, or raises FileNotFoundError.
def check_required_paths():
    required_paths = [
        DATA_DIRECTORY,
        os.path.join(DATA_DIRECTORY, "images"),
        TRAIN_LABEL_DIR,
        EVAL_LABEL_DIR,
        NAMES_PATH,
        MODEL_PATH,
        DEFAULT_DATA_CONFIG,
    ]

    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"required path not found: {path}")


def configure_experiment(experiment_name):
    global EXPERIMENT_NAME, MODEL_NAME, MODEL_PATH, CSV_PATH
    global CLASS_COUNT, CLASSES_APPEARING
    global TRAIN_LABEL_DIR, EVAL_LABEL_DIR, NAMES_PATH, DEFAULT_LABEL_DIR

    matching_configs = [
        config for config in EXPERIMENT_CONFIGS
        if config["experiment_name"] == experiment_name
    ]
    if not matching_configs:
        raise ValueError(f"unknown experiment: {experiment_name}")

    config = matching_configs[0]
    EXPERIMENT_NAME = config["experiment_name"]
    MODEL_NAME = config["model_name"]
    MODEL_PATH = config["model_path"]
    CSV_PATH = config["csv_path"]
    TRAIN_LABEL_DIR = os.path.join(DATA_DIRECTORY, config["label_dirname"])
    EVAL_LABEL_DIR = TRAIN_LABEL_DIR
    DEFAULT_LABEL_DIR = os.path.join(DATA_DIRECTORY, "labels")
    NAMES_PATH = os.path.join(DATA_DIRECTORY, "classes.names")

    CLASS_COUNT, CLASSES_APPEARING, class_counts = infer_class_parameters(TRAIN_LABEL_DIR)
    print(
        f"class parameters inferred from {TRAIN_LABEL_DIR}: "
        f"class_count={CLASS_COUNT}, classes_appearing={CLASSES_APPEARING}, "
        f"class_counts={dict(class_counts)}"
    )


# ----------------------------
# training
# ----------------------------

# Inputs: output_path, train_file_path, val_file_path.
# Purpose: Create a runtime .data config with the current split, class count, and names path.
# Printing: does not print.
# Output: writes output_path and returns None.
def write_runtime_data_config(output_path, train_file_path, val_file_path):
    if CLASS_COUNT is None:
        raise ValueError("CLASS_COUNT is not configured. Call configure_experiment() first.")

    with open(DEFAULT_DATA_CONFIG, "r") as file:
        lines = file.readlines()

    updated_lines = []

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("train="):
            updated_lines.append(f"train={train_file_path}\n")
        elif line.startswith("valid="):
            updated_lines.append(f"valid={val_file_path}\n")
        elif line.startswith("names="):
            updated_lines.append(f"names={NAMES_PATH}\n")
        elif line.startswith("classes="):
            updated_lines.append(f"classes={CLASS_COUNT}\n")
        else:
            updated_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    with open(output_path, "w") as file:
        file.writelines(updated_lines)


# Inputs: seed, runtime_data_config_path.
# Purpose: Run one YOLO training job with the current global training settings.
# Printing: pytorchyolo training prints progress.
# Output: returns the formatted training duration.
def run_training_in_process(seed, runtime_data_config_path, resume_checkpoint_path=None, start_epoch=0, loss_log_path=None):
    argv = [
        "train.py",
        "--model", MODEL_PATH,
        "--data", runtime_data_config_path,
        "--epochs", str(EPOCHS),
        "--n_cpu", str(N_CPU),
        "--checkpoint_interval", str(CHECKPOINT_INTERVAL),
        "--evaluation_interval", str(EVALUATION_INTERVAL),
        "--iou_thres", str(TRAIN_IOU_THRES),
        "--conf_thres", str(TRAIN_CONF_THRES),
        "--nms_thres", str(TRAIN_NMS_THRES),
        "--seed", str(seed),
    ]

    if MULTI_SCALE:
        argv.append("--multiscale_training")

    if resume_checkpoint_path is not None:
        argv.extend([
            "--pretrained_weights", resume_checkpoint_path,
            "--start_epoch", str(start_epoch),
        ])

    if TENSORBOARD_LOGGING:
        argv.extend(["--logdir", TENSORBOARD_LOG_DIR])
    if loss_log_path is not None:
        argv.extend(["--loss_log_path", loss_log_path])

    start_time = datetime.now()
    previous_disable_tensorboard = os.environ.get("PYTORCHYOLO_DISABLE_TENSORBOARD")
    if not TENSORBOARD_LOGGING:
        os.environ["PYTORCHYOLO_DISABLE_TENSORBOARD"] = "1"
    try:
        with temporary_argv(argv):
            train.run()
    finally:
        if previous_disable_tensorboard is None:
            os.environ.pop("PYTORCHYOLO_DISABLE_TENSORBOARD", None)
        else:
            os.environ["PYTORCHYOLO_DISABLE_TENSORBOARD"] = previous_disable_tensorboard
    return format_duration(datetime.now() - start_time)


# Inputs: cv_i, seed.
# Purpose: Build the experiment/fold output directory path.
# Printing: does not print.
# Output: returns the output directory path.
def get_run_output_dir(cv_i, seed):
    return os.path.join(
        "experiments",
        EXPERIMENT_NAME,
        DATA_NAME,
        f"seed_{seed}",
    )


def get_runtime_data_config_path(seed, cv_i):
    runtime_config_dir = os.path.join(tempfile.gettempdir(), "yolo_runtime_data_configs")
    os.makedirs(runtime_config_dir, exist_ok=True)
    return os.path.join(
        runtime_config_dir,
        f"runtime_{EXPERIMENT_NAME}_{DATA_NAME}_seed_{seed}_cv_{cv_i}.data",
    )


def get_bo_output_dir(cv_i, seed):
    return bo_eval_f.checkpoint_bo_output_dir(get_run_output_dir(cv_i, seed), BO_OUTPUT_SUBDIR)


def run_checkpoint_bo_for_fold(run_output_dir, seed, cv_i):
    if not RUN_CHECKPOINT_BO:
        return

    checkpoint_files = list_checkpoint_files(run_output_dir)
    if not checkpoint_files:
        print(f"cv {cv_i}: no archived checkpoints available for checkpoint BO.")
        return

    train_file = os.path.join(DATA_DIRECTORY, "train.txt")
    valid_file = os.path.join(DATA_DIRECTORY, "valid.txt")
    train_one_variant_file = os.path.join(DATA_DIRECTORY, "train_one_variant.txt")

    sample_one_variant_per_image(
        train_file,
        seed=seed,
        output_file=train_one_variant_file,
        split_name="train",
        verbose=BO_VERBOSE,
    )

    bo_output_dir = get_bo_output_dir(cv_i, seed)
    os.makedirs(bo_output_dir, exist_ok=True)

    print(
        f"checkpoint BO: experiment={EXPERIMENT_NAME} | cv={cv_i} | seed={seed} | "
        f"every {BO_EVERY_N_EPOCHS} epochs | trials={BO_N_TRIALS}"
    )

    config = bo_eval_f.CheckpointBOConfig(
        checkpoint_dir=run_output_dir,
        train_file=train_one_variant_file,
        val_file=valid_file,
        image_dir=os.path.join(DATA_DIRECTORY, "images"),
        label_dir=EVAL_LABEL_DIR,
        model_config=MODEL_PATH,
        output_dir=bo_output_dir,
        training_csv_path=CSV_PATH,
        checkpoint_epochs=None,
        every_n_epochs=BO_EVERY_N_EPOCHS,
        min_epoch=BO_EVERY_N_EPOCHS,
        max_epoch=EPOCHS,
        n_trials=BO_N_TRIALS,
        seed=seed,
        accepted_distance=ACCEPTED_DISTANCE,
        img_size=BO_IMG_SIZE,
        resume=BO_RESUME,
        skip_unreadable_checkpoints=True,
        study_prefix=f"{EXPERIMENT_NAME}_{DATA_NAME}_seed_{seed}",
        warmstart_top_k=BO_WARMSTART_TOP_K,
        verbose=BO_VERBOSE,
    )
    bo_eval_f.run_checkpoint_bo_progress(config)
    bo_eval_f.clear_raw_prediction_cache_after_success(
        clear_cache=BO_CLEAR_RAW_PREDICTION_CACHE_AFTER_SUCCESS,
    )


# ----------------------------
# one run
# ----------------------------

# Inputs: n_data, seed, cv_i.
# Purpose: Train or resume one fold, evaluate pending checkpoints, then run checkpoint BO.
# Printing: prints run progress and checkpoint BO messages.
# Output: writes checkpoints/CSV rows and returns None.
def run_experiment(n_data, seed, cv_i):
    print(
        f"experiment: {EXPERIMENT_NAME} | model: {MODEL_NAME} | "
        f"dataset: {DATA_DIRECTORY} | cv: {cv_i} | seed: {seed}"
    )

    run_output_dir = get_run_output_dir(cv_i, seed)
    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(CHECKPOINT_DIRECTORY, exist_ok=True)

    logged_epochs = get_logged_checkpoint_epochs(CSV_PATH, cv_i, DATA_DIRECTORY)

    resume_checkpoint_path, resume_epoch, resume_source = choose_resume_checkpoint(
        run_output_dir=run_output_dir,
        checkpoint_directory=CHECKPOINT_DIRECTORY,
        epochs=EPOCHS,
        resume_training=RESUME_TRAINING,
        resume_checkpoint_path=RESUME_CHECKPOINT_PATH,
    )
    training_time = "not run"

    if resume_epoch < EPOCHS:
        if resume_checkpoint_path is None:
            print(f"fresh training: epochs 1 -> {EPOCHS}")
            reset_checkpoint_directory(CHECKPOINT_DIRECTORY)
        else:
            print(
                f"resume training: epoch {resume_epoch} -> {EPOCHS} | "
                f"checkpoint: {resume_checkpoint_path} | source: {resume_source}"
            )
            if resume_source != "active checkpoints":
                reset_checkpoint_directory(CHECKPOINT_DIRECTORY)

        runtime_data_config_path = get_runtime_data_config_path(seed, cv_i)
        write_runtime_data_config(
            output_path=runtime_data_config_path,
            train_file_path=os.path.join(DATA_DIRECTORY, "train.txt"),
            val_file_path=os.path.join(DATA_DIRECTORY, "valid.txt"),
        )
        try:
            training_time = run_training_in_process(
                seed,
                runtime_data_config_path,
                resume_checkpoint_path=resume_checkpoint_path,
                start_epoch=resume_epoch,
                loss_log_path=os.path.join(run_output_dir, LOSS_LOG_FILENAME),
            )
        finally:
            if os.path.exists(runtime_data_config_path):
                os.remove(runtime_data_config_path)
        run_output_dir = archive_checkpoints(CHECKPOINT_DIRECTORY, run_output_dir)
    else:
        training_time = "resumed"
        active_checkpoint_files = list_checkpoint_files(CHECKPOINT_DIRECTORY)
        if active_checkpoint_files:
            print(f"archiving {len(active_checkpoint_files)} active checkpoint(s) before evaluation.")
            run_output_dir = archive_checkpoints(CHECKPOINT_DIRECTORY, run_output_dir)
        print(f"training already reached epoch {resume_epoch}; evaluating pending checkpoints.")

    checkpoint_files = list_checkpoint_files(run_output_dir)
    checkpoint_files = [
        checkpoint_file
        for checkpoint_file in checkpoint_files
        if checkpoint_epoch(checkpoint_file) not in logged_epochs
    ]
    if checkpoint_files:
        print(f"resume mode: evaluating {len(checkpoint_files)} remaining checkpoints for cv {cv_i}")
    else:
        print(f"cv {cv_i}: no pending checkpoints to evaluate.")

    for checkpoint_file in checkpoint_files:
        checkpoint_epoch_number = checkpoint_epoch(checkpoint_file)
        print(f"evaluate checkpoint epoch: {checkpoint_epoch_number} | model: {MODEL_NAME}")

        model = models.load_model(MODEL_PATH, checkpoint_file)

        evaluation_time, metrics = evaluate_image_split(
            model=model,
            split_file=os.path.join(DATA_DIRECTORY, "test.txt"),
            gt_dir=EVAL_LABEL_DIR,
            accepted_distance=ACCEPTED_DISTANCE,
            ev_conf_thres=EVAL_CONF_THRES,
            ev_nms_thres=EVAL_NMS_THRES,
            beta=F_BETA,
            print_results=True,
        )

        row_values = [
            EXPERIMENT_NAME,
            MODEL_NAME,
            DATA_DIRECTORY,
            ROTATE,
            BOX_SIZE,
            n_data,
            TEST_SPLIT,
            TRAIN_LABEL_DIR,
            EVAL_LABEL_DIR,
            MODEL_PATH,
            EPOCHS,
            MULTI_SCALE,
            TRAIN_IOU_THRES,
            TRAIN_CONF_THRES,
            TRAIN_NMS_THRES,
            checkpoint_epoch_number,
            checkpoint_file,
            seed,
            get_gpu_name(),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            training_time,
            evaluation_time,
            cv_i,
            metrics["not_annotated_pics"],
            metrics["Recall_loc"],
            metrics["Over_detection_rate"],
            metrics["No_hit_point_rate"],
            EVAL_CONF_THRES,
            EVAL_NMS_THRES,
            ACCEPTED_DISTANCE,
            metrics["New_Class"],
            metrics["New_Class_Rate"],
            metrics["Precision_loc"],
            metrics["Recall_loc"],
            metrics["F1_loc"],
            metrics["Sensitivity_loc"],
            metrics["Specificity_loc"],
            metrics["TP_loc_Count"],
            metrics["TP_Count"],
            metrics["FP_Count"],
            metrics["FN_Count"],
            metrics["OD_Count"],
            metrics["NH_Count"],
            metrics["Manual_Points"],
            metrics["Predicted_Points"],
            metrics["Teen_ratio"],
            metrics["Childish_ratio"],
        ]
        append_metrics_row(CSV_PATH, row_values)
        logged_epochs.add(checkpoint_epoch_number)

    run_checkpoint_bo_for_fold(
        run_output_dir=run_output_dir,
        seed=seed,
        cv_i=cv_i,
    )

    if set(expected_checkpoint_epochs(CHECKPOINT_INTERVAL, EPOCHS)).issubset(logged_epochs):
        print(f"cv {cv_i}: all expected checkpoint evaluations logged; archived checkpoints kept.")


# ----------------------------
# main
# ----------------------------

# Inputs: none; uses the global experiment grid.
# Purpose: Run all dataset conditions, experiment types, and cross-validation folds.
# Printing: prints condition/fold progress.
# Output: writes split files, checkpoints, CSV rows, and summaries.
def main():
    global DATA_DIRECTORY, DATA_NAME

    for dataset_directory, dataset_name in DATASET_CONDITIONS:
        DATA_DIRECTORY = dataset_directory
        DATA_NAME = dataset_name

        for experiment_name in EXPERIMENT_ORDER:
            configure_experiment(experiment_name)

            print(
                f"\n========== START CONDITION: {DATA_NAME} ({DATA_DIRECTORY}) =========="
            )
            print(
                f"========== START EXPERIMENT: {EXPERIMENT_NAME} "
                f"({MODEL_NAME}, {CLASS_COUNT} classes) =========="
            )

            check_required_paths()
            ensure_csv_header(CSV_PATH, CSV_HEADER)

            experiment_completed = False
            try:
                with temporary_training_labels(TRAIN_LABEL_DIR, DEFAULT_LABEL_DIR):
                    for cv_i in K_CROSS_VAL:
                        print(f"\n========== CROSS-VALIDATION FOLD {cv_i} ==========")
                        seed_cv = SEED + cv_i
                        checkpoint_logged = is_fold_fully_logged(
                            CSV_PATH,
                            cv_i,
                            DATA_DIRECTORY,
                            CHECKPOINT_INTERVAL,
                            EPOCHS,
                        )
                        checkpoint_bo_logged = bo_eval_f.is_checkpoint_bo_fully_logged(
                            run_output_dir=get_run_output_dir(cv_i, seed_cv),
                            output_subdir=BO_OUTPUT_SUBDIR,
                            every_n_epochs=BO_EVERY_N_EPOCHS,
                            epochs=EPOCHS,
                            run_checkpoint_bo=RUN_CHECKPOINT_BO,
                        )
                        if is_fold_complete(checkpoint_logged, checkpoint_bo_logged):
                            print(f"cv {cv_i} already fully logged including checkpoint BO. skipping.")
                            continue

                        train_split = 1.0 - VAL_SPLIT - TEST_SPLIT
                        if train_split <= 0:
                            raise ValueError("VAL_SPLIT + TEST_SPLIT must be smaller than 1.0")

                        split_result = write_split_dataset_on_rotations(
                            directory=DATA_DIRECTORY,
                            train=train_split,
                            val=VAL_SPLIT,
                            test=TEST_SPLIT,
                            seed=seed_cv,
                        )
                        n_data = split_result["total"]

                        run_experiment(
                            n_data=n_data,
                            seed=seed_cv,
                            cv_i=cv_i,
                        )

                    write_cv_summary(CSV_PATH)
                    experiment_completed = True

            finally:
                if experiment_completed:
                    reset_checkpoint_directory(CHECKPOINT_DIRECTORY)
                else:
                    print(
                        f"run interrupted before completion; keeping '{CHECKPOINT_DIRECTORY}' "
                        "so the next run can resume."
                    )


if __name__ == "__main__":
    main()
