# Filopodia detection in the lamina plexus of *Drosophila melanogaster* using the neural network architecture YOLOv3

In this GitHub repository, you will learn how to apply YOLOv3 to detect filopodia tips during nerve cell development in the lamina plexus of *Drosophila melanogaster* [[1]](#q1). I started with a small dataset of 354 images, acquired in vivo from living pupae, with incomplete annotations.

This project began with my bachelor's thesis of the same name. The initial deployment and grid-search fine-tuning are in [`yolov3.ipynb`](./yolov3.ipynb). As an independent contractor, I later extended the human-in-the-loop annotation pipeline, adapted the architecture, integrated both with an extended evaluation metric, and introduced Bayesian optimisation for evaluation hyperparameter tuning.

The thesis and analysed data are available upon request. To initialise YOLOv3, I used and embedded the implementation by Erik Linder-Norén [[2]](#q2).

<p align="center"><img src="https://github.com/Aschir/Filopodia-YOLOv3/blob/main/visualisation/R6_P35_5.jpg?raw=true" width="480" alt="Filopodia tip detection in a Drosophila neuron" /></p>

## Installation

To follow the source code, clone the repository:

```sh
git clone https://github.com/Aschir/Filopodia-YOLOv3.git
cd Filopodia-YOLOv3
```

Use Python 3.8–3.10 and create a virtual environment before installing the packages:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Jupyter is included. On Windows, activate with `.\.venv\Scripts\Activate.ps1`; older Bash cells need Linux/WSL. Type `deactivate` when you're done. See [requirements.txt](./requirements.txt) for GTX 1080 Ti / CUDA installation notes.

Keep datasets and checkpoints local, and adjust the notebook paths before running.

## **Filopodia detection in *Drosophila***

🪰 **[yolov3.ipynb](./yolov3.ipynb) — the original thesis workflow.** Here I format coordinates as YOLO labels, add rotations and explore similar generated images. I build helpers for moving files, resizing boxes and visualising predictions, then train the model and run the grid-search experiments. [graph.ipynb](./graph.ipynb) plots the CSV results.

✏️ **[data_anno_pipe.ipynb](./data_anno_pipe.ipynb) — completing the annotations with a human-in-the-loop pipeline.** Compare predictions with manual labels, remove redundant points, accept useful predictions and click in missing tips. An editing dashboard tracks progress. I then create one- and two-class labels, rotations, cropped images and a 50/50 cropped/uncropped mix.

🔎 **[yolov3_optimisation.ipynb](./yolov3_optimisation.ipynb) — prediction and evaluation.** First check whether a tip was found within the accepted pixel distance, then check its class. Rotations stay grouped in data splits. Interactive previews and Bayesian optimisation tune confidence and NMS thresholds against a chosen localisation/class score. I reuse cached predictions for tuning, then check the settings on held-out validation images.

⚙️ **[breakdown2_yolo.py](./breakdown2_yolo.py) — running the experiments.** My server script handles preprocessing, training, checkpoint resuming and CSV logging. The best evaluation settings depend on the checkpoint (training epoch). For each checkpoint, an inner Bayesian search tunes the confidence and NMS thresholds, using promising settings from the previous checkpoint as starting points. Later, an outer Bayesian optimisation loop could also choose architecture and training settings.

**Before running:** Set the dataset, classes, folds, seed and trial budget in [`breakdown2_yolo.py`](./breakdown2_yolo.py). The search ranges and objective are configured in [`bo_eval_f.py`](./modules/bo_eval_f.py).

### A small breakdown of this directory

| Where | What you'll find |
|---|---|
| `config/` | Model architectures and dataset configuration files. |
| `pytorchyolo/`, `modules/` | The YOLOv3 backend and my annotation, evaluation and optimisation helpers. |
| `data/` | Your local images, labels, `classes.names` and train/validation/test lists. |
| `checkpoints/`, `experiments/` | Local model checkpoints and outputs from individual runs. |
| `csv/`, `results/` | Training/evaluation tables and selected result snapshots. |
| `logs/`, `output/`, `optuna/` | TensorBoard logs, prediction images, BO studies and prediction caches. |
| `visualisation/` | Example images and plots used in the analysis. |
| `weights/`, `scripts/` | The weight-download helper and checkpoint utilities. |

### A small change to the architecture

The thesis uses [custom YOLOv3-tiny](./config/yolov3-tiny-custom.cfg) [[3]](#q3); the later comparison uses full YOLOv3. For [one class](./config/yolov3-custom-1cl.cfg) (all tips) or [two classes](./config/yolov3-custom-2cl.cfg) (grown/baby), I changed the convolution before each of its three detection heads from 255 outputs (80 classes) to 18 or 21. The backbone and layer layout stay the same. Original configurations: [YOLOv3](./config/yolov3.cfg), [YOLOv3-tiny](./config/yolov3-tiny.cfg).

For BO, I separated [raw inference from filtering and NMS](./pytorchyolo/detect.py). I cache predictions per checkpoint; trials repeat post-processing and scoring, keeping the model weights fixed.

### How I evaluate a prediction

I match tip centres one to one within a fixed pixel tolerance, independently of class. Unmatched annotated tips are misses; unmatched predictions are false positives. I report localisation precision, recall and F1 ([implementation](./modules/yolo_optimisation_f.py)).

BO currently maximises `0.5 × Fb_loc + 0.5 × macro_Fb` (β = 0.95), balancing localisation and class scores; macro averaging weights the classes equally. Thresholds are chosen on a training-derived tuning split and checked separately on validation images. I compare checkpoints by validation score. For final reporting, a fixed checkpoint and threshold pair should be evaluated on an untouched test set.

### Results

- The thesis reached sensitivity up to **0.9** at a 15-pixel matching distance ([results](./csv/ev_conf_thres_merged.csv)). I left synthetic data out of the final analysis because its performance was poor.
- I completed the one-class annotations and added tools for correcting and distinguishing grown and baby tips.
- In the later 30-epoch comparison (four runs per setting) at **5 pixels**, I compared mean localisation F1 between the [one-class](./csv/one_class_training_cv_summary.csv) and [two-class](./csv/two_class_training_cv_summary.csv) setups. These early results use different annotations and metrics from the thesis evaluation.
- The BO extension pairs checkpoints with tuned evaluation settings and logs validation performance ([trials](./csv/bo_progress_epoch.csv), [best settings](./csv/bo_progress_epoch_best.csv)).

## **General YOLOv3 instructions**

For general YOLOv3 instructions, refer to:

📜 **[general_instruction.md](./general_instruction.md)** from [[2]](#q2).

<p align="center"><img src="https://github.com/eriklindernoren/PyTorch-YOLOv3/raw/master/assets/messi.png" width="480" alt="YOLOv3 object detection example with Messi" /></p>
<p align="center"><img src="https://github.com/eriklindernoren/PyTorch-YOLOv3/raw/master/assets/giraffe.png" width="480" alt="YOLOv3 object detection example with a giraffe" /></p>

## Sources 🔗

<a id="q1"></a> **[1] 🔗 Original YOLOv3 algorithm:** [P. J. Reddie / Darknet](https://pjreddie.com/darknet/yolo/)

<a id="q2"></a> **[2] 🔗 YOLOv3 implementation used here:** [Erik Linder-Norén](https://github.com/eriklindernoren/PyTorch-YOLOv3)

<a id="q3"></a> **[3] 🔗 Custom YOLOv3-tiny architecture:** [Gunjan Chourasia](https://github.com/GunjanChourasia/pytorch-yolo-v3-custom)

<a id="q4"></a> **[4] 🖥️ Code and data from Eric Reifenstein.**

## Contact

📧 If you have any questions, [write me an email](mailto:vinzent.aschir@web.de) 😊
