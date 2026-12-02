# Applying `ultralytics_patch/`

The patch adds the three DCMI-YOLO modules to Ultralytics, registers them in `parse_model`, and adds DF-CIoU and
Repulsion Loss to the detection loss. It needs only the packages in `requirements.txt` (PyTorch and Ultralytics).

## Files

| File | Action | Contents |
|---|---|---|
| `ultralytics/nn/Addmodules/` | add (new package) | `SCIGamma` (Sec. III-A), `StarADown` (Sec. III-B), `SEAM` / `MultiSEAM` (Sec. III-C) |
| `ultralytics/nn/tasks.py` | replace | `parse_model` builds `StarADown` from YAML args `[c2]` (like `Conv`), and `SCIGamma` / `MultiSEAM` with output channels = input channels |
| `ultralytics/utils/loss.py` | replace | DF-CIoU (Eqs. 13–15) as the box loss; Repulsion Loss (Eqs. 9–12) for models that contain MultiSEAM |
| `test_patch.py` | run | checks the patch against `train.py` and every config in `models/` |

## Steps

1. Install the pinned versions: `pip install -r requirements.txt` (Ultralytics 8.2.0).
2. Locate the installed package:
   `python -c "import ultralytics, os; print(os.path.dirname(ultralytics.__file__))"`
3. Back up `nn/tasks.py` and `utils/loss.py` in that folder, then copy the contents of
   `ultralytics_patch/ultralytics/` over it (this adds `nn/Addmodules/` and replaces the two files).
4. From the repository root, run `python ultralytics_patch/test_patch.py`. It should end with
   `All functional checks passed.`

## How `train.py` drives the loss

- **DF-CIoU** is always the box-loss formula. `add_dfciou_callback` in `train.py` writes
  `bbox_loss.epoch, bbox_loss.epochs = trainer.epoch, epochs` at the start of every epoch, so the interval narrows
  from [0, 1] towards [d0, u0] = [0.2, 0.8] (Eq. 13). With `--no-dfciou` the callback is not registered, the epoch
  stays 0, the interval stays [0, 1], and the loss equals CIoU exactly (Table 3 rows 1–4, 6, 7).
- **Repulsion Loss** (λ_RepGT = λ_RepBox = σ = 0.5) is switched on automatically when the model contains MultiSEAM
  (Table 3 rows 4, 7, 8) and is off otherwise. There is no command-line switch.
- The weighted repulsion terms are added to the first loss item after the YOLOv8 gains (Eq. 12), so for MultiSEAM
  configurations the logged `box_loss` is `7.5·L_DF-CIoU + 0.5·L_RepGT + 0.5·L_RepBox`.
- Each time the criterion is built it logs one line starting with `DCMI loss:` that states whether Repulsion Loss
  is on, so every ablation run can be checked from its log.
- **COCO initialization**: `load_coco_pretrained` in `train.py` pairs the layers of YOLOv8n with those of the config
  after skipping SCI-Gamma and MultiSEAM, which YOLOv8n does not have. Ultralytics' `model.load()` matches by layer
  index and would transfer almost nothing once SCI-Gamma occupies layer 0 (17 of 656 items for
  `yolov8-DCMI.yaml`, 241 of 656 with the layer-aligned transfer). The log line `Transferred x/y items ...
  (layer-aligned, Section IV-A2)` reports the count for each run.

## Notes

- `nn/tasks.py` is the `tasks.py` of the training environment, reduced to Ultralytics' own modules plus the DCMI
  modules; module file and class names (`ultralytics.nn.Addmodules.star_adown.StarADown`,
  `ultralytics.nn.Addmodules.YOLOFace.MultiSEAM`) are unchanged so checkpoints pickled there can be loaded.
- `nn/Addmodules/SCIGamma.py` implements Sec. III-A. The settings the section does not fix follow the SCI reference
  implementation: illumination estimator with 3 channels and one residual block, self-calibration module with
  16 channels and three residual blocks, T = 3 training stages, one stage at inference, and `L` measured on the
  image entering the gamma correction (`lum_from="enhanced"`). The module has 5,877 parameters.
- `test_patch.py` compares every config with the `Expected model.info()` line in its YAML header and checks the
  COCO transfer counts of `train.py`.
