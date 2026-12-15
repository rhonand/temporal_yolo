# Temporal YOLO on MOT17

This project tests whether two historical frames help YOLO11n detect pedestrians in the current frame and forecast their positions about half a second ahead. The motion head predicts a center displacement for each detection and keeps its width and height fixed. Inference uses three images without annotated identities or future frames.

Read the [research plan](PLAN.md) for the dataset audit and acceptance criteria. The [experiment report](EXPERIMENTS.md) covers the single-frame baselines, temporal controls, motion forecasts, and inference measurements.

## Environment

Run all commands from the repository root in PowerShell. To use the existing Python 3.10 environment, run `.\scripts\activate_env.ps1`. To create an environment matching the CUDA 12.1 experiments, run the following commands.

```powershell
py -3.10 -m venv ouster-env
.\scripts\activate_env.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The experiments used an RTX 4080 SUPER. The baseline entry point verifies that Python imports the repository's `ultralytics/` source tree. Place the pretrained YOLO11n checkpoint at `yolo11n.pt` in the root. Git excludes datasets, virtual environments, model weights, and run outputs.

## Prepare MOT17

Place each FRCNN sequence under `datasets/MOT17/train/MOT17-XX-FRCNN/` with `img1/*.jpg`, `gt/gt.txt`, and `seqinfo.ini`. Skip conversion if a complete `datasets/MOT17_v2/` already exists.

```powershell
python transform_data.py
```

The converter requires a new output directory. To rebuild elsewhere, pass `--output datasets/MOT17_new` and update the baseline's `--data` YAML path or the temporal script's `--root` directory. Images are copied by default. On the same volume, use `--hardlink` to save space if you will keep source images unchanged.

**Use the rebuilt split for evaluation.** Every validation image in the old `datasets/MOT17_yolo/` split also appeared in training.

- Training uses sequences 02, 04, 05, 10, and 13. Validation uses 09 and 11. The converter checks every image with SHA-256 and stops on duplicates.
- Pedestrian annotations require `conf=1` and `class=1`. Zero visibility is allowed. The converter shifts one-based MOT coordinates to zero-based coordinates, clips boxes to the image, and discards empty intersections.
- Standard five-column YOLO labels and JSONL records use the same normalized center, width, and height. Each line in `train.jsonl` or `val.jsonl` records the sequence, frame number, frame rate, image path, dimensions, hash, and objects. A sequence ID and `track_id` together identify a pedestrian.

## Establish the single-frame baseline

Run one epoch first. The following commands also evaluate annotated trajectory references and run the tests. Local integration tests require the dataset and checkpoint in their default locations.

```powershell
python train_baseline.py --device 0 --epochs 1 --batch 16 --workers 2 --close-mosaic 0 --name mot17_v2_epoch1
python evaluate_motion.py
python -m unittest discover -s tests -v
```

Temporal experiments default to `runs/detect/mot17_v2_epoch1/weights/best.pt`. Pass `--weights` to select another single-class YOLO11 checkpoint. Ultralytics increments an existing baseline run name automatically. Temporal scripts require a fresh output directory.

The default `python train_baseline.py` and `.\scripts\run_train.ps1` commands allow up to 100 epochs. The longer baseline used the following settings.

```powershell
python train_baseline.py --device 0 --epochs 100 --workers 2 --batch 16 --name mot17_v2_baseline --max-minutes 110
.\scripts\training_status.ps1
```

The time limit stops updates at a batch boundary and allows validation and checkpoint saving to finish. The status script reads completed epochs from CSV and estimates time to the planned epoch count without accounting for early stopping. It also accepts `-Run` with a temporal run directory. To resume interrupted baseline training, supply both `--resume` and `--model path/to/weights/last.pt`.

## Build and compare three-frame inputs

`temporal_data.MOTClips` returns three RGB frames in chronological order with shared resizing and padding. The default interval is one frame. Use `--interval` to specify seconds between adjacent inputs. The loader rounds to the nearest frame with a minimum of one frame and skips windows with missing history. The field `history_dt` records the total history span.

The loader rounds the forecast horizon (`--horizon`, default 0.5 seconds) to the nearest frame, rounding ties up. The field `dt` records the actual offset. A missing future match sets `future_mask` to false while preserving the current detection target. The network never receives the future image.

At backbone levels P3, P4, and P5, the detector concatenates features across frames and adds a zero-initialized 1×1 convolutional projection to the current features. The following pilot uses 256 training and 256 validation windows per condition.

```powershell
foreach ($mode in "single","ordered","repeat","reverse") {
    python train_temporal.py --mode $mode --limit 256 --output "runs/temporal/pilot_$mode"
}
python train_temporal.py --evaluate runs/temporal/pilot_ordered/best.pth --limit 256 --output runs/temporal/pilot_eval
```

| Mode | Model input |
|---|---|
| `single` | Current frame only |
| `ordered` | Two historical frames followed by the current frame |
| `repeat` | Three copies of the current frame |
| `reverse` | Historical frames swapped, current frame last |

Use `--evaluate` to compare input orders with fixed weights. Remove `--limit` to use all eligible windows. Defaults are one epoch, batch size 4, a learning rate of 0.0001, and full precision. Each temporal `.pth` file is a PyTorch state dictionary for `TemporalYOLO`. Keep its `args.json` file and the corresponding YOLO11 architecture checkpoint available for loading.

## Train and evaluate the motion head

For the follow-up experiment that freezes the epoch 87 detector and its learned temporal fusion, see the [stage two runbook](STAGE2.md). The launcher defaults to a read-only model check. Training requires the explicit `-Train` switch.

The two runs below use the same current frames. Their three inputs span approximately 0.4 and 0.2 seconds respectively.

```powershell
python train_temporal.py --motion-only --interval 0.2 --lr 0.001 --workers 2 --output runs/temporal/motion_full1
python train_temporal.py --motion-only --interval 0.1 --match-interval 0.2 --lr 0.001 --workers 2 --output runs/temporal/motion_short1
python train_temporal.py --motion --evaluate runs/temporal/motion_full1/best_motion.pth --workers 2 --output runs/temporal/motion_order_test
python train_temporal.py --motion --evaluate runs/temporal/motion_short1/best_motion.pth --interval 0.1 --match-interval 0.2 --flow-reference --workers 2 --output runs/temporal/motion_short_eval
```

- `--motion-only` freezes the detector and fusion layers. `--motion` enables joint training. The joint loss adds the displacement loss multiplied by `--motion-weight` (default 1) to the detection loss. Only positive detector assignments with a valid future match receive motion supervision.
- `--match-interval` also requires the history for a second interval to exist. This holds the current frames fixed across comparisons. The network receives three frames at one interval. It does not take the interval or horizon as an explicit input. Retrain for a different forecast horizon.
- `best.pth` selects the highest detection mAP50–95. `best_motion.pth` selects the lowest mean future center error on matched validation targets. Check coverage alongside the error because the matched population can change during joint training.
- `--flow-reference` tracks nine points per detection backward from the current frame to the preceding input using Lucas–Kanade optical flow. It rejects points with round-trip errors above 1.5 input pixels and assumes zero displacement when fewer than three reliable points remain. This reference always uses the chronological inputs. The separate `evaluate_motion.py` reference uses annotated trajectories.

## Predict from three images

Supply three equally sized images in chronological order at the training interval. This example uses a 30 FPS video and 0.1-second spacing. The optional reference image is read only after predictions have been written to JSON.

```powershell
$prefix = "datasets/MOT17_v2/images/val/MOT17-09-FRCNN"
python predict_motion.py --checkpoint runs/temporal/motion_short1/best_motion.pth --frames "${prefix}_000294.jpg" "${prefix}_000297.jpg" "${prefix}_000300.jpg" --reference "${prefix}_000315.jpg" --output runs/temporal/short_preview_09
```

Open the output directory's `index.html` locally. Switch between the current frame and the later photograph to inspect the forecast. Teal boxes show current detections. Yellow boxes show predicted positions. In `predictions.json`, coordinates are original-image pixels in left, top, right, bottom order. Forecasts may extend beyond the image boundary.

## Compare joint and single-frame training

These commands run one epoch per condition. The motion head uses a separate learning rate in the joint run. The benchmark measures FP32 forward passes on one validation window at batch size 1, excluding decoding, host-to-device transfers, and non-maximum suppression. Use an idle GPU for repeatable timing.

```powershell
python train_temporal.py --motion --interval 0.1 --match-interval 0.2 --lr 0.0001 --motion-lr 0.001 --workers 2 --epochs 1 --flow-reference --output runs/temporal/motion_joint1
python train_temporal.py --mode single --interval 0.1 --match-interval 0.2 --lr 0.0001 --workers 2 --epochs 1 --output runs/temporal/single_matched1
python benchmark_temporal.py --checkpoint runs/temporal/motion_short1/best_motion.pth
```

Different detectors can match different pedestrians. Export per-target errors and compare only the intersection of sequence, frame, and track ID triples. Keep the split and forecast horizon identical and report each model's total match count alongside the paired results.

```powershell
foreach ($run in "motion_short1","motion_joint1") {
    python train_temporal.py --evaluate "runs/temporal/$run/best_motion.pth" --eval-modes ordered --workers 2 --output "runs/temporal/${run}_paired"
}
python compare_motion.py runs/temporal/motion_short1_paired/ordered_matches.csv runs/temporal/motion_joint1_paired/ordered_matches.csv --output runs/temporal/paired.csv
```
