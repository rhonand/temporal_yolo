# MOT17 experiment report

**Temporal information helped forecast pedestrian positions.** With a frozen detector and 0.1 seconds between input frames, mean center error was 65.29 pixels in chronological order, 72.84 pixels after swapping the two historical frames, and 79.33 pixels when repeating the current frame. Optical flow produced the lowest error at 61.83 pixels on the same matched targets.

**Current-frame detection showed no gain in the matched one-epoch comparison.** The single-frame model achieved 0.48766 mAP50–95 and the joint model achieved 0.47413. These experiments used one random seed and two validation scenes. The results are preliminary.

See the [research plan](PLAN.md) for the hypotheses and the [README](README.md) for reproduction commands. All measurements come from local runs. Git excludes the full logs and checkpoints under `runs/`.

## 1. Dataset verification

The rebuilt dataset in `datasets/MOT17_v2` contains 5,316 distinct images. We recomputed every image hash and compared each label against the frame index. No image appeared in both splits. Clipping boxes to image boundaries retained 112,294 of 112,297 pedestrian annotations with valid class and confidence flags. The previous conversion discarded boxes based in part on whether their centers lay outside the frame.

| Split | Frames | Pedestrian boxes | Consecutive three-frame windows | Current boxes in windows | Boxes with future matches |
|---|---:|---:|---:|---:|---:|
| Train | 3,891 | 97,533 | 3,881 | 97,311 | 92,073 |
| Validation | 1,425 | 14,761 | 1,421 | 14,715 | 13,272 |

The first two frames of each sequence lack enough history to serve as the current frame. For consecutive inputs, the total history spans 0.067 to 0.143 seconds. Future targets use the same sequence and track ID, with offsets of 7, 13, and 15 frames at 14, 25, and 30 FPS respectively. The 25 FPS offset gives a 0.52-second horizon.

## 2. Single-frame baselines

Both YOLO11n runs used 640-pixel inputs, batch size 16, seed 0, GPU 0, two workers, and automatic optimizer selection. The following values come from the epoch rows in each run's `results.csv`.

| Run | Epoch | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| One-epoch pipeline check | 1 | 0.81569 | 0.63591 | 0.72238 | 0.44485 |
| Longer baseline, best checkpoint | 58 | 0.85221 | 0.59889 | 0.70827 | 0.47921 |
| Longer baseline, last checkpoint | 88 | 0.87346 | 0.57435 | 0.68878 | 0.45397 |

The longer baseline completed 88 of 100 planned epochs in 0.844 hours (50.6 minutes). Early stopping triggered after 30 epochs without improvement. The best model is `runs/detect/mot17_v2_baseline/weights/best.pt`. The final validation of that checkpoint covered 1,425 images and 14,761 pedestrian instances.

**All temporal comparisons below started from the one-epoch checkpoint** in `runs/detect/mot17_v2_epoch1/weights/best.pt`. Both `best.pt` and `last.pt` from that run reloaded with the class name `pedestrian`. An earlier diagnostic run, `mot17_v2_smoke`, forced class merging and renamed the class to `item`. We excluded it from the comparisons.

## 3. Detection pilot with equal update counts

Each run sampled the same 256 training and 256 validation windows at even intervals from the ordered lists. Each used one epoch, 64 updates, batch size 4, seed 0, 640-pixel inputs, and AdamW with a learning rate of 0.0001. All frames received identical resizing and padding without random augmentation. The single-frame control used the last image of each window.

| Training and evaluation input | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Current frame only | 0.82789 | 0.64826 | 0.73075 | 0.48644 |
| Current frame repeated three times | 0.84856 | 0.63043 | 0.73029 | 0.48384 |
| Three frames in chronological order | 0.85497 | 0.62312 | 0.72290 | 0.47735 |
| Two historical frames swapped | 0.85571 | 0.62929 | 0.72401 | 0.47464 |

Each row represents a separately trained model. The full baselines in Section 2 used different validation samples and image transforms, so their scores cannot establish the effect of temporal fusion here. Run records are in `runs/temporal/pilot_*/results.csv`.

## 4. Detection sensitivity to frame order

We reloaded `runs/temporal/pilot_ordered/best.pth`, kept the weights fixed, and changed only the inputs for the same 256 validation windows.

| Inference input | mAP50 | mAP50–95 |
|---|---:|---:|
| Chronological order | 0.72290 | 0.47735 |
| Historical frames swapped | 0.72266 | 0.47709 |
| Current frame repeated | 0.72200 | 0.47654 |

Swapping the historical frames reduced mAP50–95 by about 0.026 percentage points. This small change with one seed provides little evidence of a detection benefit from motion modeling. See `runs/temporal/pilot_eval/comparison.csv`.

## 5. Forecast references using annotated trajectories

`evaluate_motion.py` uses ground-truth identities and boxes. It requires an annotation for the same pedestrian at frame t−2, frame t, and the future frame. This additional history requirement explains the smaller sample than in Section 1. The constant-velocity reference estimates center velocity from t−2 to t and holds box dimensions fixed.

Center error is the mean Euclidean distance in original image pixels. Future IoU is the mean intersection over union with the annotated future box. Each valid pair contributes equally to the overall mean.

| Sequence | Pairs | Stationary error (px) | Constant-velocity error (px) | Stationary IoU | Constant-velocity IoU |
|---|---:|---:|---:|---:|---:|
| 09 | 4,886 | 80.10 | 28.23 | 0.3474 | 0.6808 |
| 11 | 8,248 | 65.66 | 60.32 | 0.4137 | 0.3959 |
| Overall | 13,134 | 71.03 | 48.38 | 0.3890 | 0.5019 |

On sequence 11, constant velocity reduced center error while lowering IoU. The two metrics capture different aspects of localization. These trajectory references have access to identities and boxes unavailable to the deployed detector.

## 6. Forecasting with a frozen detector

We froze the detector and its zero-initialized fusion projections, then trained a motion head at three scales. At each scale the head receives the current features and the differences between each historical feature map and the current map. It predicts normalized center displacement at YOLO's positive anchor locations. We scaled predicted and target displacements by 20 and applied Smooth L1 loss with β = 0.2. Only positive anchors with a valid future annotation contributed to this loss.

Both runs used one epoch, 640-pixel inputs, batch size 4, AdamW, a learning rate of 0.001, and seed 0. The 0.2-second and 0.1-second runs took 88.03 and 86.12 seconds respectively, including validation and excluding startup. The shorter interval required the longer interval's history to be available as well. This gave both models the same 3,839 training windows, 960 updates, and 1,401 validation windows. Both validation videos run at 30 FPS, so the forecast target was 15 frames ahead.

### Matching and coverage

We matched current detections to current annotations one-to-one in descending confidence order, with minimum confidence 0.25 and minimum IoU 0.5. Only after matching did we check for a future annotation. The frozen detector matched 9,559 of 13,064 eligible targets (73.2%). The table compares forecasts on these same targets. Misses and false positives do not directly enter the forecast scores. Detection mAP50 was 0.72486 and mAP50–95 was 0.44898.

| Forecast method | Overall error (px) | 09 error (px) | 11 error (px) | Overall future IoU |
|---|---:|---:|---:|---:|
| Keep the current detection fixed | 79.00 | 86.42 | 74.06 | 0.3846 |
| Motion head, 0.2 s between frames | 70.25 | 61.71 | 75.94 | 0.4215 |
| Motion head, 0.1 s between frames | 65.29 | 54.63 | 72.40 | 0.4418 |
| Optical flow, 0.1 s between frames | 61.83 | 44.73 | 73.23 | 0.4587 |

Optical flow estimates displacement inside each detection without using annotated identities. Section 5 uses different starting information and a different target population. On sequence 11 the shorter interval reduced center error relative to a stationary detection, but IoU fell from 0.4375 to 0.4136. Validation results informed the choice of interval, so performance on unseen scenes remains uncertain.

### Forecast sensitivity to frame order

| Input spacing | Chronological error (px) | Historical frames swapped (px) | Current frame repeated (px) |
|---|---:|---:|---:|
| 0.2 s | 70.25 | 79.42 | 80.01 |
| 0.1 s | 65.29 | 72.84 | 79.33 |

Weights stayed fixed within each row. The current detections were identical in all conditions. At 0.1-second spacing, chronological inputs reduced error by 14.04 pixels relative to repeating the current frame. The motion head used temporal information. The frozen detector design leaves the question of detection gains to the joint experiment.

See `runs/temporal/motion_order_test/comparison.csv` and `runs/temporal/motion_short_eval/comparison.csv`. The optical-flow reference always used chronological frames. Both short-interval previews use frames 294, 297, and 300 as inputs. Frame 315 appears only as a visual reference after inference.

## 7. Joint training and the matched single-frame control

Both models started from the same one-epoch checkpoint. They used the same 3,839 training windows, 1,401 validation windows, shuffle seed, and 960 updates over one epoch. Both used batch size 4, 640-pixel inputs, and a detector learning rate of 0.0001. The joint model used 0.1-second input spacing, a motion-head learning rate of 0.001, and a motion-loss weight of 1. The single-frame model received only each window's last image.

| Fine-tuning run | Precision | Recall | mAP50 | mAP50–95 | Time including validation |
|---|---:|---:|---:|---:|---:|
| Single frame | 0.86101 | 0.63725 | 0.73727 | 0.48766 | 126.29 s |
| Three-frame detection and motion | 0.84819 | 0.63380 | 0.73459 | 0.47413 | 183.74 s |

Joint training scored 1.35 percentage points lower on detection mAP50–95. Inputs, architecture, and loss all changed, so this experiment cannot isolate the cause. Both runs shared the GPU with baseline training. Joint validation also computed an optical-flow reference. Equal update counts therefore entailed different computational costs. See `runs/temporal/single_matched1/results.csv` and `runs/temporal/motion_joint1/results.csv`.

The joint model matched 9,073 eligible targets (69.5%). On those targets, stationary detections yielded 79.96 pixels of error, the learned forecast 66.98 pixels, and optical flow 59.92 pixels. The frozen model matched 9,559 targets. To compare the models directly, we restricted both to the same sequence, frame, and track ID triples in `runs/temporal/paired.csv`.

| Sequence | Shared targets | Frozen error (px) | Joint error (px) | Frozen IoU | Joint IoU |
|---|---:|---:|---:|---:|---:|
| 09 | 3,408 | 54.37 | 61.07 | 0.4919 | 0.4704 |
| 11 | 5,388 | 72.87 | 70.88 | 0.4215 | 0.4462 |
| Overall | 8,796 | 65.71 | 67.08 | 0.4488 | 0.4555 |

Joint training improved both metrics on sequence 11 and worsened both on 09. For the next center-error comparison, retain the frozen detector with 0.1-second spacing as the learned reference. Test a lower motion-loss weight on the same target frames across several seeds before drawing conclusions about longer training.

## 8. Forward-pass performance

We measured FP32 inference on an RTX 4080 SUPER at batch size 1. Each mode used 10 warm-up passes and 50 timed passes. Peak memory covers PyTorch allocations in the benchmark process. Timings exclude image loading, host-to-device transfers, non-maximum suppression, and display. Baseline training was active on the same GPU, so small latency differences require a repeat on an idle device. See `runs/temporal/motion_short1/benchmark.json`.

| Mode | Median (ms) | P95 (ms) | Peak memory (MiB) |
|---|---:|---:|---:|
| Single frame | 6.93 | 11.80 | 82.0 |
| Three-frame detection | 6.88 | 12.75 | 133.1 |
| Three-frame detection and motion | 7.63 | 12.46 | 134.0 |
