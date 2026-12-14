# Temporal YOLO research plan

## Research questions

1. Can two earlier frames improve pedestrian detection in the current frame? Compare against a single-frame detector trained on the same target frames with the same number of updates.
2. Can the model predict where each pedestrian will be about half a second later? Compare center error and box overlap against a stationary box, optical flow, and a separate reference that uses annotated trajectories.

The model receives only past and current images. Future annotations supply training targets and evaluation data. A later photograph can be displayed after inference for visual inspection.

## Initial assessment

At commit `6234ccb`, a YOLO11n forward pass succeeded on an RTX 4080 SUPER with Python 3.10, PyTorch 2.5.1+cu121, and the local copy of Ultralytics 8.4.30. Two MOT17 runs had produced configurations and batch images. The only trained checkpoints available came from KITTI.

**The original split leaked every validation image.** SHA-256 checks found only 5,316 unique images among 12,582 training and 3,366 validation files. Each validation image appeared twice in training with identical labels. The split assigned the FRCNN, DPM, and SDP copies of the same video to different sets. All subsequent comparisons use the rebuilt split.

The original YOLO labels retained only class and box coordinates. MOT17 also provides track IDs and visibility. Track IDs are local to each sequence, and the seven videos run at 14, 25, or 30 FPS. A fixed frame count therefore represents different time intervals across videos.

## Implementation and acceptance criteria

| Stage | Acceptance criteria | Status |
|---|---|---|
| Rebuild the dataset | Keep the FRCNN copy of each video. Train on 02, 04, 05, 10, and 13. Validate on 09 and 11. Verify 3,891 training frames and 1,425 validation frames, one label file per image, disjoint sequences, and no duplicate hashes. Preserve the original data. | Passed |
| Establish a single-frame baseline | Train YOLO11n for one epoch at 640 pixels, batch size 16, seed 0. Verify metrics, CSV output, and both checkpoints. Keep the longer run separate. | Both runs completed. The longer run stopped at epoch 88 and peaked at epoch 58. |
| Build temporal samples | Use three frames from one sequence. Apply the same geometry to all images and boxes. Match identities within each video, record actual time intervals, and mask missing future targets. Test sequence boundaries and gaps. | Passed |
| Test temporal detection | Share the backbone, fuse features at three scales, and retain the detection head. Verify forward and backward passes and checkpoint reloads. Compare single, repeated, chronological, and reordered inputs. Measure precision, recall, mAP, latency, and memory. | Initial controls completed with one seed |
| Forecast displacement | Train on matched future centers. Report match coverage, center error, and future box IoU per sequence. Evaluate predictions without ground-truth identities at inference. | Frozen-detector and joint experiments completed for one epoch each |

Project-specific code stays outside the local Ultralytics tree so experiments can reuse the original detector and pretrained weights. The [experiment report](EXPERIMENTS.md) records the measured results. The [README](README.md) provides reproduction commands.

## Next experiments

- Repeat the matched comparisons across several random seeds. Keep target frames, augmentation, forecast horizon, and update counts fixed. Use repeated frames to check whether additional parameters alone explain a gain.
- Test a smaller motion-loss weight. Compare forecasts on the intersection of matched targets and report each model's coverage separately.
- Investigate the different outcomes on sequences 09 and 11. Separate camera motion, occlusion, changes in box size, and pedestrians leaving the frame. Check the effect of rounding time intervals at lower frame rates.
- Repeat latency measurements on an idle GPU. The first measurements shared the GPU with baseline training.

Only two scenes are available for validation, and their results informed the choice of frame spacing. Generalization to unseen scenes remains an open question.
