# Stage two · Motion forecasting with a fixed detector

## Decision and estimated time

Use the detection checkpoint from epoch 87 of `motion_joint100`. Keep the detector, learned temporal fusion, and their normalization statistics fixed. Train a fresh motion head. This isolates motion learning from changes in which pedestrians the detector finds.

**Reserve 35–50 minutes for up to 30 epochs** on the local RTX 4080 SUPER. This is a planning range. The launcher limits epochs and uses early stopping, with no wall-clock cutoff.

| Evidence | Time |
|---|---:|
| Previous frozen runs, including validation | 86.12 and 88.03 seconds per epoch |
| Stage-two timing sample, excluding optimizer steps and checkpoint writes | 58.89 seconds per projected epoch |
| 30 epochs at the two previously measured rates | 43.1–44.0 minutes |
| 100 epochs at the same rates, for comparison | 143.5–146.7 minutes |

The timing sample used 100 batches, skipped the first five for timing, and ran all 1,401 validation windows. It estimated 40.2 ms per batch and measured 20.29 seconds for validation. Actual training includes optimizer updates, checkpoint writes, and training-mode normalization in the new head. System load and data access can change the total time.

## Preparation checks

On December 14, 2026, a read-only pass over the local model reproduced epoch 87 detection mAP50–95 of 0.491877 and 7,449 matches among 13,064 eligible targets. The new head predicted zero displacement at initialization. Its mean center error was 83.00 pixels, equal to the stationary reference. Gradients reached the head, no optimizer steps ran, and every parameter and buffer remained unchanged.

| File or identifier | Value |
|---|---|
| Source checkpoint | `runs/temporal/motion_joint100/best.pth` |
| SHA-256 | `be64205e95c6f087c1171d4d4f5cca51eba0c363e4d8b922ba53eaa9fa542f1d` |
| Architecture checkpoint | `runs/detect/mot17_v2_baseline/weights/best.pt` |
| Local preflight record | `runs/temporal/motion_stage2_preflight_20261214_221216/preflight.json` |

The launcher reads the source run's configuration and detection scores. Keep its `args.json`, `results.csv`, and checkpoint together. The Python loader restores the detector and fusion with strict key checking and ignores the previous motion parameters. Only the 210,054 new motion parameters receive gradients.

## Run from PowerShell

The first command checks the setup and writes diagnostics to a timestamped directory. It performs no parameter updates. The second command starts training when explicitly requested.

```powershell
.\scripts\run_stage2.ps1
.\scripts\run_stage2.ps1 -Train
```

The training command uses 3,839 training windows, batch size 4, 640-pixel inputs, seed 0, AdamW with learning rate 0.001, and a 0.5-second prediction horizon. The three frames are nominally 0.1 seconds apart. The additional 0.2-second history requirement preserves the previous comparison set.

The launcher refuses to overwrite an existing run. Supply `-Name` to choose another directory under `runs/temporal`. To check progress from a second PowerShell window, use the following command.

```powershell
.\scripts\training_status.ps1 -Run runs/temporal/motion_stage2
```

## Selection and evaluation

The lowest mean validation center error on matched targets determines `best_motion.pth`. Five consecutive epochs without a strictly lower error trigger early stopping. For example, a minimum at epoch 3 followed by five misses ends training after epoch 8. The 30-epoch ceiling applies even if the score keeps improving. Detection mAP is expected to stay fixed, so use the motion checkpoint for inference.

Check that match coverage and detection metrics remain stable. Compare against the original epoch 87 forecast of 79.45 pixels and its optical-flow reference of 60.19 pixels on the same targets. Use the paired comparison below to compare against the best motion checkpoint from epoch 3 on shared identities. Flow is evaluated separately after training to keep repeated validation inexpensive.

```powershell
.\ouster-env\Scripts\python.exe train_temporal.py --weights runs/detect/mot17_v2_baseline/weights/best.pt --evaluate runs/temporal/motion_stage2/best_motion.pth --workers 2 --flow-reference --output runs/temporal/motion_stage2_eval
.\ouster-env\Scripts\python.exe compare_motion.py runs/temporal/motion_joint100/review/e3_ordered.csv runs/temporal/motion_stage2_eval/ordered_matches.csv
```

The optional three-order evaluation adds time beyond the training estimate. The two validation scenes have already informed model selection. Treat these comparisons as validation results until tested on new scenes.
