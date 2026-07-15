# PH2D H2R Experiment Log

## Artifacts

- `ph2d_manifest.csv`: one row per episode, with raw task, cleaned task, coarse task, source, and embodiment.
- `ph2d_task_groups.json`: coarse task summaries and raw task membership.
- `ph2d_splits_h2r.json`: episode-level splits for controlled H2R analysis.
- `train_h2r_shared_50_50.json`: controlled OpenTau training config using shared coarse tasks and 50/50 human/robot sampling.
- `run_h2r_visualizations.sh`: reproducible visualization runner.

## Current Controlled Split

- Split name: `test_shared`
- Shared coarse tasks: `pour_chocolate`, `pick_soda_can_or_bottle`, `pick_dynamixel_box`, `pick_cube`
- Test episodes: 203 total, 103 human, 100 robot
- Visualization sampling: `--balance_by coarse_task_source`

## Initial Visualization Runs

Command:

```bash
NUM_SAMPLES=96 BATCH_SIZE=4 bash claude/ph2d/run_h2r_visualizations.sh
```

Outputs are under `outputs/ph2d_h2r/`.

| run | pool mode | samples | source silhouette | source linear probe CV acc | coarse task silhouette |
| --- | --- | ---: | ---: | --- | ---: |
| `base_first200` | `first200` | 96 | 0.0662 | 0.9900 +/- 0.0200 | 0.0053 |
| `base_lang` | `lang` | 96 | 0.0439 | 0.9684 +/- 0.0632 | 0.0775 |
| `ft0036000_first200` | `first200` | 96 | 0.0241 | 0.9789 +/- 0.0258 | -0.0071 |
| `ft0036000_lang` | `lang` | 96 | 0.0404 | 0.9800 +/- 0.0400 | 0.0141 |

## Interpretation

The fine-tuned checkpoint reduces source silhouette for `first200` compared with base, but source remains linearly separable at roughly 98% accuracy. Even `lang` pooled tokens still carry strong human/robot information. This controlled test does not yet reproduce the H2R paper's visibly mixed human/robot representation.

Next controlled steps:

1. Run larger samples and add `image0` / `all_prefix` pool modes.
2. Train `human_robot_50_50_shared` from the generated config.
3. Compare `robot_only_shared` versus `human_robot_50_50_shared` on the same `test_shared` split.
