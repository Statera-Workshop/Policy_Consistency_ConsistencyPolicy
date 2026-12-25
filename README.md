# Policy_Consistency_ConsistencyPolicy

**Phase 2 item `ConsistencyPolicy` - S-verification (works + converges on simple data) on LeRobot PushT**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| ConsistencyPolicy | M08 control.action_policy | imitation | from_scratch | pass | 0.811 mean over 10 seeds (range 0.778 - 0.843) |

## Method

Consistency training (EDM parameterisation, sigma 0.002..2, N=40, pseudo-Huber, stop-gradient target) of a 1-step action-chunk sampler; convergence judged on the 1-step sample MSE of fixed train chunks (the CT loss is not monotone).

Paper: Prasad et al., Consistency Policy (arXiv:2405.07503); Song & Dhariwal, improved consistency training (arXiv:2310.14189)

## Results (LeRobot PushT (low-dimensional observations), 90 / 10 episode split)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| pol_consistency | 777 | pass | chunk_skill_vs_mean | 0.803 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.033, mse_2step=0.028, sample_mse_first10=0.175, sample_mse_last10=0.041, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s778 | 778 | pass | chunk_skill_vs_mean | 0.812 | 0.029 -> 0.014 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.032, mse_2step=0.028, sample_mse_first10=0.184, sample_mse_last10=0.022, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s779 | 779 | pass | chunk_skill_vs_mean | 0.811 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.032, mse_2step=0.028, sample_mse_first10=0.183, sample_mse_last10=0.087, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s780 | 780 | pass | chunk_skill_vs_mean | 0.804 | 0.029 -> 0.014 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.033, mse_2step=0.030, sample_mse_first10=0.184, sample_mse_last10=0.020, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s781 | 781 | pass | chunk_skill_vs_mean | 0.813 | 0.028 -> 0.014 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.032, mse_2step=0.029, sample_mse_first10=0.180, sample_mse_last10=0.018, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s782 | 782 | pass | chunk_skill_vs_mean | 0.819 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.031, mse_2step=0.035, sample_mse_first10=0.186, sample_mse_last10=0.023, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s783 | 783 | pass | chunk_skill_vs_mean | 0.778 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.037, mse_2step=0.038, sample_mse_first10=0.175, sample_mse_last10=0.021, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s784 | 784 | pass | chunk_skill_vs_mean | 0.815 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.031, mse_2step=0.028, sample_mse_first10=0.176, sample_mse_last10=0.022, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s785 | 785 | pass | chunk_skill_vs_mean | 0.810 | 0.029 -> 0.015 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.032, mse_2step=0.028, sample_mse_first10=0.180, sample_mse_last10=0.028, steps=200000, peak_vram_gb=0.050, params=667424 |
| pol_consistency_s786 | 786 | pass | chunk_skill_vs_mean | 0.843 | 0.029 -> 0.014 | 0.10 | mse_mean_baseline=0.169, mse_1step=0.026, mse_2step=0.024, sample_mse_first10=0.180, sample_mse_last10=0.019, steps=200000, peak_vram_gb=0.050, params=667424 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| pol_consistency_model.pth | pol_consistency | `e477514e5a47e21bf611bb486ebb1176472448996d5c8e6dd0866415e04527ee` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python policy_pusht.py --model consistency --name pol_consistency --minutes 60
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
