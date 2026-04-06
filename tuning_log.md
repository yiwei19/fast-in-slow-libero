# FiS on LIBERO Tuning Log

## Experiment Table

| Trial | Task | translation_clip | rotation_clip | gripper_binary_threshold | lib_gripper_open_threshold | fx | fy | cx | cy | cfg_scale | success | reward_sum | steps | elapsed_sec | score | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T0 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | 0 | 0.0 | 300 | 37.6574 | -3.0377 | optuna |
| T1 | 0 | 0.0275 | 0.2284 | 0.7746 | 0.0368 | 175.01 | 143.47 | 104.00 | 104.00 | 1.00 | 0 | 0.0 | 300 | 37.2238 | -3.0372 | optuna |
| T0 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T1 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T2 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T3 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T4 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T5 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T6 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T7 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T8 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T9 | 0 | 0.0320 | 0.1930 | 0.5219 | 0.0481 | 130.84 | 157.51 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T1 | 0 | 0.0204 | 0.0823 | 0.2569 | 0.0380 | 110.50 | 135.01 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | eval failed with exit code 137 |
| T1 | 0 | 0.0300 | 0.0500 | 0.1000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T2 | 0 | 0.0300 | 0.0500 | 0.3000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T3 | 0 | 0.0400 | 0.0500 | 0.1000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T4 | 0 | 0.0300 | 0.0800 | 0.1000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T5 | 0 | 0.0300 | 0.0500 | 0.1000 | 0.0100 | 120.00 | 120.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T6 | 0 | 0.0300 | 0.0500 | 0.1000 | 0.0300 | 160.00 | 160.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T7 | 0 | 0.0200 | 0.0500 | 0.1000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
| T8 | 0 | 0.0400 | 0.0800 | 0.3000 | 0.0200 | 140.00 | 140.00 | 104.00 | 104.00 | 1.00 | ERR | ERR | ERR | ERR | -9999.0000 | shortlist failed with exit code 137 |
