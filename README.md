# Plain Multi-UAV Baselines

This folder is for **no observation normalization** experiments.

Included agents:
- `agent_sac_plain.py`
- `agent_ppo_plain.py`
- `agent_ddpg_plain.py`

Included notebooks:
- `test_sac_plain_uav3.ipynb`
- `test_ppo_plain_uav3.ipynb`
- `test_ddpg_plain_uav3.ipynb`
- `plot_plain_multi_uav_sac_ppo_ddpg.ipynb`

## How to run UAV2--UAV7

Copy each test notebook and change only:

```python
N_UAVS = 3
```

to the UAV count you want.

Outputs are saved to:

```text
outputs_plain_multi_uav/
├── sac_plain/uavN/
├── ppo_plain/uavN/
└── ddpg_plain/uavN/
```

Each run saves:
- `training_logs.npz`
- `training_logs.csv`
- `eval_logs.csv`
- `ckpt.pt`
- `metrics_standard.npz`
- `run_config.json`

The plot notebook reads `metrics_standard.npz`.
