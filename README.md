# SRL-MPC

SRL-MPC: Shape-Aware Reinforcement Learned Model Predictive Control

## Installation

Python >= 3.11.

```bash
pip install -e .
```

Main dependencies (pulled in by `pip install -e .`): `ir-sim` (simulator), `cvxpy`, `cvxpylayers`, `diffcp`, `torch`, `torchrl`, `tensordict`, `gctl`, `shapely`. See `pyproject.toml`.

## Scenarios

`scenarios/` contains exactly the scenarios reported in the paper. Each folder has `env.yaml` (the ir-sim world) and `controller.yaml` (byte-identical to the controller the paper checkpoint was trained with); the held-out scenarios add a `benchmark.yaml` with their structured layout.

| Scenario | In the paper | Contents |
|---|---|---|
| `random_polygon` | training world; density sweep N ∈ {10, 15, 20, 25} via `-n`; 25-robot rollout figure | 15 random convex polygon robots, 10 m × 10 m, random start-goal pairs |
| `random_polygon10` | N = 10 row of the sweep | same generator, 10 robots |
| `cross_geometry` | held-out "cross geometry" rollout | elongated rectangles, circles and polygons exchanging goals |
| `nonconvex_union` | held-out "nonconvex union" rollout | nonconvex footprints exchanging goals |
| `circular_polygon` | held-out "circular polygon" rollout | polygons on a circle crossing to the opposite side |
| `through_traffic` | held-out "through traffic" rollout | 5 robots crossing a band of 5 slow moving obstacles |

## Run the pretrained SRL-MPC policy (the paper's demos)

The paper checkpoint ships at `saved_checkpoints/20260507_110350/ppo_batch_500.pt`, together with the `config/` it was trained with, its `note.md` (observation / action / reward snapshot), and the training logs. `policy_eval.py` loads it and runs it in a scenario with visualization; `-s` picks the scenario world and the controller comes from the checkpoint.

```bash
# ten random convex polygons (one episode, with display)
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s random_polygon10 --episodes 1

# density sweep of the paper: 10 / 15 / 20 / 25 robots in the training family
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s random_polygon -n 25 --episodes 1

# held-out scenarios of the paper
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s cross_geometry --episodes 1
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s nonconvex_union --episodes 1
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s circular_polygon --episodes 1
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s through_traffic --episodes 1

# save the animation of a run, or the first successful episode as an MP4
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s cross_geometry --episodes 1 -a
python -m srl_mpc.training.script.policy_eval -c saved_checkpoints -s cross_geometry --episodes 5 --save-first-success-animation videos/

## Train by yourself

```bash
python -m srl_mpc.training.run_train
```

Configuration lives in `srl_mpc/training/config/` (`env.yaml`, `controller.yaml`, `train.yaml`) and equals the paper's training setup. Checkpoints, config snapshots, `note.md`, and logs are written to `checkpoints/<timestamp>/`; `policy_eval.py` picks the newest run there by default.


