# Robotaxi: environment and RL agent

Report: [report/report.pdf](report/report.pdf). How to build it from source:
[report/README.md](report/README.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/); Python 3.11 is installed automatically.

```bash
uv sync
```

Everything runs on CPU. If JAX on macOS tries to use another backend, put `JAX_PLATFORM_NAME=cpu`
in front of the commands below.

## Assignment 1: environment

### Results

Videos of the autopilot, a hand-written driver used to check the environment and the reward:

- [results/dry.mp4](results/dry.mp4): map 1, dry road, reaches the goal;
- [results/wet.mp4](results/wet.mp4): map 1, wet road ($\mu = 0.5$), reaches the goal;
- [results/ice.mp4](results/ice.mp4): map 1, ice ($\mu = 0.1$), slides into a wall;
- [results/map2.mp4](results/map2.mp4): map 2, dry road, hits a moving obstacle.

### Reproduction

Drive the car with the arrow keys, or let the autopilot drive:

```bash
uv run python src/main_robotaxi.py
uv run python src/main_robotaxi.py --autopilot
```

Options: `--map {0,1,2}` selects the map, `--mu` the road grip (1.0 dry, 0.5 wet, 0.1 ice),
`--max-steps` and `--episodes` the episode length and count, `--checkpoint PATH` a trained policy
from Assignment 2, `--record FILE.mp4` saves a video, `--headless` runs without a window.

Record the four videos:

```bash
uv run python src/main_robotaxi.py --autopilot --mu 1.0 --headless --record results/dry.mp4
uv run python src/main_robotaxi.py --autopilot --mu 0.5 --headless --record results/wet.mp4
uv run python src/main_robotaxi.py --autopilot --mu 0.1 --headless --record results/ice.mp4
uv run python src/main_robotaxi.py --autopilot --map 2 --headless --record results/map2.mp4
```

The braking test and the episode returns of Chapter 1 of the report are reproduced as described in
[tools/README.md](tools/README.md).

## Assignment 2: RL agent

### Results

Checkpoint of the final policy (PPO from scratch, seed 1):
[results/checkpoints/ppo_seed1.msgpack](results/checkpoints/ppo_seed1.msgpack). The same folder
holds the other policies compared in the report: PPO from scratch (`ppo_seed0` to `ppo_seed2`),
BC → PPO (`bc_ppo_seed0` to `bc_ppo_seed2`) and behaviour cloning alone (`bc_seed0` to `bc_seed2`).

Videos of the final policy from the standard start:

- [results/policy_map1.mp4](results/policy_map1.mp4): map 1, dry road, reaches the goal;
- [results/policy_map2.mp4](results/policy_map2.mp4): map 2, dry road, reaches the goal where the
  autopilot crashes;
- [results/policy_wet.mp4](results/policy_wet.mp4): map 1, wet road, reaches the goal;
- [results/policy_ice.mp4](results/policy_ice.mp4): map 1, ice, which was not in training, crashes.

For comparison, [results/bc_ppo_map2.mp4](results/bc_ppo_map2.mp4) shows the BC → PPO policy
(seed 0) on map 2.

### Reproduction

Train a policy. A run saves the policy to `results/checkpoints/<mode>_seed<k>.msgpack`, replacing
the checkpoint of the same name, and its training metrics to `runs/<mode>_seed<k>/`:

```bash
uv run python src/algorithms/train.py --mode bc_ppo --seed 0   # behaviour cloning, then PPO
uv run python src/algorithms/train.py --mode ppo --seed 0      # PPO from scratch
```

Watch a policy drive, and record the five videos:

```bash
C=results/checkpoints/ppo_seed1.msgpack
uv run python src/main_robotaxi.py --checkpoint $C
uv run python src/main_robotaxi.py --checkpoint $C --map 1 --headless --record results/policy_map1.mp4
uv run python src/main_robotaxi.py --checkpoint $C --map 2 --headless --record results/policy_map2.mp4
uv run python src/main_robotaxi.py --checkpoint $C --mu 0.5 --headless --record results/policy_wet.mp4
uv run python src/main_robotaxi.py --checkpoint $C --mu 0.1 --headless --record results/policy_ice.mp4
uv run python src/main_robotaxi.py --checkpoint results/checkpoints/bc_ppo_seed0.msgpack \
    --map 2 --headless --record results/bc_ppo_map2.mp4
```

All training runs of the report, the evaluation and the learning curves of Chapter 2 are
reproduced as described in [tools/README.md](tools/README.md).
