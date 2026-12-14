# MuJoCo Reach Robustness Demo

Compare a proportional position controller under observation noise and action delay in a CPU-only FetchReach-v4 benchmark. All three conditions share the same 100 evaluation seeds and are run in randomized order within each initial state.

![Results for 100 seeds per condition. All end at 100% success; the action-delay curve reaches the threshold later on average.](docs/comparison.png)

## Run it

From the repository with [uv](https://docs.astral.sh/uv/) installed:

```bash
MUJOCO_GL=disable uv run --locked reach-robustness run --preset smoke --out out/smoke
MUJOCO_GL=disable uv run --locked reach-robustness run --preset formal --out out/formal
```

These commands produce the frozen `manifest.json`, an append-only `episodes.jsonl`, step traces in `logs/`, `summary.json`, and `comparison.png`. Choose a new output directory to keep existing results intact. Linux CPU smoke and the full run were verified using Python 3.12.15, Gymnasium 1.4.0, Gymnasium-Robotics 1.4.2, MuJoCo 3.3.7, and NumPy 2.5.5. The tested combination is in [uv.lock](uv.lock). The unpinned combination with MuJoCo 4.1.0 failed at FetchReach initialization.

## Protocol and results

The pilot used seeds 0–9. The formal run used seeds 1000–1099, with schedules and independent noise seeds in the manifest. Pilot parameters were kept for the formal run. Each episode ran exactly 50 controller steps with gain 8 m⁻¹. Observation noise added independent Gaussian noise with standard deviation 0.02 m per Cartesian axis to the controller's position input. The delay used a 2-step FIFO (80 ms); the queue was cleared on reset. Success is the environment's true `is_success` at step 50. First arrival is the first successful step, with never-reached episodes treated as right-censored.

| Condition | Successful / valid | Median first hit | Mean final error |
| --- | ---: | ---: | ---: |
| Clean | 100 / 100 | 4 steps | 2.20 mm |
| Observation noise | 100 / 100 | 4 steps | 12.85 mm |
| Action delay | 100 / 100 | 5 steps | 2.20 mm |

All 300 planned episodes completed, with 100 usable pairs per contrast. The observed final-success difference was 0 percentage points for each. The empirical paired bootstrap interval is [0, 0] because every sampled pair agreed on final success. This ceiling effect limits conclusions about success-rate differences outside the tested setup.

The [formal manifest](examples/formal/manifest.json), [episode records](examples/formal/episodes.jsonl), [raw step traces](examples/formal/traces.zip), [machine-readable results](examples/formal/summary.json), and [pilot results](examples/pilot-summary.json) are available. To inspect individual traces, extract `traces.zip` into the directory containing its matching `episodes.jsonl`.

## Replays

| Replay | Evidence |
| --- | --- |
| [Successful episode](examples/videos/success.mp4) | [Formal trace metadata](examples/videos/success.json) |
| [Failed episode](examples/videos/failure.mp4) | [Separate stress run metadata](examples/videos/failure.json). Its 48-step delay belongs to [the stress fixture](examples/stress), outside the formal comparison. |

Each video is regenerated from a seed and checked against the recorded per-step trajectory and success outcome. Video export needs an OpenGL context (for example Linux EGL) and the `video` extra. One Linux EGL command is:

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl uv run --locked --extra video \
  reach-robustness replay --run-dir out/formal --outcome success --out out/success.mp4
```

To regenerate failure evidence, first run `reach-robustness run --preset stress --delay-steps 48 --out out/stress` with the locked environment, then use `replay --run-dir out/stress --outcome failure --out out/failure.mp4`.

## Inspect the runs

From a local clone of [Robot Eval Inspector](https://github.com/Caviarofficial/robot-eval-inspector), after extracting the formal trace archive into the run directory:

```bash
uv run robot-eval-inspector report --manifest ../mujoco-reach-robustness/examples/formal/manifest.json \
  --episodes ../mujoco-reach-robustness/examples/formal/episodes.jsonl \
  --compare clean observation_noise --compare clean action_delay --mode perturbation \
  --strict --out out/reach-report
```

Sources: [FetchReach environment semantics](https://robotics.farama.org/envs/fetch/reach/), [interval estimates for RL benchmarks](https://arxiv.org/abs/2108.13264), and [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065) for experiment design and figure checks.
