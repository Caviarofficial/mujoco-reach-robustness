"""Pinned FetchReach protocol and deterministic paired rollout collection."""

from collections import deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import math
import platform
import random

import numpy as np

ENVIRONMENT = "FetchReach-v4"
CONDITIONS = ("clean", "observation_noise", "action_delay")
PRESETS = {"smoke": range(3), "pilot": range(10), "formal": range(1000, 1100), "stress": range(1000, 1100)}


@dataclass(frozen=True)
class Settings:
    gain: float = 8.0
    noise_std: float = 0.02
    delay_steps: int = 2
    max_steps: int = 50
    order_seed: int = 2186
    noise_master_seed: int = 701754

    def __post_init__(self):
        if not math.isfinite(self.gain) or self.gain <= 0 or not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("gain must be positive and noise deviation nonnegative, both finite")
        if type(self.delay_steps) is not int or self.delay_steps < 0 or self.max_steps != 50:
            raise ValueError("delay must be a nonnegative integer and horizon must be 50")


class ActionDelay:
    def __init__(self, steps):
        self.steps = steps
        self.reset()

    def reset(self):
        self.pending = deque(np.zeros(4, dtype=np.float32) for _ in range(self.steps))

    def apply(self, action):
        self.pending.append(action.copy())
        return self.pending.popleft()


def observed_position(achieved_goal, rng, sigma):
    return achieved_goal.copy() if sigma == 0 else achieved_goal + rng.normal(0, sigma, size=3)


def position_policy(goal, position, gain):
    return np.append(np.clip(gain * (goal - position), -1, 1), 0).astype(np.float32)


def make_env(settings, render_mode=None):
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    return gym.make(ENVIRONMENT, max_episode_steps=settings.max_steps, render_mode=render_mode)


def initial_state(obs):
    return {"goal_m": obs["desired_goal"].tolist(), "position_m": obs["achieved_goal"].tolist()}


def fingerprint(initial):
    return sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest()


def dependency_versions():
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")},
    }


def make_manifest(env, preset, settings):
    versions = dependency_versions()
    schedule = random.Random(settings.order_seed)
    rows = []
    conditions = ("action_delay",) if preset == "stress" else CONDITIONS
    for seed in PRESETS[preset]:
        obs, _ = env.reset(seed=seed)
        initial = initial_state(obs)
        initial_hash = fingerprint(initial)
        order = list(conditions)
        schedule.shuffle(order)
        noise_seed = int(np.random.SeedSequence([settings.noise_master_seed, seed]).generate_state(1)[0])
        for condition in order:
            rows.append({
                "run_id": f"{preset}-{seed}-{condition}", "benchmark": ENVIRONMENT,
                "task_id": "fetch-reach", "seed": seed, "init_state_id": initial_hash,
                "condition_id": condition, "cohort": condition, "pair_id": f"seed-{seed}",
                "max_steps": settings.max_steps, "order": len(rows),
                "initial_state": initial, "noise_seed": noise_seed,
                "noise_std_m": settings.noise_std if condition == "observation_noise" else 0.0,
                "delay_steps": settings.delay_steps if condition == "action_delay" else 0,
                "protocol": {
                    "benchmark_version": f"gymnasium-robotics-{versions['gymnasium-robotics']}",
                    "simulator_version": f"mujoco-{versions['mujoco']}",
                    "strategy_version": f"proportional-v1-gain-{settings.gain:g}",
                    "observation_schema": "fetch-goal-position-v1", "action_schema": "fetch-cartesian-4d-v1",
                    "scoring_rule": "final-info-is-success-at-step-50", "base_scene_hash": initial_hash,
                    "scene_hash": initial_hash,
                },
            })
    return {
        "schema_version": 1, "preset": preset, "environment": ENVIRONMENT,
        "versions": versions, "settings": asdict(settings), "control_dt_s": float(env.unwrapped.dt), "runs": rows,
    }


def rollout(env, plan, settings, on_step, on_frame=None):
    obs, _ = env.reset(seed=plan["seed"])
    if fingerprint(initial_state(obs)) != plan["init_state_id"]:
        raise ValueError("reset state differs from the frozen manifest")
    rng = np.random.default_rng(plan["noise_seed"])
    delay = ActionDelay(plan["delay_steps"])
    first_hit = None
    if on_frame:
        on_frame(env.render())
    for step in range(1, plan["max_steps"] + 1):
        target = obs["desired_goal"]
        position = obs["achieved_goal"]
        perceived = observed_position(position, rng, plan["noise_std_m"])
        action = position_policy(target, perceived, settings.gain)
        executed = delay.apply(action)
        obs, reward, terminated, truncated, info = env.step(executed)
        success = bool(info["is_success"])
        if first_hit is None and success:
            first_hit = step
        on_step({
            "step": step, "goal_m": target.tolist(), "true_position_m": position.tolist(),
            "perceived_position_m": perceived.tolist(), "proposed_action": action.tolist(),
            "executed_action": executed.tolist(), "next_position_m": obs["achieved_goal"].tolist(),
            "is_success": success, "reward": float(reward),
            "terminated": bool(terminated), "truncated": bool(truncated),
        })
        if on_frame:
            on_frame(env.render())
        if terminated or truncated:
            break
    if step != plan["max_steps"] or terminated or not truncated:
        raise ValueError(f"unexpected terminal at step {step}: terminated={terminated}, truncated={truncated}")
    return {
        "status": "completed", "steps": step, "success": success,
        "terminated": False, "truncated": True,
        "first_hit_step": first_hit, "first_hit_right_censored": first_hit is None,
        "final_error_m": float(np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])),
        "failure_reason": None if success else "Target outside threshold at step 50",
    }
