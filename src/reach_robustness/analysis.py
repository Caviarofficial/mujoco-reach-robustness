"""Preserve denominators and use an initial-state block as the bootstrap unit."""

from collections import Counter, defaultdict

import numpy as np


def calculate(manifest, episodes, bootstrap_seed=7709, draws=10000):
    if draws < 1:
        raise ValueError("at least one bootstrap draw is required")
    plans = {plan["run_id"]: plan for plan in manifest["runs"]}
    if len(plans) != len(manifest["runs"]):
        raise ValueError("duplicate planned run")
    records = {}
    for entry in episodes:
        run_id = entry["run_id"]
        if run_id not in plans or run_id in records:
            raise ValueError(f"unplanned or duplicate result {run_id}")
        records[run_id] = entry

    expected = defaultdict(set)
    observations = defaultdict(dict)
    for run_id, plan in plans.items():
        condition = plan["condition_id"]
        pair = plan["pair_id"]
        if pair in expected[condition]:
            raise ValueError(f"duplicate {condition} slot for {pair}")
        expected[condition].add(pair)
        if (row := records.get(run_id)) is not None and row["status"] == "completed":
            if type(row.get("success")) is not bool or row.get("steps") != plan["max_steps"] or not row.get("truncated") or row.get("terminated"):
                raise ValueError(f"invalid completed episode {run_id}")
            observations[condition][pair] = row

    conditions = {}
    for condition, pairs in expected.items():
        valid = observations[condition]
        n = len(valid)
        success = sum(row["success"] for row in valid.values())
        received = sum(plan["condition_id"] == condition and run_id in records for run_id, plan in plans.items())
        hits = [row["first_hit_step"] for row in valid.values() if row["first_hit_step"] is not None]
        conditions[condition] = {
            "planned": len(pairs), "received": received, "valid": n, "success": success,
            "missing": len(pairs) - received, "execution_errors": received - n,
            "success_rate": success / n if n else None,
            "right_censored": n - len(hits),
            "first_hit_median_reached_only": float(np.median(hits)) if hits else None,
            "mean_final_error_m": float(np.mean([row["final_error_m"] for row in valid.values()])) if n else None,
            "first_hit_cdf": [sum(hit <= step for hit in hits) / n if n else None for step in range(51)],
        }

    comparisons = {}
    for condition in sorted(expected.keys() - {"clean"}):
        if "clean" not in expected:
            break
        usable = sorted(observations["clean"].keys() & observations[condition].keys())
        outcomes = [(observations["clean"][pair]["success"], observations[condition][pair]["success"]) for pair in usable]
        fourfold = Counter(outcomes)
        excluded = sorted((expected["clean"] | expected[condition]) - set(usable))
        differences = np.asarray([int(b) - int(a) for a, b in outcomes], dtype=float)
        if differences.size:
            rng = np.random.default_rng(bootstrap_seed)
            samples = rng.choice(differences, size=(draws, len(differences)), replace=True).mean(axis=1)
            limits = (100 * np.quantile(samples, [0.025, 0.975])).tolist()
            delta = float(100 * differences.mean())
        else:
            limits, delta = None, None
        comparisons[condition] = {
            "paired_n": len(usable), "excluded_pairs": excluded, "right_minus_clean_pp": delta,
            "percentile_ci95_pp": limits,
            "fourfold": {
                "both_success": fourfold[True, True], "clean_only": fourfold[True, False],
                "perturbed_only": fourfold[False, True], "both_failure": fourfold[False, False],
            },
        }
    return {
        "preset": manifest["preset"], "conditions": conditions, "comparisons": comparisons,
        "bootstrap": {"seed": bootstrap_seed, "draws": draws, "unit": "initial-state seed", "interval": "percentile 95%"},
    }
