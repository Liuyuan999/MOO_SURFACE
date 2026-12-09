"""Run one source-pinned MORL-Baselines Minecart optimizer preflight."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from surface.benchmarks.mogym.adapter import make_environment, provenance
from surface.geometry.simplex import triangular_lattice
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest


UPSTREAM_VERSION = "1.3.0"
UPSTREAM_REVISION = "7de840c6097f793273054c361a09470ccb5fdd28"
SOURCE_PATHS = (
    "surface/benchmarks/mogym/adapter.py",
    "surface/cli/run_minecart_gpi_preflight.py",
    "external/morl-baselines/UPSTREAM_REVISION",
    "external/morl-baselines/LOCAL_COMPATIBILITY_PATCHES.md",
    "external/morl-baselines/UPSTREAM_SHA256SUMS",
    "external/morl-baselines/morl_baselines/multi_policy/gpi_pd/gpi_pd.py",
    "external/morl-baselines/morl_baselines/multi_policy/linear_support/linear_support.py",
)


def _make_env(seed: int):
    import mo_gymnasium as mo_gym
    from mo_gymnasium.wrappers import MORecordEpisodeStatistics

    environment = make_environment("minecart")
    environment = MORecordEpisodeStatistics(environment, gamma=0.98)
    environment.reset(seed=seed)
    environment.action_space.seed(seed)
    environment.observation_space.seed(seed)
    return environment


def _validate(config: Mapping[str, Any], source_root: Path) -> None:
    if config.get("compatibility_patchset") != "cuda-replay-v1":
        raise RuntimeError("registered Minecart preflight requires cuda-replay-v1")
    if config.get("benchmark") != "minecart_gpi_optimizer_preflight":
        raise ValueError("runner requires benchmark=minecart_gpi_optimizer_preflight")
    if config.get("algorithm") not in {"gpi_pd", "gpi_ls"}:
        raise ValueError("algorithm must be gpi_pd or gpi_ls")
    if version("morl-baselines") != UPSTREAM_VERSION:
        raise RuntimeError(f"morl-baselines {UPSTREAM_VERSION} is required")
    revision = (source_root / "external/morl-baselines/UPSTREAM_REVISION").read_text().strip()
    if revision != UPSTREAM_REVISION or config.get("upstream_revision") != UPSTREAM_REVISION:
        raise RuntimeError("MORL-Baselines revision does not match the registered source")
    training = config["training"]
    if int(training["total_timesteps"]) != 200000:
        raise ValueError("registered Minecart preflight requires exactly 200000 timesteps")
    if float(training["gamma"]) != 0.98:
        raise ValueError("registered Minecart preflight requires gamma=0.98")
    if int(training["gradient_updates"]) != 10:
        raise ValueError("registered Minecart preflight requires 10 gradient updates")
    if int(config["evaluation"]["weight_partitions"]) < 2:
        raise ValueError("evaluation weight_partitions must be at least two")


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _agent(config: Mapping[str, Any], environment):
    from morl_baselines.multi_policy.gpi_pd.gpi_pd import GPIPD, GPILS

    training = config["training"]
    common = dict(
        env=environment,
        num_nets=int(training["num_nets"]),
        max_grad_norm=None,
        learning_rate=float(training["learning_rate"]),
        gamma=float(training["gamma"]),
        batch_size=int(training["batch_size"]),
        net_arch=[int(value) for value in training["net_arch"]],
        buffer_size=int(training["buffer_size"]),
        initial_epsilon=float(training["initial_epsilon"]),
        final_epsilon=float(training["final_epsilon"]),
        epsilon_decay_steps=int(training["epsilon_decay_steps"]),
        learning_starts=int(training["learning_starts"]),
        min_priority=float(training["min_priority"]),
        use_gpi=True,
        gradient_updates=int(training["gradient_updates"]),
        target_net_update_freq=int(training["target_net_update_freq"]),
        tau=1.0,
        log=False,
        seed=int(config["optimizer_seed"]),
        device=str(training.get("device", "cuda")),
    )
    if config["algorithm"] == "gpi_pd":
        return GPIPD(
            **common,
            per=True,
            gpi_pd=True,
            dyna=True,
            alpha_per=float(training["alpha_per"]),
            dynamics_uncertainty_threshold=float(training["dynamics_uncertainty_threshold"]),
            dynamics_net_arch=[int(value) for value in training["dynamics_net_arch"]],
            dynamics_buffer_size=int(training["dynamics_buffer_size"]),
            dynamics_rollout_batch_size=int(training["dynamics_rollout_batch_size"]),
            dynamics_train_freq=lambda _: int(training["dynamics_train_frequency"]),
            dynamics_rollout_freq=int(training["dynamics_rollout_frequency"]),
            dynamics_rollout_starts=int(training["dynamics_rollout_starts"]),
            dynamics_rollout_len=int(training["dynamics_rollout_length"]),
            real_ratio=float(training["real_ratio"]),
        )
    return GPILS(**common, per=False)


def _evaluate(agent, weights: np.ndarray, config: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    evaluation = config["evaluation"]
    episodes = int(evaluation["episodes_per_weight"])
    seed_base = int(evaluation["seed_base"])
    gamma = float(config["training"]["gamma"])
    returns = np.empty((len(weights), episodes, 3), dtype=float)
    total_steps = 0
    for weight_index, weight in enumerate(weights):
        for episode in range(episodes):
            seed = seed_base + episode
            environment = _make_env(seed)
            observation, _ = environment.reset(seed=seed)
            discounted = np.zeros(3, dtype=float)
            discount = 1.0
            done = False
            try:
                while not done:
                    action = agent.eval(observation, weight.astype(np.float32))
                    observation, reward, terminated, truncated, _ = environment.step(action)
                    discounted += discount * np.asarray(reward, dtype=float)
                    discount *= gamma
                    total_steps += 1
                    done = bool(terminated or truncated)
            finally:
                environment.close()
            returns[weight_index, episode] = discounted
    return returns, returns.mean(axis=1), total_steps


def _metrics(weights: np.ndarray, episode_returns: np.ndarray, mean_returns: np.ndarray, config: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = config["evaluation"]
    reference = np.asarray(evaluation["hypervolume_reference_point"], dtype=float)
    indices = NonDominatedSorting().do(-mean_returns, only_non_dominated_front=True)
    front = mean_returns[indices]
    hv = float(HV(ref_point=-reference)(-front))
    environment = make_environment("minecart")
    try:
        known = np.asarray(environment.unwrapped.pareto_front(gamma=float(config["training"]["gamma"])), dtype=float)
    finally:
        environment.close()
    scale = np.maximum(np.ptp(known, axis=0), 1e-12)
    igd = float(IGD((known - known.min(axis=0)) / scale)((front - known.min(axis=0)) / scale))
    ore = mean_returns[:, :2]
    varying = np.ptp(mean_returns, axis=0)
    unique = np.unique(np.round(mean_returns, decimals=8), axis=0)
    support = [
        np.asarray(item.detach().cpu() if hasattr(item, "detach") else item, dtype=float).tolist()
        for item in config["_agent"].weight_support
    ]
    metrics = {
        "algorithm": config["algorithm"],
        "optimizer_seed": int(config["optimizer_seed"]),
        "training_timesteps_completed": int(config["_agent"].global_step),
        "training_episodes_completed": int(config["_agent"].num_episodes),
        "weight_support_size": len(support),
        "weight_support": support,
        "returned_policies": len(mean_returns),
        "nondominated_policies": len(indices),
        "unique_return_vectors": len(unique),
        "policies_collecting_ore": int(np.count_nonzero(np.any(ore > 1e-8, axis=1))),
        "policies_collecting_ore_1": int(np.count_nonzero(ore[:, 0] > 1e-8)),
        "policies_collecting_ore_2": int(np.count_nonzero(ore[:, 1] > 1e-8)),
        "maximum_ore_1": float(np.max(ore[:, 0])),
        "maximum_ore_2": float(np.max(ore[:, 1])),
        "objective_ranges": varying.tolist(),
        "objectives_with_nonzero_range": int(np.count_nonzero(varying > 1e-8)),
        "hypervolume": hv,
        "hypervolume_reference_point": reference.tolist(),
        "normalized_igd_to_official_front": igd,
        "official_reference_front_size": len(known),
        "finite_returns": bool(np.all(np.isfinite(episode_returns))),
        "minimum_episode_ore_return": float(np.min(episode_returns[:, :, :2])),
        "maximum_episode_ore_return": float(np.max(episode_returns[:, :, :2])),
    }
    thresholds = config["admission"]
    checks = {
        "finite_returns": metrics["finite_returns"],
        "training_budget_completed": metrics["training_timesteps_completed"] >= int(config["training"]["total_timesteps"]),
        "weight_support_nontrivial": metrics["weight_support_size"] >= int(thresholds["minimum_weight_support"]),
        "nondominated_policy_count": metrics["nondominated_policies"] >= int(thresholds["minimum_nondominated_policies"]),
        "ore_policy_count": metrics["policies_collecting_ore"] >= int(thresholds["minimum_ore_collecting_policies"]),
        "both_ores_recovered": metrics["maximum_ore_1"] > 0.0 and metrics["maximum_ore_2"] > 0.0,
        "objective_variation": metrics["objectives_with_nonzero_range"] >= int(thresholds["minimum_varying_objectives"]),
    }
    metrics["admission"] = {"admitted": all(checks.values()), "checks": checks}
    return metrics


def run(config: Mapping[str, Any], *, root: Path, source_root: Path) -> Path:
    resolved = resolve_config(config)
    root, source_root = root.resolve(), source_root.resolve()
    _validate(resolved, source_root)
    output_root = root / str(resolved.get("output_root", "results/continuous_rl_development/minecart_gpi_preflight"))
    suite = output_root / "_suites" / str(resolved["suite_name"])
    suite.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(suite / "config.resolved.yaml", resolved)
    manifest = RunManifest.create(resolved, root=source_root, source_paths=SOURCE_PATHS)
    write_json_atomic(suite / "manifest.json", manifest.as_dict())
    _seed_everything(int(resolved["optimizer_seed"]))
    training_env = _make_env(int(resolved["optimizer_seed"]))
    evaluation_env = _make_env(int(resolved["evaluation"]["training_evaluation_seed"]))
    agent = _agent(resolved, training_env)
    os.environ.setdefault("WANDB_MODE", "disabled")
    started = time.perf_counter()
    try:
        training = resolved["training"]
        agent.train(
            total_timesteps=int(training["total_timesteps"]),
            eval_env=evaluation_env,
            ref_point=np.asarray(resolved["evaluation"]["hypervolume_reference_point"], dtype=float),
            known_pareto_front=None,
            num_eval_weights_for_front=int(training["num_eval_weights_for_front"]),
            num_eval_episodes_for_front=int(training["num_eval_episodes_for_front"]),
            num_eval_weights_for_eval=int(training["num_eval_weights_for_eval"]),
            timesteps_per_iter=int(training["timesteps_per_iteration"]),
            weight_selection_algo="gpi-ls",
            eval_freq=int(training["evaluation_frequency"]),
            eval_mo_freq=int(training["multiobjective_evaluation_frequency"]),
            checkpoints=False,
        )
        training_seconds = time.perf_counter() - started
        mesh = triangular_lattice(int(resolved["evaluation"]["weight_partitions"]))
        weights = mesh.barycentric
        episode_returns, mean_returns, evaluation_steps = _evaluate(agent, weights, resolved)
        mutable = dict(resolved)
        mutable["_agent"] = agent
        metrics = _metrics(weights, episode_returns, mean_returns, mutable)
        metrics.update(
            training_wall_time_seconds=training_seconds,
            independent_evaluation_environment_steps=evaluation_steps,
            environment_provenance=provenance("minecart").__dict__,
            upstream={"package": "morl-baselines", "version": UPSTREAM_VERSION, "revision": UPSTREAM_REVISION},
            generated_at=datetime.now(timezone.utc).isoformat(),
            claim_scope="optimizer-quality development preflight only; no SURFACE comparison or PF-area claim",
        )
        agent.save(save_replay_buffer=False, save_dir=str(suite), filename="conditioned_model")
        write_npz_atomic(
            suite / "evaluation.npz", weights=weights,
            episode_discounted_returns=episode_returns,
            mean_discounted_returns=mean_returns,
            nondominated_indices=np.asarray(NonDominatedSorting().do(-mean_returns, only_non_dominated_front=True), dtype=int),
        )
        write_json_atomic(suite / "metrics.json", metrics)
        write_json_atomic(suite / "decision.json", {
            "status": "approved_for_conditioned_surface_preflight" if metrics["admission"]["admitted"] else "blocked_optimizer_quality",
            "algorithm": resolved["algorithm"],
            "checks": metrics["admission"]["checks"],
            "suite": str(suite.resolve()),
        })
    finally:
        training_env.close()
        evaluation_env.close()
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    print(run(load_and_resolve(args.config), root=args.root, source_root=args.source_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
