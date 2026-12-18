"""Benchmark Anakin and Stoix-style Sebulba PPO training on Hex."""

import argparse
import os
import statistics
import time

import jax
import numpy as np
from pgx.hex import Hex as PgxHex

from benchmark_jax import pure_hex
from benchmark_jax.ppo_hex import PPOConfig, make_anakin_trainer
from benchmark_jax.sebulba_hex import (
    JaxCpuActorEnv,
    SebulbaConfig,
    train_sebulba,
)
from benchmark_jax.rust_hex import RustHexEnv


def _block(tree):
    return jax.tree_util.tree_map(lambda value: value.block_until_ready(), tree)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("anakin", "sebulba"), default="anakin")
    parser.add_argument(
        "--backends",
        default="pgx,pure",
        help="comma-separated: pgx,pure,rust,envpool (EnvPool is Sebulba-only)",
    )
    parser.add_argument("--size", type=int, default=11)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--rollout-length", type=int, default=64)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--updates-per-chunk", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("gpu:0", "gpu:1", "cpu"), default="gpu:0")
    parser.add_argument("--actor-device", choices=("gpu:0", "gpu:1", "cpu"), default="gpu:0")
    parser.add_argument("--learner-device", choices=("gpu:0", "gpu:1", "cpu"), default="gpu:1")
    parser.add_argument("--num-actors", type=int, default=2)
    parser.add_argument("--envpool-threads", type=int, default=0)
    return parser.parse_args()


def _get_device(spec):
    if spec == "cpu":
        return jax.devices("cpu")[0]
    index = int(spec.split(":")[1])
    gpu_devices = jax.devices("gpu")
    if index >= len(gpu_devices):
        raise SystemExit(f"Requested {spec}, but only {len(gpu_devices)} GPU(s) are visible")
    return gpu_devices[index]


def _run_anakin(name, env, config, args, device):
    initialize, train_chunk, _, _ = make_anakin_trainer(env, config)
    key = jax.random.PRNGKey(args.seed)
    with jax.default_device(device):
        carry = initialize(key)
        # Compile and warm the complete rollout plus PPO update chunk.
        carry, _ = train_chunk(carry)
        _block(carry)

        durations = []
        last_metrics = None
        for _ in range(args.repeats):
            start = time.perf_counter()
            carry, last_metrics = train_chunk(carry)
            _block((carry, last_metrics))
            durations.append(time.perf_counter() - start)

    median_seconds = statistics.median(durations)
    steps_per_chunk = (
        config.num_envs * config.rollout_length * config.updates_per_chunk
    )
    steps_per_second = steps_per_chunk / median_seconds
    metrics = {key: float(np.asarray(value)) for key, value in last_metrics.items()}
    print(
        f"{name:>8}  {steps_per_second:14,.0f}  "
        f"{median_seconds:10.4f}  {metrics['loss']:10.4f}  "
        f"{metrics['win_rate']:8.3f}"
    )


def main():
    args = _parse_args()
    if args.envpool_threads < 0:
        raise SystemExit("--envpool-threads must be zero (automatic) or positive")
    names = [name.strip() for name in args.backends.split(",") if name.strip()]
    if not names or any(
        name not in {"pgx", "pure", "rust", "envpool"} for name in names
    ):
        raise SystemExit(
            "--backends must be a comma-separated subset of pgx,pure,rust,envpool"
        )
    config = PPOConfig(
        num_envs=args.num_envs,
        rollout_length=args.rollout_length,
        update_epochs=args.update_epochs,
        num_minibatches=args.minibatches,
        hidden_size=args.hidden_size,
        updates_per_chunk=args.updates_per_chunk,
    )
    print(f"backend: {jax.default_backend()}")
    print(
        f"Hex {args.size}x{args.size} | envs: {config.num_envs} | "
        f"rollout: {config.rollout_length} | PPO updates/chunk: {config.updates_per_chunk}"
    )
    for name in names:
        if name in {"rust", "envpool"} and args.size != 11:
            raise SystemExit(f"the {name} backend currently supports only 11x11 Hex")
        if name == "envpool" and args.architecture == "anakin":
            raise SystemExit("EnvPool is a CPU actor backend for Sebulba")
        env = (
            pure_hex.Hex(size=args.size)
            if name == "pure"
            else PgxHex(size=args.size)
        )
        if args.architecture == "anakin":
            if name == "rust":
                raise SystemExit(
                    "Rust is a CPU actor backend for Sebulba; Anakin requires a JAX environment"
                )
            device = _get_device(args.device)
            print(f"Anakin PPO: JIT rollout scan + JIT PPO optimizer scan | device: {device}")
            print(
                f"{'env':>8}  {'transitions/s':>14}  {'seconds/chunk':>10}  "
                f"{'loss':>10}  {'win rate':>8}"
            )
            _run_anakin(name, env, config, args, device)
        else:
            actor_device = _get_device(args.actor_device)
            learner_device = _get_device(args.learner_device)
            actor_env_factory = None
            if name == "rust":
                actor_env = RustHexEnv(size=args.size)
            elif name == "envpool":
                from benchmark_jax.envpool_hex import EnvPoolHexActorEnv

                actor_env = None
                envpool_threads = args.envpool_threads or max(
                    1, (os.cpu_count() or 1) // max(1, args.num_actors)
                )

                def actor_env_factory(count, actor_id, actor_seed):
                    del actor_id
                    return EnvPoolHexActorEnv(
                        count, actor_seed, num_threads=envpool_threads
                    )
            else:
                actor_env = JaxCpuActorEnv(env)
            print(
                "Stoix Sebulba PPO: per-actor rollout/parameter queues, "
                "CPU environments, JAX actor inference, separate learner | "
                f"env: {name} | actors: {args.num_actors} | "
                f"actor: {actor_device} | learner: {learner_device}"
            )
            result = train_sebulba(
                env,
                config,
                SebulbaConfig(num_actors=args.num_actors),
                seed=args.seed,
                actor_device=actor_device,
                learner_device=learner_device,
                updates=config.updates_per_chunk * args.repeats,
                actor_env=actor_env,
                actor_env_factory=actor_env_factory,
            )
            metrics = result["metrics"]
            print(
                f"{name:>8}  {result['trained_steps_per_second']:14,.0f}  "
                f"{result['elapsed_seconds']:10.4f}  {metrics['loss']:10.4f}  "
                f"{metrics['win_rate']:8.3f}"
            )
            print(
                f"generated {result['generated_steps_per_second']:,.0f} transitions/s; "
                f"mean actor rollout {result['mean_actor_rollout_seconds']:.4f}s; "
                f"median update cycle {result['median_update_cycle_seconds']:.4f}s; "
                f"mean policy staleness {result['mean_policy_staleness']:.2f} updates"
            )


if __name__ == "__main__":
    main()
