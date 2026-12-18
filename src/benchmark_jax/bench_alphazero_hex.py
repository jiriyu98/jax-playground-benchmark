"""Benchmark Hex AlphaZero search and self-play with Anakin and Sebulba."""

import argparse
from dataclasses import replace

import jax
import numpy as np

from benchmark_jax import pure_hex
from benchmark_jax.alphazero_hex import (
    AlphaZeroConfig,
    benchmark_alphazero_search,
    train_anakin_alphazero,
    train_sebulba_alphazero,
)
from benchmark_jax.rust_hex import RustMctxHexEnv


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("anakin", "sebulba"), default="anakin")
    parser.add_argument("--phase", choices=("pipeline", "search"), default="pipeline")
    parser.add_argument("--search-backend", choices=("jax", "warp"), default="jax")
    parser.add_argument("--env-backend", choices=("pure", "rust", "both"), default="pure")
    parser.add_argument("--size", type=int, default=11)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument(
        "--batch-sizes",
        default=None,
        help="comma-separated search-only batch sweep, e.g. 64,128,256,512,1024",
    )
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--search-depth", type=int, default=32)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--root-depth", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rust-backend",
        choices=("serial", "rayon"),
        default="rayon",
        help="serial Rust FFI loop or Rayon thread-pool batch stepping",
    )
    parser.add_argument(
        "--rust-threads",
        type=int,
        default=0,
        help="Rust Rayon workers for --env-backend rust/both; zero uses available CPUs",
    )
    parser.add_argument("--device", choices=("gpu:0", "gpu:1", "cpu"), default="gpu:0")
    parser.add_argument("--actor-device", choices=("gpu:0", "gpu:1", "cpu"), default="cpu")
    parser.add_argument("--learner-device", choices=("gpu:0", "gpu:1", "cpu"), default="gpu:1")
    parser.add_argument("--num-actors", type=int, default=2)
    parser.add_argument("--queue-capacity", type=int, default=1)
    parser.add_argument("--synchronous", action="store_true")
    return parser.parse_args()


def _get_device(spec):
    if spec == "cpu":
        return jax.devices("cpu")[0]
    index = int(spec.split(":")[1])
    devices = jax.devices("gpu")
    if index >= len(devices):
        raise SystemExit(f"Requested {spec}, but only {len(devices)} GPU(s) are visible")
    return devices[index]


def main():
    args = _parse_args()
    if args.size < 2:
        raise SystemExit("--size must be at least 2")
    if args.num_envs < 1 or args.iterations < 1 or args.repeats < 1:
        raise SystemExit("--num-envs, --iterations, and --repeats must be positive")
    if args.root_depth < 0:
        raise SystemExit("--root-depth must be non-negative")
    if args.rust_threads < 0:
        raise SystemExit("--rust-threads must be zero (automatic) or positive")
    batch_sizes = (
        [int(value) for value in args.batch_sizes.split(",")]
        if args.batch_sizes
        else [args.num_envs]
    )
    if any(batch_size < 1 for batch_size in batch_sizes):
        raise SystemExit("--batch-sizes must contain positive integers")
    if args.batch_sizes and args.phase != "search":
        raise SystemExit("--batch-sizes is available only in the search-only phase")
    if args.phase == "search" and args.architecture != "anakin":
        raise SystemExit("the search-only phase uses the Anakin Mctx path")
    if args.architecture == "sebulba" and args.num_envs % args.num_actors:
        raise SystemExit("--num-envs must be divisible by --num-actors")
    if args.env_backend in ("rust", "both"):
        if args.architecture != "anakin":
            raise SystemExit("the Rust Mctx environment backend currently requires Anakin")
        if args.device != "cpu":
            raise SystemExit("the Rust Mctx environment backend currently requires --device cpu")
        if args.search_backend != "jax":
            raise SystemExit(
                "the Rust Mctx environment backend currently requires "
                "--search-backend jax"
            )
        if args.size != 11:
            raise SystemExit("the Rust Mctx environment backend currently supports only 11x11 Hex")
    if args.env_backend == "both" and args.phase != "search":
        raise SystemExit("--env-backend both is currently available in the search-only phase")

    config = AlphaZeroConfig(
        num_envs=args.num_envs,
        num_simulations=args.simulations,
        search_depth=args.search_depth,
        update_epochs=args.update_epochs,
        num_minibatches=args.minibatches,
        hidden_size=args.hidden_size,
        search_backend=args.search_backend,
    )
    if args.phase == "search":
        device = _get_device(args.device)
        backends = ("pure", "rust") if args.env_backend == "both" else (args.env_backend,)
        print(
            f"Mctx search-only | {','.join(name.upper() for name in backends)} Hex | "
            f"Hex {args.size}x{args.size} | "
            f"environments: {','.join(str(value) for value in batch_sizes)} | simulations/search: "
            f"{config.num_simulations} | depth: {config.search_depth} | "
            f"root depth: {args.root_depth} | repeats: {args.repeats} | device: {device}"
        )
        for batch_size in batch_sizes:
            case_config = replace(config, num_envs=batch_size)
            results = {}
            for backend in backends:
                env = (
                    RustMctxHexEnv(
                        size=args.size,
                        threads=args.rust_threads,
                        backend=args.rust_backend,
                    )
                    if backend == "rust"
                    else pure_hex.Hex(size=args.size)
                )
                if backend == "rust":
                    if args.rust_backend == "rayon":
                        print(f"Rust Rayon threads: {env.num_threads}")
                    else:
                        print("Rust backend: serial FFI loop")
                results[backend] = benchmark_alphazero_search(
                    env,
                    case_config,
                    seed=args.seed,
                    device=device,
                    root_depth=args.root_depth,
                    repeats=args.repeats,
                )
                result = results[backend]
                print(
                    f"batch {batch_size:>4} | {backend:>4} | search batch: "
                    f"{result['seconds_per_search_batch'] * 1000:.3f} ms | "
                    f"searches/s: {result['searches_per_second']:,.0f} | "
                    f"MCTS slots/s: {result['simulation_slots_per_second']:,.0f}"
                )
            if args.env_backend == "both":
                pure_result, rust_result = results["pure"], results["rust"]
                if not np.array_equal(pure_result["actions"], rust_result["actions"]):
                    raise RuntimeError(
                        "Pure JAX and Rust Hex produced different Mctx actions "
                        f"at batch {batch_size}"
                    )
                if not np.allclose(
                    pure_result["action_weights"],
                    rust_result["action_weights"],
                    rtol=1e-6,
                    atol=1e-6,
                ):
                    raise RuntimeError(
                        "Pure JAX and Rust Hex produced different Mctx policies "
                        f"at batch {batch_size}"
                    )
                speedup = (
                    rust_result["simulation_slots_per_second"]
                    / pure_result["simulation_slots_per_second"]
                )
                print(
                    f"batch {batch_size:>4} | Mctx policy parity: passed | "
                    f"Rust / pure rate: {speedup:.3f}x"
                )
        return

    env = (
        RustMctxHexEnv(
            size=args.size,
            threads=args.rust_threads,
            backend=args.rust_backend,
        )
        if args.env_backend == "rust"
        else pure_hex.Hex(size=args.size)
    )
    print(
        f"AlphaZero with {args.search_backend.upper()} PUCT tree search and "
        f"{args.env_backend.upper()} Hex environment | "
        f"Hex {args.size}x{args.size} | "
        f"environments: {config.num_envs} | MCTS simulations/position: "
        f"{config.num_simulations} | search depth: {config.search_depth} | "
        f"self-play batches: {args.iterations}"
    )
    if args.architecture == "anakin":
        device = _get_device(args.device)
        print(
            f"Anakin: batched {args.env_backend.upper()} Hex/model + {args.search_backend.upper()} "
            f"MCTS + learner on {device}"
        )
        result = train_anakin_alphazero(
            env,
            config,
            seed=args.seed,
            device=device,
            iterations=args.iterations,
        )
    else:
        actor_device = _get_device(args.actor_device)
        learner_device = _get_device(args.learner_device)
        print(
            f"Sebulba: per-actor {args.search_backend.upper()} self-play "
            "queues + separate learner | "
            f"actors: {args.num_actors} | actor: {actor_device} | "
            f"learner: {learner_device} | async policy reuse: "
            f"{not args.synchronous}"
        )
        result = train_sebulba_alphazero(
            env,
            config,
            seed=args.seed,
            actor_device=actor_device,
            learner_device=learner_device,
            num_actors=args.num_actors,
            iterations=args.iterations,
            queue_capacity=args.queue_capacity,
            synchronous=args.synchronous,
        )

    metrics = result["metrics"]
    print(
        f"elapsed: {result['elapsed_seconds']:.4f}s | "
        "Hex env steps/s (trained/generated): "
        f"{result['trained_positions_per_second']:,.0f}/"
        f"{result['generated_positions_per_second']:,.0f} | "
        "MCTS simulation slots/s (trained/generated): "
        f"{result['trained_search_simulations_per_second']:,.0f}/"
        f"{result['search_simulations_per_second']:,.0f}"
    )
    print(
        f"Hex env steps (trained/generated): {result['trained_positions']:,}/"
        f"{result['generated_positions']:,} | "
        "MCTS simulation slots (trained/generated): "
        f"{result['trained_search_simulations']:,}/"
        f"{result['search_simulations']:,}"
    )
    timing_name = (
        "mean actor game batch"
        if args.architecture == "sebulba"
        else "mean self-play/update iteration"
    )
    print(
        f"{timing_name}: {result['mean_actor_rollout_seconds']:.4f}s | "
        f"mean policy staleness: {result['mean_policy_staleness']:.2f} updates | "
        f"policy loss: {metrics['policy_loss']:.4f} | "
        f"value loss: {metrics['value_loss']:.4f}"
    )
    if args.architecture == "anakin":
        print(
            "MCTS simulation slots/s during self-play (learner excluded): "
            f"{result['self_play_search_simulations_per_second']:,.0f} | "
            f"self-play: {result['self_play_elapsed_seconds']:.4f}s | "
            f"learner: {result['learner_elapsed_seconds']:.4f}s"
        )


if __name__ == "__main__":
    main()
