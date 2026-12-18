"""Benchmark batched Hex transitions in PGX and standalone JAX."""

import argparse
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from pgx.hex import Hex

from benchmark_jax import pure_hex

BOARD_SIZE = 11


def _block(tree):
    return jax.tree_util.tree_map(lambda value: value.block_until_ready(), tree)


def _assert_same(pgx_state, pure_state):
    pgx_leaves = jax.tree_util.tree_leaves(pgx_state)
    pure_leaves = jax.tree_util.tree_leaves(pure_state)
    if len(pgx_leaves) != len(pure_leaves):
        raise AssertionError("PGX and pure JAX states have different tree structures")
    for index, (left, right) in enumerate(zip(pgx_leaves, pure_leaves)):
        if not np.array_equal(np.asarray(left), np.asarray(right)):
            raise AssertionError(f"PGX and pure JAX states differ at state leaf {index}")


def _reshape_batch(tree, batch_shape):
    return jax.tree_util.tree_map(
        lambda value: value.reshape(batch_shape + value.shape[1:]), tree
    )


def _prepare_benchmark_batch(
    pgx_env, pure_env, pgx_step, pure_jax_step, batch_shape, depth, key
):
    batch_size = int(np.prod(batch_shape))
    keys = jax.random.split(key, batch_size)
    pgx_states = _reshape_batch(jax.vmap(pgx_env.init)(keys), batch_shape)
    pure_states = _reshape_batch(jax.vmap(pure_env.init)(keys), batch_shape)
    _assert_same(pgx_states, pure_states)

    # Exercise a non-diagonal first move so the swap must transpose the stone.
    swap_pgx, swap_pure = pgx_states, pure_states
    first_move = jnp.full(batch_shape, 17, dtype=jnp.int32)
    swap_pgx, swap_pure = (
        pgx_step(swap_pgx, first_move),
        pure_jax_step(swap_pure, first_move),
    )
    _assert_same(swap_pgx, swap_pure)
    swap_action = jnp.full(batch_shape, BOARD_SIZE * BOARD_SIZE, dtype=jnp.int32)
    swap_pgx, swap_pure = (
        pgx_step(swap_pgx, swap_action),
        pure_jax_step(swap_pure, swap_action),
    )
    _assert_same(swap_pgx, swap_pure)

    # Illegal moves must produce the same penalty and terminal state too.
    illegal_pgx, illegal_pure = (
        pgx_step(pgx_states, swap_action),
        pure_jax_step(pure_states, swap_action),
    )
    _assert_same(illegal_pgx, illegal_pure)
    illegal_pgx = pgx_step(illegal_pgx, first_move)
    illegal_pure = pure_jax_step(illegal_pure, first_move)
    _assert_same(illegal_pgx, illegal_pure)
    occupied_pgx, occupied_pure = (
        pgx_step(pgx_states, first_move),
        pure_jax_step(pure_states, first_move),
    )
    occupied_pgx = pgx_step(occupied_pgx, first_move)
    occupied_pure = pure_jax_step(occupied_pure, first_move)
    _assert_same(occupied_pgx, occupied_pure)

    # Check the terminal and reward path with a vertical win for color zero.
    win_pgx, win_pure = pgx_states, pure_states
    center = BOARD_SIZE // 2
    for row in range(BOARD_SIZE):
        actions = [row * BOARD_SIZE + center]
        if row < BOARD_SIZE - 1:
            actions.append(row * BOARD_SIZE + BOARD_SIZE - 1)
        for action in actions:
            move = jnp.full(batch_shape, action, dtype=jnp.int32)
            win_pgx, win_pure = (
                pgx_step(win_pgx, move),
                pure_jax_step(win_pure, move),
            )
    _block((win_pgx, win_pure))
    _assert_same(win_pgx, win_pure)
    if not np.all(np.asarray(win_pgx.terminated)):
        raise AssertionError("the parity fixture did not reach its expected Hex win")

    # Check color one's horizontal win as well as color zero's vertical win.
    win_pgx, win_pure = pgx_states, pure_states
    center = BOARD_SIZE // 2
    for col in range(BOARD_SIZE):
        for action in (center * BOARD_SIZE + col, col):
            move = jnp.full(batch_shape, action, dtype=jnp.int32)
            win_pgx, win_pure = (
                pgx_step(win_pgx, move),
                pure_jax_step(win_pure, move),
            )
    _block((win_pgx, win_pure))
    _assert_same(win_pgx, win_pure)
    if not np.all(np.asarray(win_pgx.terminated)):
        raise AssertionError("the horizontal parity fixture did not reach its expected Hex win")

    action_keys = jax.random.split(jax.random.fold_in(key, 1), depth)
    for action_key in action_keys:
        scores = jax.random.uniform(
            action_key, (batch_size, BOARD_SIZE * BOARD_SIZE)
        ).reshape(batch_shape + (BOARD_SIZE * BOARD_SIZE,))
        actions = jnp.argmax(
            jnp.where(
                pgx_states.legal_action_mask[..., : BOARD_SIZE * BOARD_SIZE],
                scores,
                -1.0,
            ),
            axis=-1,
        )
        pgx_states = pgx_step(pgx_states, actions)
        pure_states = pure_jax_step(pure_states, actions)
        _assert_same(pgx_states, pure_states)
    _block((pgx_states, pure_states))
    _assert_same(pgx_states, pure_states)

    scores = jax.random.uniform(
        jax.random.fold_in(key, 2), (batch_size, BOARD_SIZE * BOARD_SIZE)
    ).reshape(batch_shape + (BOARD_SIZE * BOARD_SIZE,))
    actions = jnp.argmax(
        jnp.where(
            pgx_states.legal_action_mask[..., : BOARD_SIZE * BOARD_SIZE], scores, -1.0
        ),
        axis=-1,
    )
    return pgx_states, pure_states, actions


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", default="1,64,256,1024")
    parser.add_argument(
        "--pmap",
        action="store_true",
        help="shard each batch across all local GPU devices with jax.pmap",
    )
    parser.add_argument("--depth", type=int, default=12, help="actions used to reach sample states")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = _parse_args()
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    if any(value < 1 for value in batch_sizes):
        raise SystemExit("Batch sizes must be positive integers.")
    if args.depth < 1 or args.iterations < 1 or args.repeats < 1:
        raise SystemExit("Depth, iterations, and repeats must be positive integers.")

    if args.pmap:
        try:
            devices = jax.local_devices(backend="gpu")
        except RuntimeError as error:
            raise SystemExit(
                "--pmap requires JAX to have at least one local GPU device."
            ) from error
        if not devices:
            raise SystemExit("--pmap requires JAX to have at least one local GPU device.")
        device_count = len(devices)
        pgx_env = Hex(size=BOARD_SIZE)
        pgx_step = jax.pmap(jax.vmap(pgx_env.step), devices=devices)
        pure_env = pure_hex.Hex(size=BOARD_SIZE)
        pure_jax_step = jax.pmap(jax.vmap(pure_env.step), devices=devices)
        execution_mode = f"pmap over {device_count} local GPU(s): {devices}"
    else:
        device_count = 1
        pgx_env = Hex(size=BOARD_SIZE)
        pgx_step = jax.jit(jax.vmap(pgx_env.step))
        pure_env = pure_hex.Hex(size=BOARD_SIZE)
        pure_jax_step = jax.jit(jax.vmap(pure_env.step))
        execution_mode = f"single default device: {jax.devices()[0]}"

    print(
        f"backend: {jax.default_backend()} | execution: {execution_mode} "
        f"| visible devices: {jax.devices()}"
    )
    print(f"Board: {BOARD_SIZE}x{BOARD_SIZE} | reachable-state depth: {args.depth} moves")
    mapping = "pmap across local GPUs, then vmap" if args.pmap else "jit and vmap"
    print(f"Compared functions (both compiled with {mapping}):")
    print("  PGX:      pgx.hex.Hex.step")
    print("  pure JAX: benchmark_jax.pure_hex.Hex.step")
    print("Input: paired states initialized with the same random keys and given the same actions.")
    print(
        f"Timing: warm-up, then {args.iterations} batched calls per repeat; "
        f"median of {args.repeats} repeats."
    )
    print()
    print(
        f"{'batch req/actual':>16}  {'envs/device':>12}  "
        f"{'PGX env.step /s':>18}  {'pure env.step /s':>18}  {'pure / PGX':>12}"
    )

    base_key = jax.random.PRNGKey(args.seed)
    for batch_size in batch_sizes:
        per_device_batch = (batch_size + device_count - 1) // device_count
        actual_batch_size = per_device_batch * device_count
        batch_shape = (
            (device_count, per_device_batch) if args.pmap else (actual_batch_size,)
        )
        key = jax.random.fold_in(base_key, batch_size)
        pgx_states, pure_states, actions = _prepare_benchmark_batch(
            pgx_env,
            pure_env,
            pgx_step,
            pure_jax_step,
            batch_shape,
            args.depth,
            key,
        )
        _assert_same(pgx_step(pgx_states, actions), pure_jax_step(pure_states, actions))

        # Warm both compiled functions before gathering times.
        _block(pgx_step(pgx_states, actions))
        _block(pure_jax_step(pure_states, actions))
        variants = [
            ("PGX", pgx_step, pgx_states),
            ("pure", pure_jax_step, pure_states),
        ]
        durations = {"PGX": [], "pure": []}
        for repeat in range(args.repeats):
            order = variants if repeat % 2 == 0 else variants[::-1]
            for name, fn, states in order:
                start = time.perf_counter()
                for _ in range(args.iterations):
                    result = fn(states, actions)
                _block(result)
                durations[name].append(time.perf_counter() - start)
        elapsed = {name: statistics.median(times) for name, times in durations.items()}
        pgx_rate = actual_batch_size * args.iterations / elapsed["PGX"]
        pure_rate = actual_batch_size * args.iterations / elapsed["pure"]
        batch_label = f"{batch_size:,}/{actual_batch_size:,}"
        print(
            f"{batch_label:>16}  {per_device_batch:12,}  "
            f"{pgx_rate:16,.0f}  {pure_rate:18,.0f}  {pure_rate / pgx_rate:12.3f}x"
        )


if __name__ == "__main__":
    main()
