"""Mctx AlphaZero self-play and learner benchmarks for JAX Hex."""

from __future__ import annotations

import queue
import statistics
import threading
import time
from dataclasses import dataclass
from typing import Callable, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import mctx
import numpy as np
import optax
from flax.training.train_state import TrainState

from benchmark_jax.sebulba_hex import OnPolicyPipeline, ParameterServer, ThreadLifetime


@dataclass(frozen=True)
class AlphaZeroConfig:
    num_envs: int = 32
    num_simulations: int = 32
    search_depth: int = 32
    update_epochs: int = 2
    num_minibatches: int = 4
    hidden_size: int = 128
    learning_rate: float = 2.5e-4
    value_coefficient: float = 1.0
    max_grad_norm: float = 0.5
    search_backend: str = "jax"


class AlphaZeroNetwork(nn.Module):
    """Policy/value MLP with a bounded value for zero-sum tree search."""

    action_dim: int
    hidden_size: int

    @nn.compact
    def __call__(self, observations: jax.Array):
        x = observations.reshape((observations.shape[0], -1)).astype(jnp.float32)
        x = nn.tanh(nn.Dense(self.hidden_size)(x))
        x = nn.tanh(nn.Dense(self.hidden_size)(x))
        logits = nn.Dense(
            self.action_dim,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.zeros_init(),
            name="policy",
        )(x)
        value = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.zeros_init(),
            name="value",
        )(x)
        return logits, jnp.tanh(value[..., 0])


class SelfPlayBatch(NamedTuple):
    observations: jax.Array
    legal_action_mask: jax.Array
    policy_targets: jax.Array
    value_targets: jax.Array
    valid: jax.Array


class SelfPlayResult(NamedTuple):
    batch: SelfPlayBatch
    search_simulations: jax.Array
    completed_games: jax.Array


class AlphaZeroMinibatch(NamedTuple):
    observations: jax.Array
    legal_action_mask: jax.Array
    policy_targets: jax.Array
    value_targets: jax.Array
    sample_mask: jax.Array


class ActorSelfPlay(NamedTuple):
    policy_version: int
    result: SelfPlayResult
    elapsed_seconds: float


def _block(tree):
    return jax.tree_util.tree_map(lambda value: value.block_until_ready(), tree)


def make_alphazero_functions(env, config: AlphaZeroConfig, batch_size: int):
    """Create compiled self-play and AlphaZero learner update functions.

    Mctx's PUCT tree search uses a negative discount between Hex turns. This
    changes the value perspective at each alternating move and makes its
    backups zero-sum. A terminal reward is expressed from the acting player's
    perspective and has zero discount.
    """
    if batch_size < 1 or config.num_simulations < 1 or config.search_depth < 1:
        raise ValueError("batch size, simulations, and search depth must be positive")
    if config.update_epochs < 1 or config.num_minibatches < 1:
        raise ValueError("update epochs and minibatches must be positive")
    if config.search_backend not in ("jax", "warp"):
        raise ValueError("search_backend must be 'jax' or 'warp'")

    num_actions = env.num_actions
    max_game_steps = env.size * env.size + 1  # includes the optional pie swap
    search_depth = min(config.search_depth, max_game_steps)
    model = AlphaZeroNetwork(num_actions, config.hidden_size)
    warp_policy = None
    if config.search_backend == "warp":
        try:
            from benchmark_jax.warp_mcts_hex import make_warp_muzero_policy
        except ImportError as exc:
            raise ImportError(
                "The Warp search backend requires Warp. Install it with "
                "`uv sync --extra warp`."
            ) from exc
        warp_policy = make_warp_muzero_policy(
            batch_size=batch_size,
            num_simulations=config.num_simulations,
            max_depth=search_depth,
        )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(config.learning_rate, eps=1e-5),
    )
    batched_env = hasattr(env, "init_batch") and hasattr(env, "step_batch_jax")
    if batched_env:
        reset_envs = env.init_batch
        step_envs = env.step_batch_jax
    else:
        reset_envs = jax.vmap(env.init)
        step_envs = jax.vmap(env.step)
    safe_terminal_mask = jnp.zeros((batch_size, num_actions), dtype=jnp.bool_).at[:, 0].set(True)

    def apply_model(params, observations):
        return model.apply({"params": params}, observations)

    def run_search(params, key, env_states, observations, legal_mask):
        key, search_key = jax.random.split(key)
        logits, values = apply_model(params, observations)
        logits = jnp.where(legal_mask, logits, -1e9)
        root = mctx.RootFnOutput(
            prior_logits=logits,
            value=values,
            embedding=env_states,
        )

        def recurrent_fn(network_params, rng_key, actions, states):
            del rng_key
            was_active = ~(states.terminated | states.truncated)
            acting_players = states.current_player
            next_states = step_envs(states, actions)
            next_done = next_states.terminated | next_states.truncated
            player_rewards = jnp.take_along_axis(
                next_states.rewards, acting_players[:, None], axis=1
            )[:, 0]
            rewards = jnp.where(was_active & next_done, player_rewards, 0.0)
            discounts = jnp.where(was_active & ~next_done, -1.0, 0.0)
            next_observations = next_states.observation.reshape(
                (batch_size, -1)
            ).astype(jnp.float32)
            next_legal = jnp.where(
                next_done[:, None], safe_terminal_mask,
                next_states.legal_action_mask,
            )
            next_logits, next_values = apply_model(
                network_params, next_observations
            )
            next_logits = jnp.where(next_legal, next_logits, -1e9)
            next_values = jnp.where(next_done, 0.0, next_values)
            recurrent_output = mctx.RecurrentFnOutput(
                reward=rewards,
                discount=discounts,
                prior_logits=next_logits,
                value=next_values,
            )
            return recurrent_output, next_states

        if warp_policy is None:
            policy_output = mctx.muzero_policy(
                params=params,
                rng_key=search_key,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=config.num_simulations,
                invalid_actions=~legal_mask,
                max_depth=search_depth,
                temperature=1.0,
                dirichlet_fraction=0.25,
                dirichlet_alpha=0.3,
            )
            action = policy_output.action
            action_weights = policy_output.action_weights
        else:
            action, action_weights = warp_policy(
                params,
                search_key,
                root,
                recurrent_fn,
                ~legal_mask,
            )
        return key, action, action_weights

    @jax.jit
    def search(params, key, env_states):
        active = ~(env_states.terminated | env_states.truncated)
        observations = env_states.observation.reshape((batch_size, -1)).astype(
            jnp.float32
        )
        legal_mask = jnp.where(
            active[:, None], env_states.legal_action_mask, safe_terminal_mask
        )
        return run_search(params, key, env_states, observations, legal_mask)

    @jax.jit
    def self_play(params, key):
        key, reset_key = jax.random.split(key)
        env_keys = jax.random.split(reset_key, batch_size)
        env_states = reset_envs(env_keys)
        winners = jnp.full((batch_size,), -1, dtype=jnp.int32)

        def play_step(carry, _):
            env_states, key, winners, search_rounds = carry
            active = ~(env_states.terminated | env_states.truncated)
            observations = env_states.observation.reshape((batch_size, -1)).astype(
                jnp.float32
            )
            legal_mask = jnp.where(
                active[:, None], env_states.legal_action_mask, safe_terminal_mask
            )
            players = env_states.current_player

            def skip_search(operand):
                _, key, _, _, _ = operand
                return (
                    key,
                    jnp.zeros((batch_size,), dtype=jnp.int32),
                    jnp.zeros((batch_size, num_actions), dtype=jnp.float32),
                )

            search_operand = (params, key, env_states, observations, legal_mask)
            key, proposed_actions, policy_targets = jax.lax.cond(
                jnp.any(active),
                lambda operand: run_search(*operand),
                skip_search,
                search_operand,
            )
            actions = jnp.where(active, proposed_actions, 0)
            next_states = step_envs(env_states, actions)
            newly_finished = active & (
                next_states.terminated | next_states.truncated
            )
            terminal_winner = jnp.argmax(next_states.rewards, axis=1).astype(
                jnp.int32
            )
            winners = jnp.where(newly_finished, terminal_winner, winners)
            transition = (
                observations,
                legal_mask,
                policy_targets,
                players,
                active,
            )
            return (
                next_states,
                key,
                winners,
                search_rounds + jnp.any(active).astype(jnp.int32),
            ), transition

        (env_states, key, winners, search_rounds), trajectory = jax.lax.scan(
            play_step,
            (env_states, key, winners, jnp.int32(0)),
            None,
            length=max_game_steps,
        )
        observations, legal_masks, policy_targets, players, valid = trajectory
        value_targets = jnp.where(players == winners[None, :], 1.0, -1.0)
        batch = SelfPlayBatch(
            observations=observations,
            legal_action_mask=legal_masks,
            policy_targets=policy_targets,
            value_targets=value_targets.astype(jnp.float32),
            valid=valid,
        )
        result = SelfPlayResult(
            batch=batch,
            search_simulations=search_rounds * batch_size * config.num_simulations,
            completed_games=jnp.sum(winners >= 0),
        )
        return result, key

    @jax.jit
    def initialize(key):
        key, env_key, model_key = jax.random.split(key, 3)
        if batched_env:
            example_keys = jax.random.split(env_key, batch_size)
            example_state = reset_envs(example_keys)
            example_observation = example_state.observation[:1].reshape((1, -1))
        else:
            example_state = env.init(env_key)
            example_observation = example_state.observation.reshape((1, -1))
        example_observation = example_observation.astype(jnp.float32)
        params = model.init(model_key, example_observation)["params"]
        learner = TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)
        return learner, key

    def loss_fn(params, minibatch: AlphaZeroMinibatch):
        logits, values = apply_model(params, minibatch.observations)
        logits = jnp.where(minibatch.legal_action_mask, logits, -1e9)
        log_probs = jax.nn.log_softmax(logits)
        probabilities = jax.nn.softmax(logits)
        policy_loss = -jnp.sum(minibatch.policy_targets * log_probs, axis=1)
        value_loss = jnp.square(values - minibatch.value_targets)
        entropy = -jnp.sum(probabilities * log_probs, axis=1)
        weights = minibatch.sample_mask.astype(jnp.float32)
        denominator = jnp.maximum(jnp.sum(weights), 1.0)
        policy_loss = jnp.sum(policy_loss * weights) / denominator
        value_loss = jnp.sum(value_loss * weights) / denominator
        entropy = jnp.sum(entropy * weights) / denominator
        total = policy_loss + config.value_coefficient * value_loss
        return total, {
            "loss": total,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
        }

    @jax.jit
    def optimize(learner, key, data: SelfPlayBatch):
        flat_size = data.observations.shape[0] * data.observations.shape[1]
        if flat_size % config.num_minibatches:
            raise ValueError(
                "training positions must divide evenly into minibatches"
            )
        minibatch_size = flat_size // config.num_minibatches
        flat_observations = data.observations.reshape((flat_size, -1))
        flat_legal = data.legal_action_mask.reshape((flat_size, num_actions))
        flat_policies = data.policy_targets.reshape((flat_size, num_actions))
        flat_values = data.value_targets.reshape((flat_size,))
        flat_valid = data.valid.reshape((flat_size,))
        valid_count = jnp.sum(flat_valid.astype(jnp.int32))
        packed_indices = jnp.nonzero(flat_valid, size=flat_size, fill_value=0)[0]
        packed_mask = jnp.arange(flat_size) < valid_count
        packed = (
            flat_observations[packed_indices],
            flat_legal[packed_indices],
            flat_policies[packed_indices],
            flat_values[packed_indices],
        )

        def epoch_step(carry, _):
            learner, key = carry
            key, permutation_key = jax.random.split(key)
            permutation = jax.random.permutation(permutation_key, flat_size)
            indices = permutation
            sample_mask = packed_mask[permutation]
            minibatches = tuple(
                values[indices].reshape(
                    (config.num_minibatches, minibatch_size) + values.shape[1:]
                )
                for values in packed
            )
            minibatch_masks = sample_mask.reshape(
                (config.num_minibatches, minibatch_size)
            )
            scanned_minibatches = AlphaZeroMinibatch(
                *minibatches,
                minibatch_masks,
            )

            def minibatch_step(learner, minibatch):
                (_, metrics), gradients = jax.value_and_grad(
                    loss_fn, has_aux=True
                )(learner.params, minibatch)
                return learner.apply_gradients(grads=gradients), metrics

            learner, metrics = jax.lax.scan(
                minibatch_step, learner, scanned_minibatches
            )
            return (learner, key), metrics

        (learner, key), metrics = jax.lax.scan(
            epoch_step,
            (learner, key),
            None,
            length=config.update_epochs,
        )
        metrics = jax.tree_util.tree_map(lambda values: values.mean(), metrics)
        metrics = {
            **metrics,
            "training_positions": valid_count,
        }
        return (learner, key), metrics

    return initialize, self_play, optimize, model, search


def _host_batch(batch: SelfPlayBatch) -> SelfPlayBatch:
    return SelfPlayBatch(*(np.asarray(value) for value in batch))


def _merge_batches(batches: list[SelfPlayBatch]) -> SelfPlayBatch:
    return SelfPlayBatch(
        *[
            np.concatenate([getattr(batch, field) for batch in batches], axis=1)
            for field in SelfPlayBatch._fields
        ]
    )


def train_anakin_alphazero(
    env,
    config: AlphaZeroConfig,
    *,
    seed: int,
    device: jax.Device,
    iterations: int,
):
    """Run compiled, batched Mctx self-play and AlphaZero updates on one device."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    initialize, self_play, optimize, _, _ = make_alphazero_functions(
        env, config, config.num_envs
    )
    initial_key = jax.random.PRNGKey(seed)
    with jax.default_device(device):
        learner, learner_key = initialize(initial_key)
        _block(learner.params)
        warmup_result, warmup_key = self_play(learner.params, learner_key)
        _block((warmup_result, warmup_key))
        (_, _), warmup_metrics = optimize(
            learner, warmup_key, warmup_result.batch
        )
        _block(warmup_metrics)
        learner, learner_key = initialize(initial_key)
        _block(learner.params)

        generated_positions = 0
        generated_simulations = 0
        self_play_elapsed = 0.0
        learner_elapsed = 0.0
        last_metrics = None
        started = time.perf_counter()
        for _ in range(iterations):
            phase_started = time.perf_counter()
            result, learner_key = self_play(learner.params, learner_key)
            _block((result, learner_key))
            self_play_elapsed += time.perf_counter() - phase_started
            if int(np.asarray(result.completed_games)) != config.num_envs:
                raise RuntimeError("Hex self-play failed to finish every game")
            phase_started = time.perf_counter()
            (learner, learner_key), last_metrics = optimize(
                learner, learner_key, result.batch
            )
            _block((learner.params, last_metrics))
            learner_elapsed += time.perf_counter() - phase_started
            generated_positions += int(np.asarray(jnp.sum(result.batch.valid)))
            generated_simulations += int(np.asarray(result.search_simulations))
        elapsed = time.perf_counter() - started

    metrics = {name: float(np.asarray(value)) for name, value in last_metrics.items()}
    return {
        "elapsed_seconds": elapsed,
        "self_play_elapsed_seconds": self_play_elapsed,
        "learner_elapsed_seconds": learner_elapsed,
        "generated_positions": generated_positions,
        "trained_positions": generated_positions,
        "search_simulations": generated_simulations,
        "trained_search_simulations": generated_simulations,
        "generated_positions_per_second": generated_positions / elapsed,
        "trained_positions_per_second": generated_positions / elapsed,
        "search_simulations_per_second": generated_simulations / elapsed,
        "self_play_search_simulations_per_second": generated_simulations
        / self_play_elapsed,
        "trained_search_simulations_per_second": generated_simulations / elapsed,
        "mean_policy_staleness": 0.0,
        "mean_actor_rollout_seconds": elapsed / iterations,
        "metrics": metrics,
    }


def benchmark_alphazero_search(
    env,
    config: AlphaZeroConfig,
    *,
    seed: int,
    device: jax.Device,
    root_depth: int,
    repeats: int,
):
    """Measure only warmed Mctx searches over a fixed batch of reachable roots."""
    if root_depth < 0 or repeats < 1:
        raise ValueError("root depth must be non-negative and repeats must be positive")
    initialize, _, _, _, search = make_alphazero_functions(
        env, config, config.num_envs
    )
    base_key = jax.random.PRNGKey(seed)
    with jax.default_device(device):
        learner, key = initialize(base_key)
        _block(learner.params)

        root_key = jax.random.fold_in(base_key, 1)
        env_keys = jax.random.split(root_key, config.num_envs)
        if hasattr(env, "init_batch"):
            roots = env.init_batch(env_keys)
            step_envs = jax.jit(env.step_batch_jax)
        else:
            roots = jax.jit(jax.vmap(env.init))(env_keys)
            step_envs = jax.jit(jax.vmap(env.step))
        _block(roots)

        for move in range(root_depth):
            action_key = jax.random.fold_in(root_key, move + 1)
            scores = jax.random.uniform(
                action_key, (config.num_envs, env.size * env.size)
            )
            actions = jnp.argmax(
                jnp.where(roots.legal_action_mask[:, : env.size * env.size], scores, -1.0),
                axis=1,
            )
            roots = step_envs(roots, actions)
        _block(roots)
        if bool(np.asarray(jnp.any(roots.terminated | roots.truncated))):
            raise RuntimeError("the search root trajectory reached a terminal game")

        # Compile and warm Mctx before timing; learner updates are not run here.
        key, action, action_weights = search(learner.params, key, roots)
        _block((action, action_weights, key))
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            key, action, action_weights = search(learner.params, key, roots)
            _block((action, action_weights, key))
            durations.append(time.perf_counter() - start)

    elapsed = statistics.median(durations)
    search_calls = config.num_envs
    simulation_slots = search_calls * config.num_simulations
    return {
        "elapsed_seconds": elapsed,
        "repeats": repeats,
        "searches": search_calls,
        "simulation_slots": simulation_slots,
        "searches_per_second": search_calls / elapsed,
        "simulation_slots_per_second": simulation_slots / elapsed,
        "seconds_per_search_batch": elapsed,
        "actions": np.asarray(action),
        "action_weights": np.asarray(action_weights),
    }


def train_sebulba_alphazero(
    env,
    config: AlphaZeroConfig,
    *,
    seed: int,
    actor_device: jax.Device,
    learner_device: jax.Device,
    num_actors: int,
    iterations: int,
    queue_capacity: int = 1,
    synchronous: bool = False,
):
    """Run async Sebulba-style actors with an Mctx AlphaZero learner."""
    if iterations < 1 or num_actors < 1:
        raise ValueError("iterations and num_actors must be positive")
    if config.num_envs % num_actors:
        raise ValueError("num_envs must be divisible by num_actors")
    if queue_capacity < 1:
        raise ValueError("queue_capacity must be positive")

    envs_per_actor = config.num_envs // num_actors
    initialize, _, optimize, _, _ = make_alphazero_functions(
        env, config, config.num_envs
    )
    _, self_play, _, _, _ = make_alphazero_functions(env, config, envs_per_actor)
    initial_key = jax.random.PRNGKey(seed)
    with jax.default_device(learner_device):
        learner, learner_key = initialize(initial_key)
        _block(learner.params)

    # Compile both actor search and learner update before starting the timer.
    initial_actor_params = jax.device_put(learner.params, actor_device)
    warmup_batches = []
    with jax.default_device(actor_device):
        for actor_id in range(num_actors):
            actor_key = jax.random.PRNGKey(seed + 1000 + actor_id)
            warmup_result, actor_key = self_play(initial_actor_params, actor_key)
            _block((warmup_result, actor_key))
            if int(np.asarray(warmup_result.completed_games)) != envs_per_actor:
                raise RuntimeError("Hex actor self-play failed to finish every game")
            warmup_batches.append(_host_batch(warmup_result.batch))
    warmup_batch = _merge_batches(warmup_batches)
    with jax.default_device(learner_device):
        warmup_batch = jax.tree_util.tree_map(
            lambda value: jax.device_put(value, learner_device), warmup_batch
        )
        (_, _), warmup_metrics = optimize(learner, learner_key, warmup_batch)
        _block(warmup_metrics)
        learner, learner_key = initialize(initial_key)
        _block(learner.params)

    rollout_pipeline = OnPolicyPipeline(num_actors, queue_capacity)
    parameter_server = ParameterServer(num_actors, actor_device)
    parameter_server.distribute_params(learner.params)
    stop_event = threading.Event()
    error_queue: queue.Queue = queue.Queue()
    generated_lock = threading.Lock()
    generated_positions = 0
    generated_simulations = 0
    lifetimes = [ThreadLifetime(actor_id) for actor_id in range(num_actors)]

    def actor_loop(actor_id: int):
        nonlocal generated_positions, generated_simulations
        lifetime = lifetimes[actor_id]
        actor_key = jax.device_put(
            jax.random.PRNGKey(seed + 2000 + actor_id), actor_device
        )
        num_rollouts = 0
        policy_version = -1
        actor_params = None
        try:
            while not stop_event.is_set() and not lifetime.should_stop():
                # Match Stoix Sebulba's one-rollout async policy reuse: it lets
                # actors start the next game batch while the learner updates.
                if num_rollouts != 1 or synchronous:
                    snapshot = parameter_server.get_params(actor_id)
                    if snapshot is None:
                        break
                    policy_version, actor_params = snapshot

                rollout_started = time.perf_counter()
                result, actor_key = self_play(actor_params, actor_key)
                _block((result, actor_key))
                if int(np.asarray(result.completed_games)) != envs_per_actor:
                    raise RuntimeError("Hex actor self-play failed to finish every game")
                batch = _host_batch(result.batch)
                rollout = ActorSelfPlay(
                    policy_version,
                    result._replace(batch=batch),
                    time.perf_counter() - rollout_started,
                )
                if not rollout_pipeline.send_rollout(actor_id, rollout, lifetime):
                    break
                with generated_lock:
                    generated_positions += int(np.asarray(result.batch.valid).sum())
                    generated_simulations += int(np.asarray(result.search_simulations))
                num_rollouts += 1
                if num_rollouts >= iterations:
                    break
        except BaseException as exc:
            error_queue.put(exc)

    actors = [
        threading.Thread(
            target=actor_loop,
            args=(actor_id,),
            name=f"mctx-sebulba-actor-{actor_id}",
        )
        for actor_id in range(num_actors)
    ]

    def cleanup():
        stop_event.set()
        for lifetime in lifetimes:
            lifetime.stop()
        parameter_server.shutdown_actors()
        rollout_pipeline.clear_all_queues()
        for actor in actors:
            if actor.ident is not None:
                actor.join()

    try:
        with generated_lock:
            generated_at_start = generated_positions
        consumed_positions = 0
        consumed_simulations = 0
        staleness = []
        actor_rollout_seconds = []
        last_metrics = None
        started = time.perf_counter()
        for actor in actors:
            actor.start()

        for iteration in range(iterations):
            rollouts = rollout_pipeline.collect_rollouts(error_queue)
            actor_rollout_seconds.extend(rollout.elapsed_seconds for rollout in rollouts)
            staleness.extend(
                parameter_server.version - rollout.policy_version
                for rollout in rollouts
            )
            training_batch = _merge_batches(
                [rollout.result.batch for rollout in rollouts]
            )
            consumed_positions += int(np.asarray(training_batch.valid).sum())
            consumed_simulations += sum(
                int(np.asarray(rollout.result.search_simulations))
                for rollout in rollouts
            )
            with jax.default_device(learner_device):
                training_batch = jax.tree_util.tree_map(
                    lambda value: jax.device_put(value, learner_device), training_batch
                )
                (learner, learner_key), last_metrics = optimize(
                    learner, learner_key, training_batch
                )
                _block((learner.params, last_metrics))
            if iteration + 1 < iterations:
                parameter_server.distribute_params(learner.params)

        cleanup()
        elapsed = time.perf_counter() - started
        with generated_lock:
            generated_during_run = generated_positions - generated_at_start
    finally:
        cleanup()

    metrics = {name: float(np.asarray(value)) for name, value in last_metrics.items()}
    return {
        "elapsed_seconds": elapsed,
        "generated_positions": generated_during_run,
        "trained_positions": consumed_positions,
        "search_simulations": generated_simulations,
        "trained_search_simulations": consumed_simulations,
        "generated_positions_per_second": generated_during_run / elapsed,
        "trained_positions_per_second": consumed_positions / elapsed,
        "search_simulations_per_second": generated_simulations / elapsed,
        "trained_search_simulations_per_second": consumed_simulations / elapsed,
        "mean_policy_staleness": float(np.mean(staleness)),
        "mean_actor_rollout_seconds": float(np.mean(actor_rollout_seconds)),
        "metrics": metrics,
    }
