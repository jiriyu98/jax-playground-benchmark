"""Stoix-style asynchronous Sebulba PPO execution for Hex.

The actor/learner data flow follows Stoix's PPO Sebulba implementation:
one rollout queue and one parameter queue per actor, a bootstrap transition
shared between consecutive rollouts, asynchronous actor inference/environment
steps, and a learner update after collecting one rollout from every actor.
The Hex PPO update itself is shared with the Anakin benchmark so the two
architectures use the same policy, losses, and optimizer.

Reference: Stoix commit 8fff19c, ``systems/ppo/sebulba/ff_ppo.py`` and
``utils/sebulba_utils.py`` (Apache-2.0), https://github.com/EdanToledo/Stoix.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from benchmark_jax.ppo_hex import PPOConfig, Trajectory, make_ppo_learner


@dataclass(frozen=True)
class SebulbaConfig:
    num_actors: int = 2
    queue_capacity: int = 1
    synchronous: bool = False


class ActorStep(NamedTuple):
    observations: np.ndarray
    legal_action_mask: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    old_values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


class ActorTrajectory(NamedTuple):
    observations: np.ndarray
    legal_action_mask: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    old_values: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


class ActorRollout(NamedTuple):
    policy_version: int
    trajectory: ActorTrajectory
    elapsed_seconds: float


class JaxCpuActorEnv:
    """Run a JAX environment on CPU as a Sebulba actor environment."""

    def __init__(self, env):
        self.env = env
        self.cpu_device = jax.devices("cpu")[0]
        self._reset = jax.jit(jax.vmap(env.init))
        self._step = jax.jit(jax.vmap(env.step))

    def reset_batch(self, batch_size, seed):
        with jax.default_device(self.cpu_device):
            keys = jax.random.split(jax.random.PRNGKey(seed), batch_size)
            return self._reset(keys)

    @staticmethod
    def observe_batch(state):
        observations = np.asarray(state.observation, dtype=np.float32).reshape(
            (state.observation.shape[0], -1)
        )
        return observations, np.asarray(state.legal_action_mask, dtype=np.bool_)

    def step_batch(self, state, actions):
        with jax.default_device(self.cpu_device):
            acting_players = np.asarray(state.current_player)
            next_state = self._step(
                state,
                jax.device_put(np.asarray(actions, dtype=np.int32), self.cpu_device),
            )
            rewards_all = np.asarray(next_state.rewards)
            rewards = rewards_all[np.arange(len(actions)), acting_players]
            dones = np.asarray(
                next_state.terminated | next_state.truncated, dtype=np.bool_
            )
        return next_state, rewards.astype(np.float32), dones

    def reset_done(self, state, dones, seed):
        if not np.any(dones):
            return state
        batch_size = len(dones)
        with jax.default_device(self.cpu_device):
            keys = jax.random.split(jax.random.PRNGKey(seed), batch_size)
            reset_state = self._reset(keys)
            return _select_state(
                state,
                reset_state,
                jax.device_put(dones, self.cpu_device),
                batch_size,
            )


class ThreadLifetime:
    """Stop signal for one actor thread, matching Stoix's actor lifecycle."""

    def __init__(self, actor_id: int):
        self.actor_id = actor_id
        self._stop = threading.Event()

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()


class OnPolicyPipeline:
    """Bounded, per-actor rollout queues as used by Stoix Sebulba PPO."""

    def __init__(self, num_actors: int, queue_capacity: int = 1):
        self.rollout_queues = [
            queue.Queue(maxsize=queue_capacity) for _ in range(num_actors)
        ]

    def send_rollout(self, actor_id: int, rollout: ActorRollout, lifetime) -> bool:
        while not lifetime.should_stop():
            try:
                self.rollout_queues[actor_id].put(rollout, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def collect_rollouts(self, error_queue: queue.Queue) -> list[ActorRollout]:
        collected: dict[int, ActorRollout] = {}
        while len(collected) < len(self.rollout_queues):
            for actor_id, actor_queue in enumerate(self.rollout_queues):
                if actor_id in collected:
                    continue
                try:
                    collected[actor_id] = actor_queue.get(timeout=0.1)
                except queue.Empty:
                    if not error_queue.empty():
                        raise RuntimeError("Sebulba actor thread failed") from error_queue.get()
        return [collected[actor_id] for actor_id in range(len(self.rollout_queues))]

    def clear_all_queues(self) -> None:
        for actor_queue in self.rollout_queues:
            while not actor_queue.empty():
                try:
                    actor_queue.get_nowait()
                except queue.Empty:
                    break


class ParameterServer:
    """Distribute versioned parameters through one bounded queue per actor."""

    def __init__(self, num_actors: int, actor_device: jax.Device):
        self.actor_device = actor_device
        self.param_queues = [queue.Queue(maxsize=1) for _ in range(num_actors)]
        self.version = -1

    def distribute_params(self, params) -> int:
        self.version += 1
        device_params = jax.device_put(params, self.actor_device)
        _block(device_params)
        payload = (self.version, device_params)
        for actor_queue in self.param_queues:
            actor_queue.put(payload)
        return self.version

    def get_params(self, actor_id: int):
        payload = self.param_queues[actor_id].get()
        if payload is None:
            return None
        version, params = payload
        return version, jax.block_until_ready(params)

    def shutdown_actors(self) -> None:
        for actor_queue in self.param_queues:
            try:
                actor_queue.put_nowait(None)
            except queue.Full:
                # An actor will consume the queued parameters, then observe its
                # stop signal before requesting another snapshot.
                pass


def _block(tree):
    return jax.tree_util.tree_map(lambda value: value.block_until_ready(), tree)


def _select_state(old_state, reset_state, done, num_envs):
    def select_leaf(old, reset):
        mask = done.reshape((num_envs,) + (1,) * (old.ndim - 1))
        return jnp.where(mask, reset, old)

    return jax.tree_util.tree_map(select_leaf, old_state, reset_state)


def _merge_rollouts(rollouts: list[ActorRollout]) -> ActorTrajectory:
    """Join actor batches along the environment axis, preserving time order."""
    return ActorTrajectory(
        *[
            jnp.concatenate(
                [getattr(rollout.trajectory, field) for rollout in rollouts], axis=1
            )
            for field in ActorTrajectory._fields
        ]
    )


def _training_trajectory(rollout: ActorTrajectory, rollout_length: int) -> Trajectory:
    """Drop the shared bootstrap transition and form next-state values."""
    if rollout.observations.shape[0] != rollout_length + 1:
        raise ValueError("Stoix-style actor rollout must include one bootstrap transition")
    return Trajectory(
        rollout.observations[:-1],
        rollout.legal_action_mask[:-1],
        rollout.actions[:-1],
        rollout.old_log_probs[:-1],
        rollout.old_values[:-1],
        rollout.rewards[:-1],
        rollout.dones[:-1],
        rollout.old_values[1:],
    )


def train_sebulba(
    env,
    ppo_config: PPOConfig,
    sebulba_config: SebulbaConfig,
    *,
    seed: int,
    actor_device: jax.Device,
    learner_device: jax.Device,
    updates: int,
    actor_env=None,
    actor_env_factory: Callable[[int, int, int], object] | None = None,
):
    """Run Hex PPO with Stoix's asynchronous Sebulba actor/learner pipeline."""
    if sebulba_config.num_actors < 1 or updates < 1:
        raise ValueError("num_actors and updates must be positive")
    if ppo_config.num_envs % sebulba_config.num_actors:
        raise ValueError("num_envs must be divisible by num_actors")
    if actor_env is not None and actor_env_factory is not None:
        raise ValueError("pass actor_env or actor_env_factory, not both")

    envs_per_actor = ppo_config.num_envs // sebulba_config.num_actors
    shared_actor_env = actor_env or JaxCpuActorEnv(env)
    initialize_learner, optimize_trajectory, model = make_ppo_learner(env, ppo_config)
    rollout_pipeline = OnPolicyPipeline(
        sebulba_config.num_actors, sebulba_config.queue_capacity
    )
    parameter_server = ParameterServer(sebulba_config.num_actors, actor_device)
    stop_event = threading.Event()
    timing_event = threading.Event()
    error_queue = queue.Queue()
    warmup_ready = [threading.Event() for _ in range(sebulba_config.num_actors)]
    generated_lock = threading.Lock()
    generated_steps = 0

    def make_actor_functions():
        @jax.jit
        def act(params, observations, legal_mask, key):
            key, action_key = jax.random.split(key)
            logits, values = model.apply({"params": params}, observations)
            logits = jnp.where(legal_mask, logits, -1e9)
            log_probs = jax.nn.log_softmax(logits)
            actions = jax.random.categorical(action_key, logits, axis=-1)
            action_log_probs = jnp.take_along_axis(
                log_probs, actions[:, None], axis=1
            )[:, 0]
            return actions, action_log_probs, values, key

        return act

    actor_act = make_actor_functions()
    with jax.default_device(learner_device):
        initial_key = jax.random.PRNGKey(seed)
        learner, learner_key = initialize_learner(initial_key)
        _block(learner.params)
    parameter_server.distribute_params(learner.params)

    lifetimes = [ThreadLifetime(actor_id) for actor_id in range(sebulba_config.num_actors)]

    def actor_loop(actor_id: int):
        nonlocal generated_steps
        lifetime = lifetimes[actor_id]
        worker_env = None
        try:
            worker_env = (
                actor_env_factory(envs_per_actor, actor_id, seed + actor_id + 1)
                if actor_env_factory is not None
                else shared_actor_env
            )
            env_state = worker_env.reset_batch(envs_per_actor, seed + actor_id + 1)
            actor_key = jax.device_put(
                jax.random.PRNGKey(seed + 1000 + actor_id), actor_device
            )
            storage: list[ActorStep] = []
            num_rollouts = 0
            timed_rollouts = 0
            policy_version = -1
            actor_params = None
            warmup_barrier_pending = True

            while not stop_event.is_set() and not lifetime.should_stop():
                # Stoix async mode reuses the first policy for a second rollout,
                # allowing actors and the first learner update to overlap.
                if num_rollouts != 1 or sebulba_config.synchronous:
                    parameter_snapshot = parameter_server.get_params(actor_id)
                    if parameter_snapshot is None:
                        break
                    policy_version, actor_params = parameter_snapshot

                steps_with_bootstrap = ppo_config.rollout_length + int(not storage)
                rollout_started = time.perf_counter()
                for step_index in range(steps_with_bootstrap):
                    observations, legal_mask = worker_env.observe_batch(env_state)
                    observations_device = jax.device_put(observations, actor_device)
                    legal_mask_device = jax.device_put(legal_mask, actor_device)
                    actions_device, log_probs_device, values_device, actor_key = actor_act(
                        actor_params,
                        observations_device,
                        legal_mask_device,
                        actor_key,
                    )
                    _block((actions_device, log_probs_device, values_device))
                    actions = np.asarray(actions_device, dtype=np.int32)
                    next_state, rewards, dones = worker_env.step_batch(env_state, actions)
                    env_state = worker_env.reset_done(
                        next_state,
                        dones,
                        seed + actor_id + 10000 + num_rollouts * 1000 + step_index,
                    )
                    storage.append(
                        ActorStep(
                            np.asarray(observations, dtype=np.float32),
                            np.asarray(legal_mask, dtype=np.bool_),
                            actions,
                            np.asarray(log_probs_device, dtype=np.float32),
                            np.asarray(values_device, dtype=np.float32),
                            np.asarray(rewards, dtype=np.float32),
                            np.asarray(dones, dtype=np.bool_),
                        )
                    )

                trajectory = ActorTrajectory(
                    *[
                        np.stack([getattr(step, field) for step in storage])
                        for field in ActorStep._fields
                    ]
                )
                # Stoix transfers and shards actor data for learner devices
                # before enqueueing it; with this single learner, put each
                # actor's rollout directly on that learner device.
                trajectory = jax.tree_util.tree_map(
                    lambda value: jax.device_put(value, learner_device), trajectory
                )
                _block(trajectory)
                rollout = ActorRollout(
                    policy_version,
                    trajectory,
                    time.perf_counter() - rollout_started,
                )
                if not rollout_pipeline.send_rollout(actor_id, rollout, lifetime):
                    break

                # Keep one transition so its value bootstraps the next rollout.
                storage = storage[-1:]
                with generated_lock:
                    generated_steps += steps_with_bootstrap * envs_per_actor
                num_rollouts += 1
                if warmup_barrier_pending:
                    # Hold actors after the compile-warmup rollout. The timed
                    # section then includes generation of every measured batch.
                    warmup_ready[actor_id].set()
                    timing_event.wait()
                    if stop_event.is_set() or lifetime.should_stop():
                        break
                    # Do not train on the bootstrap transition produced during
                    # compile warmup; the first timed batch starts with a fresh
                    # bootstrap step and contains only timed actor data.
                    storage = []
                    num_rollouts = 0
                    warmup_barrier_pending = False
                else:
                    timed_rollouts += 1
                    if timed_rollouts >= updates:
                        break
        except BaseException as exc:
            error_queue.put(exc)
        finally:
            if actor_env_factory is not None and worker_env is not None:
                close = getattr(worker_env, "close", None)
                if close is not None:
                    close()

    actors = [
        threading.Thread(
            target=actor_loop,
            args=(actor_id,),
            name=f"stoix-hex-actor-{actor_id}",
        )
        for actor_id in range(sebulba_config.num_actors)
    ]
    for actor in actors:
        actor.start()

    def collect_rollouts():
        return rollout_pipeline.collect_rollouts(error_queue)

    try:
        # Compile the learner update on one actor batch before timing.
        warmup_rollouts = collect_rollouts()
        warmup = _training_trajectory(_merge_rollouts(warmup_rollouts), ppo_config.rollout_length)
        with jax.default_device(learner_device):
            warmup = jax.tree_util.tree_map(
                lambda value: jax.device_put(value, learner_device), warmup
            )
            warmup_result = optimize_trajectory(learner, learner_key, warmup)
            _block(warmup_result)
            learner, learner_key = initialize_learner(initial_key)
            _block(learner.params)

        # Wait until every actor has consumed its warmup parameters and is
        # paused. The fresh snapshot then starts the timed actor batches.
        for actor_ready in warmup_ready:
            actor_ready.wait()
        parameter_server.distribute_params(learner.params)
        with generated_lock:
            generated_at_start = generated_steps
        update_durations = []
        actor_rollout_seconds = []
        learner_staleness = []
        last_metrics = None
        started = time.perf_counter()
        timing_event.set()

        for update_index in range(updates):
            update_started = time.perf_counter()
            rollouts = collect_rollouts()
            actor_rollout_seconds.extend(r.elapsed_seconds for r in rollouts)
            learner_staleness.extend(
                parameter_server.version - rollout.policy_version
                for rollout in rollouts
            )
            training_batch = _training_trajectory(
                _merge_rollouts(rollouts), ppo_config.rollout_length
            )
            with jax.default_device(learner_device):
                training_batch = jax.tree_util.tree_map(
                    lambda value: jax.device_put(value, learner_device), training_batch
                )
                (learner, learner_key), last_metrics = optimize_trajectory(
                    learner, learner_key, training_batch
                )
                _block((learner.params, last_metrics))
            if update_index + 1 < updates:
                parameter_server.distribute_params(learner.params)
            update_durations.append(time.perf_counter() - update_started)

        elapsed = time.perf_counter() - started
        trained_steps = ppo_config.rollout_length * ppo_config.num_envs * updates
        with generated_lock:
            generated_during_run = generated_steps - generated_at_start
        metrics = {key: float(np.asarray(value)) for key, value in last_metrics.items()}
        return {
            "elapsed_seconds": elapsed,
            "trained_steps": trained_steps,
            "trained_steps_per_second": trained_steps / elapsed,
            "generated_steps_per_second": generated_during_run / elapsed,
            "mean_policy_staleness": float(np.mean(learner_staleness)),
            "mean_actor_rollout_seconds": float(np.mean(actor_rollout_seconds)),
            "median_update_cycle_seconds": float(np.median(update_durations)),
            "metrics": metrics,
        }
    finally:
        stop_event.set()
        timing_event.set()
        for lifetime in lifetimes:
            lifetime.stop()
        parameter_server.shutdown_actors()
        rollout_pipeline.clear_all_queues()
        for actor in actors:
            actor.join(timeout=5.0)
