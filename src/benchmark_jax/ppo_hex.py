"""Small end-to-end JAX PPO trainer for two-player Hex self-play."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 128
    rollout_length: int = 64
    update_epochs: int = 4
    num_minibatches: int = 8
    hidden_size: int = 256
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    updates_per_chunk: int = 2


class ActorCritic(nn.Module):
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
        return logits, value[..., 0]


class Trajectory(NamedTuple):
    observations: jax.Array
    legal_action_mask: jax.Array
    actions: jax.Array
    old_log_probs: jax.Array
    old_values: jax.Array
    rewards: jax.Array
    dones: jax.Array
    next_values: jax.Array


class PPOBatch(NamedTuple):
    observations: jax.Array
    legal_action_mask: jax.Array
    actions: jax.Array
    old_log_probs: jax.Array
    advantages: jax.Array
    value_targets: jax.Array


def _make_ppo_update_functions(model: ActorCritic, config: PPOConfig):
    """Build the PPO optimizer shared by the Anakin and Sebulba systems."""
    num_envs = config.num_envs
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(config.learning_rate, eps=1e-5),
    )

    def _apply(params, observations):
        return model.apply({"params": params}, observations)

    def _loss(params, batch):
        logits, values = _apply(params, batch.observations)
        masked_logits = jnp.where(batch.legal_action_mask, logits, -1e9)
        log_probs = jax.nn.log_softmax(masked_logits)
        probs = jax.nn.softmax(masked_logits)
        new_log_probs = jnp.take_along_axis(
            log_probs, batch.actions[:, None], axis=1
        )[:, 0]
        entropy = -jnp.sum(probs * log_probs, axis=1).mean()
        log_ratio = new_log_probs - batch.old_log_probs
        ratio = jnp.exp(log_ratio)
        unclipped = ratio * batch.advantages
        clipped = jnp.clip(
            ratio, 1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon
        ) * batch.advantages
        policy_loss = -jnp.minimum(unclipped, clipped).mean()
        value_loss = 0.5 * jnp.square(values - batch.value_targets).mean()
        total_loss = (
            policy_loss
            + config.value_coefficient * value_loss
            - config.entropy_coefficient * entropy
        )
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = (jnp.abs(ratio - 1.0) > config.clip_epsilon).mean()
        metrics = {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }
        return total_loss, metrics

    def _optimize(learner, key, rollout):
        deltas = (
            rollout.rewards
            - rollout.old_values
            - config.gamma
            * (1.0 - rollout.dones.astype(jnp.float32))
            * rollout.next_values
        )

        # Hex turns alternate between players, so bootstrap and GAE signs flip.
        def gae_step(next_advantage, data):
            delta, done = data
            advantage = delta - (
                config.gamma
                * config.gae_lambda
                * (1.0 - done.astype(jnp.float32))
                * next_advantage
            )
            return advantage, advantage

        _, reversed_advantages = jax.lax.scan(
            gae_step,
            jnp.zeros((num_envs,), dtype=jnp.float32),
            (deltas[::-1], rollout.dones[::-1]),
        )
        advantages = reversed_advantages[::-1]
        targets = advantages + rollout.old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch = PPOBatch(
            rollout.observations,
            rollout.legal_action_mask,
            rollout.actions,
            rollout.old_log_probs,
            advantages,
            targets,
        )
        batch_size = config.rollout_length * num_envs
        minibatch_size = batch_size // config.num_minibatches
        flat_batch = jax.tree_util.tree_map(
            lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
        )

        def epoch_step(carry, _):
            learner, key = carry
            key, perm_key = jax.random.split(key)
            permutation = jax.random.permutation(perm_key, batch_size)
            minibatches = jax.tree_util.tree_map(
                lambda x: x[permutation].reshape(
                    (config.num_minibatches, minibatch_size) + x.shape[1:]
                ),
                flat_batch,
            )

            def minibatch_step(learner, minibatch):
                (loss, metrics), grads = jax.value_and_grad(_loss, has_aux=True)(
                    learner.params, minibatch
                )
                del loss
                learner = learner.apply_gradients(grads=grads)
                return learner, metrics

            learner, metrics = jax.lax.scan(minibatch_step, learner, minibatches)
            return (learner, key), metrics

        (learner, key), metrics = jax.lax.scan(
            epoch_step, (learner, key), None, length=config.update_epochs
        )
        metrics = jax.tree_util.tree_map(lambda x: x.mean(), metrics)
        episodes = rollout.dones.sum()
        wins = jnp.sum(rollout.dones & (rollout.rewards > 0.0))
        metrics = {
            **metrics,
            "completed_episodes": episodes,
            "win_rate": wins / jnp.maximum(episodes, 1),
        }
        return (learner, key), metrics

    @jax.jit
    def optimize_trajectory(learner, key, trajectory):
        return _optimize(learner, key, trajectory)

    return optimizer, optimize_trajectory


def make_ppo_learner(env, config: PPOConfig):
    """Create PPO learner state and optimizer without building an Anakin loop."""
    if config.rollout_length * config.num_envs % config.num_minibatches:
        raise ValueError("rollout_length * num_envs must divide evenly into minibatches")
    if config.num_envs < 1 or config.rollout_length < 1:
        raise ValueError("environment and rollout sizes must be positive")

    model = ActorCritic(env.num_actions, config.hidden_size)
    optimizer, optimize_trajectory = _make_ppo_update_functions(model, config)

    @jax.jit
    def initialize(key):
        key, env_key, model_key = jax.random.split(key, 3)
        example_state = env.init(env_key)
        dummy_obs = example_state.observation.reshape((1, -1)).astype(jnp.float32)
        params = model.init(model_key, dummy_obs)["params"]
        learner = TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)
        return learner, key

    return initialize, optimize_trajectory, model


def make_anakin_trainer(env, config: PPOConfig):
    """Create jitted Anakin-style init and train-chunk functions.

    The environment, rollout scan, and PPO optimizer updates are all inside JAX.
    A single shared policy controls both colors; returns use alternating-player
    signs so value targets stay from the acting player's perspective.
    """
    if config.rollout_length * config.num_envs % config.num_minibatches:
        raise ValueError("rollout_length * num_envs must divide evenly into minibatches")
    if config.num_envs < 1 or config.rollout_length < 1 or config.updates_per_chunk < 1:
        raise ValueError("environment, rollout, and chunk sizes must be positive")

    num_envs = config.num_envs
    model = ActorCritic(env.num_actions, config.hidden_size)
    reset_envs = jax.vmap(env.init)
    step_envs = jax.vmap(env.step)
    optimizer, optimize_trajectory = _make_ppo_update_functions(model, config)

    def _apply(params, observations):
        return model.apply({"params": params}, observations)

    def _select_state(old_state, reset_state, done):
        def select_leaf(old, reset):
            mask = done.reshape((num_envs,) + (1,) * (old.ndim - 1))
            return jnp.where(mask, reset, old)

        return jax.tree_util.tree_map(select_leaf, old_state, reset_state)

    @jax.jit
    def initialize(key):
        key, env_key, model_key = jax.random.split(key, 3)
        env_keys = jax.random.split(env_key, num_envs)
        env_states = reset_envs(env_keys)
        dummy_obs = env_states.observation.reshape((num_envs, -1)).astype(jnp.float32)
        params = model.init(model_key, dummy_obs)["params"]
        learner = TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)
        return learner, env_states, key

    def _collect_step(carry, _):
        learner, env_states, key = carry
        key, action_key, reset_key = jax.random.split(key, 3)
        observations = env_states.observation.reshape((num_envs, -1)).astype(jnp.float32)
        legal_mask = env_states.legal_action_mask
        logits, values = _apply(learner.params, observations)
        masked_logits = jnp.where(legal_mask, logits, -1e9)
        log_probs = jax.nn.log_softmax(masked_logits)
        actions = jax.random.categorical(action_key, masked_logits, axis=-1)
        action_log_probs = jnp.take_along_axis(
            log_probs, actions[:, None], axis=1
        )[:, 0]

        acting_players = env_states.current_player
        next_states = step_envs(env_states, actions)
        rewards = jnp.take_along_axis(
            next_states.rewards, acting_players[:, None], axis=1
        )[:, 0]
        dones = next_states.terminated | next_states.truncated
        next_observations = next_states.observation.reshape((num_envs, -1)).astype(
            jnp.float32
        )
        _, next_values = _apply(learner.params, next_observations)

        reset_keys = jax.random.split(reset_key, num_envs)
        reset_states = reset_envs(reset_keys)
        next_states = _select_state(next_states, reset_states, dones)
        transition = Trajectory(
            observations,
            legal_mask,
            actions,
            action_log_probs,
            values,
            rewards,
            dones,
            next_values,
        )
        return (learner, next_states, key), transition

    def update_step(carry, _):
        learner, env_states, key = carry
        (learner, env_states, key), rollout = jax.lax.scan(
            _collect_step,
            (learner, env_states, key),
            None,
            length=config.rollout_length,
        )
        (learner, key), metrics = optimize_trajectory(learner, key, rollout)
        return (learner, env_states, key), metrics

    @jax.jit
    def train_chunk(carry):
        carry, metrics = jax.lax.scan(
            update_step, carry, None, length=config.updates_per_chunk
        )
        metrics = jax.tree_util.tree_map(lambda x: x.mean(axis=0), metrics)
        return carry, metrics

    return initialize, train_chunk, optimize_trajectory, model
