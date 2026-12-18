"""Warp kernels used by the hybrid JAX/Warp Hex AlphaZero benchmark.

The Hex transition and policy/value network stay in JAX. Warp handles the
serial tree walk for PUCT selection and the value/visit updates on the path
back to the root.
"""

import jax
import jax.numpy as jnp
import mctx
import warp as wp
from warp import jax_kernel


@wp.kernel
def _select_kernel(
    children_index: wp.array3d[wp.int32],
    children_prior_logits: wp.array3d[wp.float32],
    children_visits: wp.array3d[wp.int32],
    children_rewards: wp.array3d[wp.float32],
    children_discounts: wp.array3d[wp.float32],
    children_values: wp.array3d[wp.float32],
    node_visits: wp.array2d[wp.int32],
    node_values: wp.array2d[wp.float32],
    root_invalid_actions: wp.array2d[wp.bool],
    tie_seeds: wp.array1d[wp.int32],
    max_depth: wp.int32,
    parent_out: wp.array1d[wp.int32],
    action_out: wp.array1d[wp.int32],
):
    batch = wp.tid()
    num_actions = children_index.shape[2]

    node = wp.int32(0)
    depth = wp.int32(0)
    parent = wp.int32(-1)
    chosen_action = wp.int32(0)
    keep_walking = wp.bool(True)

    while keep_walking:
        parent = node
        visits = node_visits[batch, node]
        value = node_values[batch, node]

        max_logit = wp.float32(-3.402823466e+38)
        for action in range(num_actions):
            max_logit = wp.max(
                max_logit, children_prior_logits[batch, node, action]
            )
        exp_sum = wp.float32(0.0)
        for action in range(num_actions):
            exp_sum += wp.exp(
                children_prior_logits[batch, node, action] - max_logit
            )

        min_q = value
        max_q = value
        for action in range(num_actions):
            q_value = children_rewards[batch, node, action] + (
                children_discounts[batch, node, action]
                * children_values[batch, node, action]
            )
            if children_visits[batch, node, action] == 0:
                q_value = value
            min_q = wp.min(min_q, q_value)
            max_q = wp.max(max_q, q_value)

        pb_c = 1.25 + wp.log((float(visits) + 19653.0) / 19652.0)
        exploration_scale = wp.sqrt(float(visits)) * pb_c
        q_denom = wp.max(max_q - min_q, 1.0e-8)
        best_score = wp.float32(-3.402823466e+38)
        chosen_action = wp.int32(0)
        for action in range(num_actions):
            action_visits = children_visits[batch, node, action]
            q_value = children_rewards[batch, node, action] + (
                children_discounts[batch, node, action]
                * children_values[batch, node, action]
            )
            if action_visits == 0:
                q_value = min_q
            value_score = (q_value - min_q) / q_denom
            prior = wp.exp(
                children_prior_logits[batch, node, action] - max_logit
            ) / exp_sum
            policy_score = (
                exploration_scale * prior / float(action_visits + 1)
            )
            random_state = wp.rand_init(
                tie_seeds[batch],
                (node * max_depth + depth) * num_actions + action,
            )
            tie_break = 1.0e-7 * wp.randf(random_state)
            score = value_score + policy_score + tie_break
            if depth == 0 and root_invalid_actions[batch, action]:
                score = -3.402823466e+38
            if score > best_score:
                best_score = score
                chosen_action = action

        child = children_index[batch, node, chosen_action]
        depth += 1
        keep_walking = child != -1 and depth < max_depth
        if keep_walking:
            node = child

    parent_out[batch] = parent
    action_out[batch] = chosen_action


@wp.kernel
def _backup_kernel(
    parents: wp.array2d[wp.int32],
    action_from_parent: wp.array2d[wp.int32],
    children_rewards: wp.array3d[wp.float32],
    children_discounts: wp.array3d[wp.float32],
    leaf_indices: wp.array1d[wp.int32],
    node_visits: wp.array2d[wp.int32],
    node_values: wp.array2d[wp.float32],
    children_visits: wp.array3d[wp.int32],
    children_values: wp.array3d[wp.float32],
):
    batch = wp.tid()
    index = leaf_indices[batch]
    leaf_value = node_values[batch, index]

    while index != 0:
        parent = parents[batch, index]
        action = action_from_parent[batch, index]
        count = node_visits[batch, parent]
        reward = children_rewards[batch, parent, action]
        discount = children_discounts[batch, parent, action]
        parent_value = (
            node_values[batch, parent] * float(count)
            + reward
            + discount * leaf_value
        ) / float(count + 1)

        children_values[batch, parent, action] = node_values[batch, index]
        children_visits[batch, parent, action] += 1
        node_values[batch, parent] = parent_value
        node_visits[batch, parent] = count + 1

        leaf_value = reward + discount * leaf_value
        index = parent


def make_warp_mcts_kernels(batch_size: int, max_depth: int):
    """Create JAX-callable Warp kernels specialized to one Hex search batch."""
    select = jax_kernel(
        _select_kernel,
        num_outputs=2,
        launch_dims=batch_size,
    )
    backup = jax_kernel(
        _backup_kernel,
        num_outputs=4,
        launch_dims=batch_size,
        in_out_argnames=(
            "node_visits",
            "node_values",
            "children_visits",
            "children_values",
        ),
    )

    def select_leaf(tree: mctx.Tree, tie_seeds):
        parent_indices, actions = select(
            tree.children_index,
            tree.children_prior_logits,
            tree.children_visits,
            tree.children_rewards,
            tree.children_discounts,
            tree.children_values,
            tree.node_visits,
            tree.node_values,
            tree.root_invalid_actions,
            tie_seeds,
            max_depth,
        )
        return parent_indices, actions

    def backup_path(tree: mctx.Tree, leaf_indices):
        node_visits, node_values, children_visits, children_values = backup(
            tree.parents,
            tree.action_from_parent,
            tree.children_rewards,
            tree.children_discounts,
            leaf_indices,
            tree.node_visits,
            tree.node_values,
            tree.children_visits,
            tree.children_values,
        )
        return tree.replace(
            node_visits=node_visits,
            node_values=node_values,
            children_visits=children_visits,
            children_values=children_values,
        )

    return select_leaf, backup_path


def _new_tree(root: mctx.RootFnOutput, num_simulations: int, invalid_actions):
    batch_size, num_actions = root.prior_logits.shape
    num_nodes = num_simulations + 1
    node_shape = (batch_size, num_nodes)
    edge_shape = (batch_size, num_nodes, num_actions)

    def zeros_like_embedding(value):
        return jnp.zeros(node_shape + value.shape[1:], dtype=value.dtype)

    tree = mctx.Tree(
        node_visits=jnp.zeros(node_shape, dtype=jnp.int32),
        raw_values=jnp.zeros(node_shape, dtype=root.value.dtype),
        node_values=jnp.zeros(node_shape, dtype=root.value.dtype),
        parents=jnp.full(node_shape, -1, dtype=jnp.int32),
        action_from_parent=jnp.full(node_shape, -1, dtype=jnp.int32),
        children_index=jnp.full(edge_shape, -1, dtype=jnp.int32),
        children_prior_logits=jnp.zeros(edge_shape, dtype=root.prior_logits.dtype),
        children_visits=jnp.zeros(edge_shape, dtype=jnp.int32),
        children_rewards=jnp.zeros(edge_shape, dtype=root.value.dtype),
        children_discounts=jnp.zeros(edge_shape, dtype=root.value.dtype),
        children_values=jnp.zeros(edge_shape, dtype=root.value.dtype),
        embeddings=jax.tree.map(zeros_like_embedding, root.embedding),
        root_invalid_actions=invalid_actions,
        extra_data=None,
    )
    batch_indices = jnp.arange(batch_size)
    return tree.replace(
        node_visits=tree.node_visits.at[:, 0].set(1),
        raw_values=tree.raw_values.at[:, 0].set(root.value),
        node_values=tree.node_values.at[:, 0].set(root.value),
        children_prior_logits=tree.children_prior_logits.at[:, 0, :].set(
            root.prior_logits
        ),
        embeddings=jax.tree.map(
            lambda allocated, value: allocated.at[batch_indices, 0].set(value),
            tree.embeddings,
            root.embedding,
        ),
    )


def make_warp_muzero_policy(
    *,
    batch_size: int,
    num_simulations: int,
    max_depth: int,
    dirichlet_fraction: float = 0.25,
    dirichlet_alpha: float = 0.3,
):
    """Build the MuZero PUCT policy with Warp path selection and backup."""
    select_leaf, backup_path = make_warp_mcts_kernels(batch_size, max_depth)

    def policy(params, rng_key, root, recurrent_fn, invalid_actions):
        action_key, dirichlet_key, search_key = jax.random.split(rng_key, 3)
        if invalid_actions is None:
            invalid_actions = jnp.zeros_like(root.prior_logits, dtype=jnp.bool_)

        root_probs = jax.nn.softmax(root.prior_logits)
        noise = jax.random.dirichlet(
            dirichlet_key,
            alpha=jnp.full((root.prior_logits.shape[-1],), dirichlet_alpha),
            shape=(batch_size,),
        )
        noisy_probs = (
            (1.0 - dirichlet_fraction) * root_probs
            + dirichlet_fraction * noise
        )
        tiny = jnp.finfo(noisy_probs.dtype).tiny
        noisy_logits = jnp.log(jnp.maximum(noisy_probs, tiny))
        noisy_logits = noisy_logits - jnp.max(noisy_logits, axis=-1, keepdims=True)
        noisy_logits = jnp.where(
            invalid_actions, jnp.finfo(noisy_logits.dtype).min, noisy_logits
        )
        root = root.replace(prior_logits=noisy_logits)
        tree = _new_tree(root, num_simulations, invalid_actions)
        tie_seeds = jax.random.randint(
            jax.random.fold_in(search_key, 1),
            (batch_size,),
            0,
            jnp.iinfo(jnp.int32).max,
            dtype=jnp.int32,
        )
        batch_indices = jnp.arange(batch_size)

        def simulation(simulation_index, tree):
            parent_indices, actions = select_leaf(tree, tie_seeds)
            child_indices = tree.children_index[
                batch_indices, parent_indices, actions
            ]
            next_indices = jnp.where(
                child_indices == -1, simulation_index + 1, child_indices
            )
            embedding = jax.tree.map(
                lambda value: value[batch_indices, parent_indices], tree.embeddings
            )
            recurrent_key = jax.random.fold_in(search_key, simulation_index)
            recurrent_output, next_embedding = recurrent_fn(
                params, recurrent_key, actions, embedding
            )

            tree = tree.replace(
                children_index=tree.children_index.at[
                    batch_indices, parent_indices, actions
                ].set(next_indices),
                children_rewards=tree.children_rewards.at[
                    batch_indices, parent_indices, actions
                ].set(recurrent_output.reward),
                children_discounts=tree.children_discounts.at[
                    batch_indices, parent_indices, actions
                ].set(recurrent_output.discount),
                parents=tree.parents.at[batch_indices, next_indices].set(
                    parent_indices
                ),
                action_from_parent=tree.action_from_parent.at[
                    batch_indices, next_indices
                ].set(actions),
                children_prior_logits=tree.children_prior_logits.at[
                    batch_indices, next_indices
                ].set(recurrent_output.prior_logits),
                raw_values=tree.raw_values.at[batch_indices, next_indices].set(
                    recurrent_output.value
                ),
                node_values=tree.node_values.at[batch_indices, next_indices].set(
                    recurrent_output.value
                ),
                node_visits=tree.node_visits.at[batch_indices, next_indices].add(1),
                embeddings=jax.tree.map(
                    lambda allocated, value: allocated.at[
                        batch_indices, next_indices
                    ].set(value),
                    tree.embeddings,
                    next_embedding,
                ),
            )
            return backup_path(tree, next_indices)

        tree = jax.lax.fori_loop(0, num_simulations, simulation, tree)
        summary = tree.summary()
        action = jax.random.categorical(
            action_key,
            jnp.log(jnp.maximum(summary.visit_probs, jnp.finfo(root.value.dtype).tiny)),
        )
        return action, summary.visit_probs

    return policy
