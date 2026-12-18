"""A standalone JAX Hex environment with the same API as ``pgx.hex.Hex``."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp


class GameState(NamedTuple):
    """PGX-compatible internal Hex state."""

    step_count: jax.Array = jnp.int32(0)
    board: jax.Array = jnp.zeros((11 * 11,), dtype=jnp.int32)
    terminated: jax.Array = jnp.bool_(False)

    @property
    def color(self):
        return self.step_count % 2


_STATE_DATA_FIELDS = (
    "current_player",
    "observation",
    "rewards",
    "terminated",
    "truncated",
    "legal_action_mask",
    "_step_count",
    "_player_order",
    "_x",
)


@dataclass(frozen=True)
class State:
    """Hex state with the same field names and ``replace`` API as PGX."""

    current_player: jax.Array = field(default_factory=lambda: jnp.int32(0))
    observation: jax.Array = field(
        default_factory=lambda: jnp.zeros((11, 11, 2), dtype=jnp.bool_)
    )
    rewards: jax.Array = field(default_factory=lambda: jnp.float32([0.0, 0.0]))
    terminated: jax.Array = field(default_factory=lambda: jnp.bool_(False))
    truncated: jax.Array = field(default_factory=lambda: jnp.bool_(False))
    legal_action_mask: jax.Array = field(
        default_factory=lambda: jnp.ones((11 * 11 + 1,), dtype=jnp.bool_).at[-1].set(False)
    )
    _step_count: jax.Array = field(default_factory=lambda: jnp.int32(0))
    _player_order: jax.Array = field(default_factory=lambda: jnp.array([0, 1], dtype=jnp.int32))
    _x: GameState = field(default_factory=GameState)

    def replace(self, **updates):
        """Return a new state with selected fields replaced, like PGX states."""
        return replace(self, **updates)

    @property
    def env_id(self) -> str:
        return "hex"


jax.tree_util.register_dataclass(
    State,
    data_fields=_STATE_DATA_FIELDS,
    meta_fields=(),
)


def _legal_action_mask(game_state: GameState) -> jax.Array:
    """Mark empty cells legal and allow swap only on the second turn."""
    return jnp.append(game_state.board == 0, game_state.step_count == 1)


def _game_observe(
    game_state: GameState, player_color: jax.Array, size: int
) -> jax.Array:
    board = jax.lax.select(
        player_color == game_state.color, game_state.board, -game_state.board
    )
    board = board.reshape((size, size))
    my_stones = board > 0
    opponent_stones = board < 0
    ones = jnp.ones_like(my_stones)
    color_plane = player_color * ones
    swap_plane = (game_state.step_count == 1) * ones
    return jnp.stack(
        (my_stones, opponent_stones, color_plane, swap_plane), axis=2
    ).astype(jnp.bool_)


def _neighbours(action: jax.Array, size: int):
    row = action // size
    col = action % size
    rows = jnp.array([row, row + 1, row - 1, row + 1, row - 1, row])
    cols = jnp.array([col - 1, col - 1, col, col, col + 1, col + 1])
    inside = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
    # Invalid entries use index zero and are ignored by the `inside` mask.
    indices = jnp.where(inside, rows * size + cols, 0)
    return indices, inside


def _game_step(game_state: GameState, action: jax.Array, size: int) -> GameState:
    """Apply one legal Hex move or the pie-rule swap."""
    board_size = size * size

    def place_stone() -> GameState:
        stone_id = action + 1
        board = game_state.board.at[action].set(stone_id)

        # Find the six neighboring cells and their group IDs.
        neighbour_indices, inside = _neighbours(action, size)
        neighbour_ids = board[neighbour_indices]

        # Compare every board cell with all six neighbors at once:
        # (board_size, 1) broadcasts against (1, 6) to make a comparison table.
        joins_group = jnp.any(
            inside[None, :]
            & (neighbour_ids[None, :] > 0)
            & (board[:, None] == neighbour_ids[None, :]),
            axis=1,
        )
        # Relabel every cell in a friendly group touching the new stone.
        # Then flip signs so the next player sees their own groups as positive.
        board = jnp.where(joins_group, stone_id, board) * -1
        next_state = GameState(
            step_count=game_state.step_count + 1,
            board=board,
            terminated=jnp.bool_(False),
        )

        top, bottom = jax.lax.cond(
            next_state.color == 0,
            lambda: (board[::size], board[size - 1 :: size]),
            lambda: (board[:size], board[-size:]),
        )
        target_id = board[action]
        has_won = jnp.any(top == target_id) & jnp.any(bottom == target_id)
        return next_state._replace(terminated=has_won)

    def swap_stone() -> GameState:
        index = jnp.nonzero(game_state.board, size=1)[0][0]
        row, col = index // size, index % size
        transposed_index = col * size + row
        stone_id = transposed_index + 1
        board = game_state.board.at[index].set(0).at[transposed_index].set(stone_id)
        return game_state._replace(
            step_count=game_state.step_count + 1,
            board=board * -1,
        )

    return jax.lax.cond(action != board_size, place_stone, swap_stone)


def _game_rewards(game_state: GameState) -> jax.Array:
    winning_rewards = jnp.ones((2,), dtype=jnp.float32).at[game_state.color].set(-1.0)
    return jax.lax.select(
        game_state.terminated,
        winning_rewards,
        jnp.zeros((2,), dtype=jnp.float32),
    )


class Hex:
    """Standalone JAX Hex environment matching the public PGX ``Hex`` API."""

    def __init__(self, *, size: int = 11):
        assert isinstance(size, int)
        self.size = size

    def init(self, key: jax.Array) -> State:
        """Initialize a game from a JAX PRNG key."""
        player_order = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)[
            jax.random.bernoulli(key).astype(jnp.int32)
        ]
        game_state = GameState(board=jnp.zeros((self.size * self.size,), dtype=jnp.int32))
        state = State(
            current_player=player_order[game_state.color],
            observation=jnp.zeros((self.size, self.size, 2), dtype=jnp.bool_),
            rewards=jnp.zeros((2,), dtype=jnp.float32),
            terminated=jnp.bool_(False),
            truncated=jnp.bool_(False),
            legal_action_mask=_legal_action_mask(game_state),
            _step_count=jnp.int32(0),
            _player_order=player_order,
            _x=game_state,
        )
        return state.replace(observation=self.observe(state))

    def step(self, state: State, action: jax.Array, key=None) -> State:
        """Advance one action, matching ``pgx.core.Env.step`` semantics."""
        del key  # Hex does not use a random key during a move.
        illegal_action = ~state.legal_action_mask[action]
        current_player = state.current_player

        def advance() -> State:
            next_game_state = _game_step(state._x, action, self.size)
            return state.replace(
                current_player=state._player_order[next_game_state.color],
                legal_action_mask=_legal_action_mask(next_game_state),
                terminated=next_game_state.terminated,
                rewards=_game_rewards(next_game_state)[state._player_order],
                _step_count=state._step_count + 1,
                _x=next_game_state,
            )

        def keep_finished_state() -> State:
            return state.replace(rewards=jnp.zeros_like(state.rewards))

        next_state = jax.lax.cond(
            state.terminated | state.truncated,
            keep_finished_state,
            advance,
        )

        def punish_illegal_action() -> State:
            rewards = jnp.ones_like(next_state.rewards).at[current_player].set(-1.0)
            return next_state.replace(rewards=rewards, terminated=jnp.bool_(True))

        next_state = jax.lax.cond(
            illegal_action,
            punish_illegal_action,
            lambda: next_state,
        )
        next_state = jax.lax.cond(
            next_state.terminated,
            lambda: next_state.replace(
                legal_action_mask=jnp.ones_like(next_state.legal_action_mask)
            ),
            lambda: next_state,
        )
        return next_state.replace(observation=self.observe(next_state))

    def observe(self, state: State, player_id: jax.Array | None = None) -> jax.Array:
        """Return the observation for the current player or a specified player."""
        if player_id is None:
            player_id = state.current_player
        player_color = jax.lax.select(
            player_id == state.current_player,
            state._x.color,
            1 - state._x.color,
        )
        observation = _game_observe(state._x, player_color, self.size)
        return jax.lax.stop_gradient(observation)

    @property
    def id(self) -> str:
        return "hex"

    @property
    def version(self) -> str:
        return "v0"

    @property
    def num_players(self) -> int:
        return 2

    @property
    def num_actions(self) -> int:
        return self.size * self.size + 1

    @property
    def observation_shape(self) -> tuple[int, int, int]:
        return self.size, self.size, 4
