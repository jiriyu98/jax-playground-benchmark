"""Batched Hex actor environment backed by a native Rust shared library."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

BOARD_SIZE = 11
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
NUM_ACTIONS = NUM_CELLS + 1
OBSERVATION_SIZE = NUM_CELLS * 4
DSU_NODES = NUM_CELLS + 2
_JAX_FFI_TARGET = "benchmark_jax_rust_hex_step_v1"
_JAX_FFI_SERIAL_TARGET = "benchmark_jax_rust_hex_step_serial_v1"
_JAX_FFI_LIBRARY = None
_RUST_LIBRARY = None
_JAX_FFI_REGISTERED = False


@dataclass
class RustHexState:
    boards: np.ndarray
    step_counts: np.ndarray
    terminated: np.ndarray
    parents: np.ndarray
    ranks: np.ndarray
    observations: np.ndarray
    legal_masks: np.ndarray


class RustHexMctxState(NamedTuple):
    """Batched Rust Hex state exposed through JAX's CPU FFI."""

    current_player: object
    observation: object
    rewards: object
    terminated: object
    truncated: object
    legal_action_mask: object
    player_order: object
    boards: object
    step_counts: object
    parents: object
    ranks: object


def _as_ptr(array, ctype):
    return array.ctypes.data_as(ctypes.POINTER(ctype))


class RustHexEnv:
    """Hex implementation for Sebulba CPU actors, using disjoint-set connectivity."""

    num_actions = NUM_ACTIONS

    def __init__(self, size: int = BOARD_SIZE):
        if size != BOARD_SIZE:
            raise ValueError("the Rust Hex backend currently supports only 11x11 boards")
        self.size = size
        self._library = self._load_library()
        self._configure_library()

    @staticmethod
    def _load_library():
        project_root = Path(__file__).resolve().parents[2]
        crate_dir = project_root / "native" / "hex_cpu"
        library_path = crate_dir / "target" / "release" / "libhex_cpu.so"
        source_files = (
            crate_dir / "src" / "lib.rs",
            crate_dir / "Cargo.toml",
            crate_dir / "Cargo.lock",
        )
        if not library_path.exists() or any(
            source.stat().st_mtime > library_path.stat().st_mtime
            for source in source_files
        ):
            subprocess.run(
                ["cargo", "build", "--release"],
                cwd=crate_dir,
                check=True,
            )
        return ctypes.CDLL(str(library_path))

    def _configure_library(self):
        i8_ptr = ctypes.POINTER(ctypes.c_int8)
        u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        u32_ptr = ctypes.POINTER(ctypes.c_uint32)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)
        f32_ptr = ctypes.POINTER(ctypes.c_float)
        self._library.hex_init_batch.argtypes = [
            ctypes.c_size_t,
            ctypes.c_uint64,
            i8_ptr,
            u32_ptr,
            u8_ptr,
            i32_ptr,
            u8_ptr,
            u8_ptr,
            u8_ptr,
        ]
        self._library.hex_init_batch.restype = None
        self._library.hex_step_batch.argtypes = [
            ctypes.c_size_t,
            i32_ptr,
            i8_ptr,
            u32_ptr,
            u8_ptr,
            i32_ptr,
            u8_ptr,
            f32_ptr,
            u8_ptr,
            u8_ptr,
            u8_ptr,
        ]
        self._library.hex_step_batch.restype = None

    @staticmethod
    def _allocate_state(batch_size):
        return RustHexState(
            boards=np.zeros((batch_size, NUM_CELLS), dtype=np.int8),
            step_counts=np.zeros((batch_size,), dtype=np.uint32),
            terminated=np.zeros((batch_size,), dtype=np.uint8),
            parents=np.zeros((batch_size, 2, DSU_NODES), dtype=np.int32),
            ranks=np.zeros((batch_size, 2, DSU_NODES), dtype=np.uint8),
            observations=np.zeros(
                (batch_size, BOARD_SIZE, BOARD_SIZE, 4), dtype=np.uint8
            ),
            legal_masks=np.zeros((batch_size, NUM_ACTIONS), dtype=np.uint8),
        )

    def reset_batch(self, batch_size: int, seed: int) -> RustHexState:
        state = self._allocate_state(batch_size)
        self._library.hex_init_batch(
            batch_size,
            seed,
            _as_ptr(state.boards, ctypes.c_int8),
            _as_ptr(state.step_counts, ctypes.c_uint32),
            _as_ptr(state.terminated, ctypes.c_uint8),
            _as_ptr(state.parents, ctypes.c_int32),
            _as_ptr(state.ranks, ctypes.c_uint8),
            _as_ptr(state.observations, ctypes.c_uint8),
            _as_ptr(state.legal_masks, ctypes.c_uint8),
        )
        return state

    @staticmethod
    def observe_batch(state: RustHexState):
        observations = state.observations.reshape((len(state.boards), -1)).astype(
            np.float32
        )
        return observations, state.legal_masks.astype(np.bool_)

    def step_batch(self, state: RustHexState, actions):
        actions = np.ascontiguousarray(actions, dtype=np.int32)
        rewards = np.zeros((len(actions),), dtype=np.float32)
        dones = np.zeros((len(actions),), dtype=np.uint8)
        self._library.hex_step_batch(
            len(actions),
            _as_ptr(actions, ctypes.c_int32),
            _as_ptr(state.boards, ctypes.c_int8),
            _as_ptr(state.step_counts, ctypes.c_uint32),
            _as_ptr(state.terminated, ctypes.c_uint8),
            _as_ptr(state.parents, ctypes.c_int32),
            _as_ptr(state.ranks, ctypes.c_uint8),
            _as_ptr(rewards, ctypes.c_float),
            _as_ptr(dones, ctypes.c_uint8),
            _as_ptr(state.observations, ctypes.c_uint8),
            _as_ptr(state.legal_masks, ctypes.c_uint8),
        )
        return state, rewards, dones.astype(np.bool_)

    def reset_done(self, state: RustHexState, dones, seed: int):
        indices = np.flatnonzero(dones)
        if indices.size == 0:
            return state
        reset = self.reset_batch(int(indices.size), seed)
        for field in RustHexState.__dataclass_fields__:
            getattr(state, field)[indices] = getattr(reset, field)
        return state


def _load_jax_ffi_library():
    """Build and load the typed XLA FFI shim around the Rust step function."""
    global _JAX_FFI_LIBRARY, _RUST_LIBRARY
    if _JAX_FFI_LIBRARY is not None:
        return _JAX_FFI_LIBRARY

    project_root = Path(__file__).resolve().parents[2]
    crate_dir = project_root / "native" / "hex_cpu"
    _RUST_LIBRARY = RustHexEnv._load_library()
    ffi_library_path = crate_dir / "target" / "release" / "libhex_cpu_ffi.so"
    source_path = crate_dir / "jax_ffi.cc"
    rust_library_path = crate_dir / "target" / "release" / "libhex_cpu.so"
    if (
        not ffi_library_path.exists()
        or ffi_library_path.stat().st_mtime
        < max(source_path.stat().st_mtime, rust_library_path.stat().st_mtime)
    ):
        import jax

        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-Wno-attributes",
                "-Wno-return-type",
                "-shared",
                "-fPIC",
                "-I",
                jax.ffi.include_dir(),
                str(source_path),
                "-L",
                str(crate_dir / "target" / "release"),
                "-Wl,--no-as-needed",
                "-lhex_cpu",
                f"-Wl,-rpath,{crate_dir / 'target' / 'release'}",
                "-o",
                str(ffi_library_path),
            ],
            cwd=crate_dir,
            check=True,
        )
    import ctypes

    _JAX_FFI_LIBRARY = ctypes.CDLL(str(ffi_library_path))
    return _JAX_FFI_LIBRARY


class RustMctxHexEnv:
    """JAX-facing Rust Hex backend for Mctx searches on CPU."""

    num_actions = NUM_ACTIONS
    size = BOARD_SIZE

    def __init__(
        self, size: int = BOARD_SIZE, threads: int = 0, backend: str = "rayon"
    ):
        global _JAX_FFI_REGISTERED
        if size != BOARD_SIZE:
            raise ValueError("the Rust Hex backend currently supports only 11x11 boards")
        if threads < 0:
            raise ValueError("thread count must be zero (automatic) or positive")
        if backend not in ("serial", "rayon"):
            raise ValueError("backend must be 'serial' or 'rayon'")
        import jax

        library = _load_jax_ffi_library()
        self.backend = backend
        if backend == "rayon":
            _RUST_LIBRARY.hex_init_thread_pool.argtypes = [ctypes.c_size_t]
            _RUST_LIBRARY.hex_init_thread_pool.restype = ctypes.c_size_t
            self.num_threads = int(_RUST_LIBRARY.hex_init_thread_pool(threads))
            if threads and self.num_threads != threads:
                raise RuntimeError(
                    f"the Rust Hex thread pool is already configured for {self.num_threads} threads"
                )
            self.target = _JAX_FFI_TARGET
        else:
            self.num_threads = 1
            self.target = _JAX_FFI_SERIAL_TARGET
        if not _JAX_FFI_REGISTERED:
            jax.ffi.register_ffi_target(
                _JAX_FFI_TARGET,
                jax.ffi.pycapsule(library.hex_step),
                platform="cpu",
                api_version=1,
            )
            jax.ffi.register_ffi_target(
                _JAX_FFI_SERIAL_TARGET,
                jax.ffi.pycapsule(library.hex_step_serial),
                platform="cpu",
                api_version=1,
            )
            _JAX_FFI_REGISTERED = True

    def init_batch(self, keys):
        import jax
        import jax.numpy as jnp

        batch_size = keys.shape[0]
        seat_swapped = jax.vmap(jax.random.bernoulli)(keys)
        player_order = jnp.where(
            seat_swapped[:, None],
            jnp.array([1, 0], dtype=jnp.int32),
            jnp.array([0, 1], dtype=jnp.int32),
        )
        boards = jnp.zeros((batch_size, NUM_CELLS), dtype=jnp.int8)
        step_counts = jnp.zeros((batch_size,), dtype=jnp.uint32)
        terminated = jnp.zeros((batch_size,), dtype=jnp.uint8)
        parents = jnp.broadcast_to(
            jnp.arange(DSU_NODES, dtype=jnp.int32),
            (batch_size, 2, DSU_NODES),
        )
        ranks = jnp.zeros((batch_size, 2, DSU_NODES), dtype=jnp.uint8)
        observation = jnp.zeros(
            (batch_size, BOARD_SIZE, BOARD_SIZE, 4), dtype=jnp.bool_
        )
        legal_action_mask = jnp.concatenate(
            (
                jnp.ones((batch_size, NUM_CELLS), dtype=jnp.bool_),
                jnp.zeros((batch_size, 1), dtype=jnp.bool_),
            ),
            axis=1,
        )
        return RustHexMctxState(
            current_player=player_order[:, 0],
            observation=observation,
            rewards=jnp.zeros((batch_size, 2), dtype=jnp.float32),
            terminated=terminated.astype(jnp.bool_),
            truncated=jnp.zeros((batch_size,), dtype=jnp.bool_),
            legal_action_mask=legal_action_mask,
            player_order=player_order,
            boards=boards,
            step_counts=step_counts,
            parents=parents,
            ranks=ranks,
        )

    def step_batch_jax(self, state: RustHexMctxState, actions):
        import jax
        import jax.numpy as jnp

        batch_size = actions.shape[0]
        result_shapes = (
            jax.ShapeDtypeStruct((batch_size, NUM_CELLS), jnp.int8),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint32),
            jax.ShapeDtypeStruct((batch_size,), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size, 2, DSU_NODES), jnp.int32),
            jax.ShapeDtypeStruct((batch_size, 2, DSU_NODES), jnp.uint8),
            jax.ShapeDtypeStruct((batch_size,), jnp.float32),
            jax.ShapeDtypeStruct(
                (batch_size, BOARD_SIZE, BOARD_SIZE, 4), jnp.uint8
            ),
            jax.ShapeDtypeStruct((batch_size, NUM_ACTIONS), jnp.uint8),
        )
        call = jax.ffi.ffi_call(self.target, result_shapes)
        (
            boards,
            step_counts,
            terminated,
            parents,
            ranks,
            player_rewards,
            observation,
            legal_mask,
        ) = call(
            actions.astype(jnp.int32),
            state.boards,
            state.step_counts,
            state.terminated.astype(jnp.uint8),
            state.parents,
            state.ranks,
        )

        actor = state.current_player
        player_ids = jnp.arange(2, dtype=jnp.int32)[None, :]
        win_rewards = jnp.where(player_ids == actor[:, None], 1.0, -1.0)
        illegal_rewards = jnp.where(player_ids == actor[:, None], -1.0, 1.0)
        rewards = jnp.where(
            (player_rewards > 0)[:, None],
            win_rewards,
            jnp.where(
                (player_rewards < 0)[:, None],
                illegal_rewards,
                jnp.zeros((batch_size, 2), dtype=jnp.float32),
            ),
        )
        next_terminated = terminated.astype(jnp.bool_)
        return RustHexMctxState(
            current_player=jnp.take_along_axis(
                state.player_order,
                (step_counts % 2).astype(jnp.int32)[:, None],
                axis=1,
            )[:, 0],
            observation=observation.astype(jnp.bool_),
            rewards=rewards,
            terminated=next_terminated,
            truncated=jnp.zeros((batch_size,), dtype=jnp.bool_),
            legal_action_mask=legal_mask.astype(jnp.bool_),
            player_order=state.player_order,
            boards=boards,
            step_counts=step_counts,
            parents=parents,
            ranks=ranks,
        )
