"""EnvPool C++ actor backend for 11x11 Hex."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np


_ROOT = Path(__file__).resolve().parents[2]
_ENVPOOL_VERSION = "v1.2.8"
_ENVPOOL_DIR = _ROOT / ".cache" / f"envpool-{_ENVPOOL_VERSION}"
_BUILD_LOCK = threading.Lock()
_CLASSES = None


def _ensure_envpool_source() -> Path:
    if not (_ENVPOOL_DIR / "MODULE.bazel").exists():
        _ENVPOOL_DIR.parent.mkdir(parents=True, exist_ok=True)
        if _ENVPOOL_DIR.exists():
            shutil.rmtree(_ENVPOOL_DIR)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                _ENVPOOL_VERSION,
                "https://github.com/sail-sg/envpool.git",
                str(_ENVPOOL_DIR),
            ],
            check=True,
        )

    # EnvPool's requirements.txt is generated and ignored by its source repo.
    requirements = _ENVPOOL_DIR / "third_party/pip_requirements/requirements.txt"
    if not requirements.exists():
        shutil.copyfile(
            _ENVPOOL_DIR / "third_party/pip_requirements/requirements-release-lock.txt",
            requirements,
        )

    target = _ENVPOOL_DIR / "envpool/hex"
    source = _ROOT / "native/envpool_hex"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return _ENVPOOL_DIR


def _load_envpool_classes():
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES

    with _BUILD_LOCK:
        if _CLASSES is not None:
            return _CLASSES
        source_dir = _ensure_envpool_source()
        subprocess.run(
            [
                "go",
                "run",
                "github.com/bazelbuild/bazelisk@v1.30.0",
                "build",
                "//envpool/hex:hex_envpool",
                "--compilation_mode=opt",
                "--noshow_progress",
                "--color=no",
            ],
            cwd=source_dir,
            check=True,
        )

        extension_path = source_dir / "bazel-bin/envpool/hex/hex_envpool.so"
        spec = importlib.util.spec_from_file_location("hex_envpool", extension_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load EnvPool extension at {extension_path}")
        extension = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(extension)

        from envpool.python.api import py_env

        spec_type, _, _ = py_env(extension._HexEnvSpec, extension._HexEnvPool)
        _CLASSES = (spec_type, extension._HexEnvPool)
        return _CLASSES


class EnvPoolHexActorEnv:
    """Batch adapter that matches the Sebulba actor environment interface."""

    def __init__(self, num_envs: int, seed: int, num_threads: int = 0):
        spec_type, pool_type = _load_envpool_classes()
        config = spec_type.gen_config(
            num_envs=num_envs,
            batch_size=num_envs,
            max_num_players=1,
            seed=seed,
            num_threads=min(num_envs, num_threads or (os.cpu_count() or 1)),
        )
        self._pool = pool_type(spec_type(config))
        self._env_ids = np.arange(num_envs, dtype=np.int32)
        self._action_keys = self._pool._action_keys
        self._state_keys = self._pool._state_keys

    def _receive(self):
        return dict(zip(self._state_keys, self._pool._recv(), strict=True))

    def reset_batch(self, batch_size: int, seed: int):
        del seed  # EnvPool seeds each actor's environments at pool creation.
        if batch_size != self._env_ids.size:
            raise ValueError("reset batch size must match the EnvPool size")
        self._pool._reset(self._env_ids)
        state = self._receive()
        return {
            "observation": state["obs:observation"],
            "action_mask": state["obs:action_mask"],
        }

    @staticmethod
    def observe_batch(state):
        observations = np.asarray(state["observation"], dtype=np.float32).reshape(
            (state["observation"].shape[0], -1)
        )
        return observations, np.asarray(state["action_mask"], dtype=np.bool_)

    def step_batch(self, state, actions):
        del state  # EnvPool owns the latest state; actions are sent as a full batch.
        action_values = {
            "env_id": self._env_ids,
            "players.env_id": self._env_ids,
            "action": np.array(actions, dtype=np.int32, copy=True, order="C"),
        }
        self._pool._send([action_values[key] for key in self._action_keys])
        next_state = self._receive()
        observation = {
            "observation": next_state["obs:observation"],
            "action_mask": next_state["obs:action_mask"],
        }
        rewards = np.asarray(next_state["reward"], dtype=np.float32).reshape((-1,))
        dones = np.asarray(
            next_state["done"] | next_state["trunc"], dtype=np.bool_
        ).reshape((-1,))
        return observation, rewards, dones

    @staticmethod
    def reset_done(state, dones, seed):
        # The C++ Hex env emits a reset board alongside the terminal transition,
        # so no additional pool reset call is needed.
        del dones, seed
        return state

    def close(self):
        del self._pool
