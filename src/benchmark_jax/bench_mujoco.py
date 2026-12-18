"""Compare native MuJoCo, MJX-JAX, and MJX-Warp step throughput."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "ant.xml"
BACKENDS = ("mujoco", "mjx-jax", "mjx-warp")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--batch-sizes", default="1,64,256,1024")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument(
        "--backends",
        default=",".join(BACKENDS),
        help="comma-separated subset of: " + ", ".join(BACKENDS),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="MJX device: auto, cpu, or cuda:N (default: auto)",
    )
    parser.add_argument(
        "--warp-naconmax",
        type=int,
        default=16,
        help="MJX-Warp contact capacity budget per world",
    )
    parser.add_argument(
        "--warp-njmax",
        type=int,
        default=256,
        help="MJX-Warp constraint capacity per world",
    )
    args = parser.parse_args()

    try:
        args.batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    except ValueError as error:
        raise SystemExit("Batch sizes must be comma-separated positive integers.") from error
    if not args.batch_sizes or any(value < 1 for value in args.batch_sizes):
        raise SystemExit("Batch sizes must be positive integers.")
    if args.iterations < 1 or args.repeats < 1 or args.warmup_steps < 0:
        raise SystemExit("Iterations/repeats must be positive; warmup cannot be negative.")
    if args.warp_naconmax < 1 or args.warp_njmax < 1:
        raise SystemExit("MJX-Warp capacities must be positive.")

    args.backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    unknown = sorted(set(args.backends) - set(BACKENDS))
    if unknown or not args.backends:
        raise SystemExit(
            f"Unknown/empty backend list: {unknown or args.backends}. "
            f"Choose from {', '.join(BACKENDS)}."
        )
    if args.device != "auto" and args.device != "cpu" and not args.device.startswith("cuda:"):
        raise SystemExit("--device must be auto, cpu, or cuda:N.")
    if not args.model.is_file():
        raise SystemExit(f"Model file does not exist: {args.model}")
    return args


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _resolve_device(jax: Any, backend: str, requested: str) -> Any:
    if requested == "cpu":
        return jax.devices("cpu")[0]
    if requested.startswith("cuda:"):
        index = int(requested.partition(":")[2])
        devices = jax.devices("cuda")
        if index >= len(devices):
            raise SystemExit(f"Requested {requested}, but visible CUDA devices are {devices}.")
        return devices[index]

    if backend == "mjx-warp":
        cuda_devices = [device for device in jax.devices() if device.platform in ("cuda", "gpu")]
        if cuda_devices:
            return cuda_devices[0]
        return jax.devices("cpu")[0]
    return jax.devices()[0]


def _block(jax: Any, value: Any) -> Any:
    return jax.block_until_ready(value)


def _make_mjx_runner(
    *,
    jax: Any,
    mjx: Any,
    model: Any,
    backend: str,
    batch_size: int,
    iterations: int,
    device: Any,
    warp_naconmax: int,
    warp_njmax: int,
) -> dict[str, Any]:
    impl = "warp" if backend == "mjx-warp" else "jax"
    mjx_model = mjx.put_model(model, impl=impl, device=device)

    # MJX-Warp's naconmax is a capacity across all batched worlds. The CLI
    # exposes a per-world budget so the allocated capacity scales with batch.
    if impl == "warp":
        init_data_fn = lambda _: mjx.make_data(
            model,
            impl=impl,
            device=device,
            naconmax=warp_naconmax * batch_size,
            njmax=warp_njmax,
        )
        # Keep Warp's per-step warning prints out of the timing stream; the
        # returned overflow bitmask is checked after the warmup rollout.
        warp_opt = mjx_model.opt._impl.replace(warn_overflow=0)
        mjx_model = mjx_model.replace(
            opt=mjx_model.opt.replace(_impl=warp_opt)
        )
    else:
        init_data_fn = lambda _: mjx.make_data(model, impl=impl, device=device)

    init_batch = jax.jit(jax.vmap(init_data_fn))
    init_arg = jax.numpy.arange(batch_size, dtype=jax.numpy.int32)
    init_start = time.perf_counter()
    initial_data = init_batch(init_arg)
    _block(jax, initial_data)
    init_seconds = time.perf_counter() - init_start

    def step_batch(data: Any) -> Any:
        return jax.vmap(lambda world: mjx.step(mjx_model, world))(data)

    def rollout(data: Any) -> Any:
        def step(carry: Any, _: Any) -> tuple[Any, None]:
            return step_batch(carry), None

        final_data, _ = jax.lax.scan(step, data, None, length=iterations)
        return final_data

    rollout_batch = jax.jit(rollout)
    compile_start = time.perf_counter()
    compiled_rollout = rollout_batch.lower(initial_data).compile()
    compile_seconds = time.perf_counter() - compile_start

    # MJX-Warp also compiles Warp kernels on first execution.
    warm_start = time.perf_counter()
    state = compiled_rollout(initial_data)
    _block(jax, state)
    warm_seconds = time.perf_counter() - warm_start

    overflow_summary = None
    if impl == "warp":
        from mujoco.mjx.warp import mujoco_warp as mjwarp

        overflow = np.asarray(jax.device_get(state._impl.overflow), dtype=np.int32)
        overflow_flags = int(np.bitwise_or.reduce(overflow.ravel(), initial=0))
        fatal_flags = int(
            mjwarp.OverflowType.ALL
            & ~(mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS)
        )
        if overflow_flags & fatal_flags:
            names = [
                flag.name
                for flag in mjwarp.OverflowType
                if flag.name not in ("NONE", "ALL") and overflow_flags & int(flag)
            ]
            raise RuntimeError(
                "MJX-Warp reported capacity/physics overflow flags: "
                + ", ".join(names)
                + ". Increase Warp capacities or use a model supported by all backends."
            )

        iteration_flags = int(
            mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS
        )
        if overflow_flags & iteration_flags:
            count = int(np.count_nonzero(overflow & iteration_flags))
            overflow_summary = (
                f"solver reached its iteration limit in {count}/{batch_size} "
                "worlds at the end of the warmup rollout"
            )

    return {
        "backend": backend,
        "device": str(device),
        "initial_data": initial_data,
        "rollout": compiled_rollout,
        "init_seconds": init_seconds,
        "compile_seconds": compile_seconds,
        "warm_seconds": warm_seconds,
        "overflow_summary": overflow_summary,
        "jax": jax,
    }


def _run_native(
    *,
    mujoco: Any,
    model: Any,
    batch_size: int,
    iterations: int,
    warmup_steps: int,
) -> float:
    # One independent native MjData per world. MuJoCo's C engine advances each
    # world; this baseline calls it from a serial Python vector loop.
    data = [mujoco.MjData(model) for _ in range(batch_size)]
    for _ in range(warmup_steps):
        for world in data:
            mujoco.mj_step(model, world)

    start = time.perf_counter()
    for _ in range(iterations):
        for world in data:
            mujoco.mj_step(model, world)
    return time.perf_counter() - start


def _run_mjx(runner: dict[str, Any]) -> float:
    jax = runner["jax"]
    start = time.perf_counter()
    state = runner["rollout"](runner["initial_data"])
    _block(jax, state)
    return time.perf_counter() - start


def main() -> None:
    args = _parse_args()

    # JAX's default preallocation can leave too little headroom for Warp's
    # memory pool on 16 GiB cards. Respect an explicit user setting.
    if "mjx-warp" in args.backends:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        try:
            import warp

            warp.config.log_level = warp.LOG_WARNING
        except ImportError:
            pass

    # Keep optional simulator imports out of module import time so `--help`
    # remains useful before installing the benchmark extra.
    try:
        import jax
        import mujoco
        from mujoco import mjx
    except ImportError as error:
        raise SystemExit(
            "MuJoCo benchmark dependencies are missing. Install them with "
            "`uv sync --extra mujoco --extra cuda` (or omit `--extra cuda` for CPU)."
        ) from error

    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    requested_devices = {
        name: _resolve_device(jax, name, args.device)
        for name in args.backends
        if name != "mujoco"
    }
    devices = {str(device) for device in requested_devices.values()}
    if args.device == "auto" and len(devices) > 1:
        print(f"MJX backends selected different default devices: {requested_devices}")

    warp_version = _package_version("warp-lang")
    if "mjx-warp" in args.backends and warp_version == "not installed":
        raise SystemExit("MJX-Warp requires the `warp-lang` optional dependency.")

    print("MuJoCo / MJX throughput benchmark")
    print(
        f"Host: {_cpu_name()} | "
        f"logical CPUs: {os.cpu_count()}"
    )
    print(
        f"Versions: mujoco {_package_version('mujoco')}, "
        f"mujoco-mjx {_package_version('mujoco-mjx')}, "
        f"jax {jax.__version__}, warp-lang {warp_version}"
    )
    device_summary = [
        f"{device} ({getattr(device, 'device_kind', 'unknown')})"
        for device in jax.devices()
    ]
    print(f"JAX default backend: {jax.default_backend()} | devices: {device_summary}")
    print(
        f"Model: {args.model} | nq={model.nq}, nv={model.nv}, nu={model.nu}, "
        f"bodies={model.nbody}, geoms={model.ngeom}, dt={model.opt.timestep:g}s"
    )
    print(
        f"Timing: {args.iterations}-step rollout per sample, "
        f"{args.repeats} repeats (median); native warmup={args.warmup_steps} steps."
    )
    print(
        "MJX rollouts use a vmapped step inside a JIT-compiled lax.scan. MuJoCo "
        "advances independent worlds serially through its native C step API "
        "from Python. Compilation, initialization, and warmup are excluded "
        "from steady-state throughput."
    )
    print()

    headers = (
        f"{'batch':>7}  {'backend':<11}  {'device':<16}  "
        f"{'init s':>8}  {'compile s':>10}  {'warm s':>8}  "
        f"{'env steps/s':>14}  {'µs/env-step':>13}  {'vs MuJoCo':>10}"
    )
    print(headers)
    print("-" * len(headers))

    for batch_size in args.batch_sizes:
        runners: dict[str, dict[str, Any]] = {}
        for backend in args.backends:
            if backend == "mujoco":
                continue
            try:
                runners[backend] = _make_mjx_runner(
                    jax=jax,
                    mjx=mjx,
                    model=model,
                    backend=backend,
                    batch_size=batch_size,
                    iterations=args.iterations,
                    device=requested_devices[backend],
                    warp_naconmax=args.warp_naconmax,
                    warp_njmax=args.warp_njmax,
                )
            except Exception as error:
                raise SystemExit(
                    f"Could not initialize {backend} on batch {batch_size} "
                    f"and device {requested_devices[backend]}: {error}"
                ) from error

        rates: dict[str, float] = {}
        rows: dict[str, dict[str, Any]] = {}
        variants = list(args.backends)
        for repeat in range(args.repeats):
            order = variants if repeat % 2 == 0 else list(reversed(variants))
            for backend in order:
                if backend == "mujoco":
                    duration = _run_native(
                        mujoco=mujoco,
                        model=model,
                        batch_size=batch_size,
                        iterations=args.iterations,
                        warmup_steps=args.warmup_steps,
                    )
                    device = "CPU"
                    setup_values = None
                else:
                    runner = runners[backend]
                    duration = _run_mjx(runner)
                    device = runner["device"]
                    setup_values = (
                        runner["init_seconds"],
                        runner["compile_seconds"],
                        runner["warm_seconds"],
                    )

                rows.setdefault(
                    backend,
                    {"durations": [], "device": device, "setup_values": setup_values},
                )["durations"].append(duration)

        for backend, row in rows.items():
            duration = statistics.median(row["durations"])
            rates[backend] = batch_size * args.iterations / duration

        native_rate = rates.get("mujoco")
        for backend in args.backends:
            row = rows[backend]
            rate = rates[backend]
            setup_values = row["setup_values"]
            setup_text = ("-".rjust(8), "-".rjust(10), "-".rjust(8))
            if setup_values is not None:
                setup_text = tuple(
                    f"{value:>{width}.2f}"
                    for value, width in zip(setup_values, (8, 10, 8))
                )
            ratio_text = "-" if native_rate is None else f"{rate / native_rate:9.2f}x"
            print(
                f"{batch_size:7,d}  {backend:<11}  {row['device']:<16}  "
                f"{setup_text[0]}  {setup_text[1]}  {setup_text[2]}  "
                f"{rate:14,.0f}  "
                f"{1e6 / rate:13.2f}  {ratio_text:>10}"
            )
            if backend != "mujoco" and runners[backend]["overflow_summary"]:
                print(f"        MJX-Warp note: {runners[backend]['overflow_summary']}")
        print()


if __name__ == "__main__":
    main()
