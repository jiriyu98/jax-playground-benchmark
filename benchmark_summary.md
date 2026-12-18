# JAX, MuJoCo, and VCMI Throughput Benchmarks

## Key findings

- On a GPU, the standalone JAX Hex implementation achieved about **1.47–1.54×** the throughput of PGX Hex. State-parity checks passed. Replacing its vectorized neighbor merge with the `fori_loop` version removed most of the speedup.
- With the initial serial Rust XLA FFI path under the same JAX Mctx search, search throughput matched pure JAX policies and was **2.7%** faster with a 128-unit network and 32 simulations; at a smaller search configuration the gain was **15.4%**.
- Rayon thread-pool Rust matched pure JAX Mctx policies. With 10 or 20 workers at 4,096 roots, throughput was within 2% of pure JAX; four workers were slower at batch 64.
- VCMI-JAX reached about **1.99M `step_raw` decisions/s** with 8,192 batched environments.
- Native VCMI Gym reached about **1,003 aggregate environment steps/s** with 20 asynchronous environments. These results measure different workloads on different hardware, so their ratio is not a like-for-like speedup.
- In the PPO benchmark, network and optimizer updates were the main cost: a full PPO update took about **20.42 seconds**, with the separately measured update phase accounting for about **91%** of rollout-plus-update time.
- On a bundled ant-style model, MJX-JAX reached **770k env steps/s** and MJX-Warp **3.28M env steps/s** at batch 1,024 on an RTX 4060 Ti. At batch 1, native MuJoCo was faster than either GPU backend.

## MuJoCo vs. MJX-JAX vs. MJX-Warp

**Setup:** MuJoCo and `mujoco-mjx` 4.0.1, JAX 0.12.0.1, Warp 1.18.0; single-threaded native stepping on an Intel Core i7-6950X and MJX on a GeForce RTX 4060 Ti (`cuda:0`). The bundled [`models/ant.xml`](models/ant.xml) model has 15 positions, 14 velocities, 8 actuators, 10 bodies, and 14 geoms. It uses a 5 ms timestep, the CG solver with 20 iterations, fixed zero controls, and ground contacts. Each sample advances 100 steps; the table reports the median of 5 samples. MJX executes a vmapped step in a compiled `lax.scan`; compilation and warmup are excluded.

| Batch | Native MuJoCo CPU env steps/s | MJX-JAX env steps/s | MJX-Warp env steps/s | JAX / native | Warp / native |
|---:|---:|---:|---:|---:|---:|
| 1 | 71,829 | 1,070 | 4,764 | 0.01× | 0.07× |
| 64 | 69,210 | 80,901 | 278,993 | 1.17× | 4.03× |
| 256 | 69,165 | 267,682 | 1,014,891 | 3.87× | 14.67× |
| 1,024 | 62,851 | 769,603 | 3,280,888 | 12.24× | 52.20× |

The single-world case is dominated by native MuJoCo's low step latency. MJX's advantage appears with larger batches: at 1,024 worlds, MJX-JAX reaches about **12.2×** and MJX-Warp about **52.2×** the measured native rate. The native side here is a single-threaded serial loop over independent `MjData` instances on CPU, while MJX runs on GPU; this table measures that practical CPU-to-GPU setup and does not isolate backend implementation speed on identical hardware. It also excludes policy inference, resets, observations, and CPU/GPU transfers. Native MuJoCo uses double precision while both MJX backends normally use float32.

## PGX Hex vs. standalone JAX Hex

**Setup:** PGX 2.6.0 and JAX 0.12.0.1 on a GeForce RTX 4060 Ti (`cuda:0`), using an 11×11 board. Both implementations were JIT-compiled and vmapped, initialized with the same random keys, and given the same actions. Each sample timed 100 calls; results are the median of 5 samples.

| Batch | PGX Hex transitions/s | Standalone JAX transitions/s | JAX / PGX |
|---:|---:|---:|---:|
| 1 | 3,481 | 5,576 | 1.60× |
| 64 | 212,471 | 326,582 | 1.54× |
| 256 | 940,365 | 1,384,854 | 1.47× |
| 1,024 | 3,722,317 | 5,525,697 | 1.48× |

The implementations matched on state outputs for swap, illegal actions, both win orientations, and random legal trajectories. This shows that the particular Hex update formulation runs faster on the GPU; CPU throughput was roughly similar. In an ablation, changing the standalone implementation back to the `fori_loop` neighbor merge removed most of its advantage.

## Initial serial Rust Hex FFI inside JAX Mctx search

**Setup:** Measured 2026-12-10 with JAX 0.12.0.1 and Mctx on an Intel Core i7-6950X (10 physical / 20 logical CPU cores). Rust uses rustc 1.75.0; Rayon runs use Rayon 1.10.0. Both variants use the same Flax policy/value network, Mctx PUCT search, seed, and 12-move reachable root batch. JIT compilation and warmup are excluded. The search timer includes model inference, Mctx traversal/backups, and Hex transitions inside the tree; it excludes learner updates and outer game progression. Rust runs through a CPU XLA FFI custom call.

| Environments | Simulations / depth | Hidden size | Pure JAX batch latency | Rust batch latency | Pure JAX simulation slots/s | Rust simulation slots/s | Rust / pure |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4 / 4 | 16 | 17.863 ms | 15.778 ms | 14,332 | 16,225 | 1.132× |
| 16 | 16 / 16 | 64 | 14.369 ms | 12.446 ms | 17,817 | 20,569 | 1.154× |
| 32 | 32 / 32 | 128 | 281.097 ms | 273.837 ms | 3,643 | 3,739 | 1.027× |

All three rows passed exact Mctx action parity and visit-distribution comparison. Repeat counts are 3, 50, and 10 respectively. The larger network and search budget leave less of the total search time in Hex state transitions, so the Rust environment advantage narrows.

The initial serial Rust FFI sweep changes only the environment batch size. It uses 16 simulations, search depth 16, a 64-unit network, 12-move roots, seed 7, and the median of 5 timed repeats.

| Environments | Pure JAX batch latency | Rust batch latency | Pure JAX simulation slots/s | Rust simulation slots/s | Rust / pure |
|---:|---:|---:|---:|---:|---:|
| 64 | 94.138 ms | 89.427 ms | 10,878 | 11,451 | 1.053× |
| 128 | 177.762 ms | 164.527 ms | 11,521 | 12,448 | 1.080× |
| 256 | 358.696 ms | 344.864 ms | 11,419 | 11,877 | 1.040× |
| 512 | 644.646 ms | 618.859 ms | 12,708 | 13,237 | 1.042× |
| 1,024 | 1,104.105 ms | 1,071.589 ms | 14,839 | 15,289 | 1.030× |
| 4,096 | 3,614.991 ms | 3,652.600 ms | 18,129 | 17,942 | 0.990× |

The 64–1,024 sweep used 5 timed repeats; the 4,096 row also used 5. A separate 9-repeat run at 4,096 measured 17,532 pure JAX slots/s and 17,243 serial Rust slots/s. The small difference is within run-to-run variation. Mctx action and visit-distribution parity passed at every batch size.

## Rust Rayon thread pool inside JAX Mctx search

This backend parallelizes the 4,096 (or smaller) independent Hex environment transitions in a Rayon thread pool. Mctx traversal and policy/value inference remain in the JAX CPU computation. The comparison uses the same seeded root states and passes exact Mctx action and visit-distribution parity.

| Environments | Simulations / depth | Hidden size | Rayon workers | Pure JAX latency | Rayon Rust latency | Pure JAX slots/s | Rayon slots/s | Rayon / pure |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4 / 4 | 16 | 4 | 15.472 ms | 20.389 ms | 16,546 | 12,556 | 0.759× |
| 4,096 | 16 / 16 | 64 | 10 | 3,619.785 ms | 3,686.150 ms | 18,105 | 17,779 | 0.982× |
| 4,096 | 16 / 16 | 64 | 20 | 3,706.564 ms | 3,726.928 ms | 17,681 | 17,584 | 0.995× |

The 4,096-run difference is under 2% and changes slightly with worker count. These measurements do not show a clear Rayon advantage over the JAX CPU batch path. Rayon thread-pool startup is excluded; per-search scheduling and XLA FFI state copies are included.

Reproduce the 10-worker 4,096-root run with:

```sh
JAX_PLATFORMS=cpu uv run bench-alphazero-hex \
  --phase search --env-backend both --rust-backend rayon \
  --rust-threads 10 --device cpu --batch-sizes 4096 \
  --simulations 16 --search-depth 16 --hidden-size 64 \
  --root-depth 12 --repeats 5 --seed 7
```

Reproduce the 32-environment, 32-simulation row with:

```sh
JAX_PLATFORMS=cpu uv run bench-alphazero-hex \
  --phase search --env-backend both --device cpu \
  --rust-backend serial \
  --num-envs 32 --simulations 32 --search-depth 32 \
  --hidden-size 128 --root-depth 12 --repeats 10 --seed 7
```

## VCMI-JAX environment throughput

**Setup:** JAX 0.11.2 on a GeForce RTX 4060 Ti, with 8,192 environments and 8 steps per rollout. The benchmark used 1 warm-up and 5 timed runs. Every action was `DEFEND`.

| Case | Throughput | Time per batched step |
|---|---:|---:|
| `env/reset` | 1.47M envs/s | — |
| `env/step_raw` | 1.99M decisions/s | 4.1 ms |
| `env/step_env` | 739.9k decisions/s | 11.1 ms |
| `env/step_env_cached` | 720.4k decisions/s | 11.4 ms |

`step_raw` executes the active army stack’s action and automatically handles war machines. `step_env` executes the attacker’s action, then automatically runs the scripted defender until the next attacker decision. The cached and uncached results differ by only about 2.6%; with 5 timed runs, this does not establish that caching reduces performance.

## Native VCMI Gym scaling

**Setup:** VCMI Gym v15, the `gym/A1.vmap` map, `StupidAI`, and randomized legal actions. The benchmark ran on an Intel Core i7-6950X with 10 physical cores and 62 GiB RAM; the GPUs were idle. Each result used 500 timed steps per sample, 5 repeats, and 30 warm-up steps.

| Mode | Environments | Vector steps/s | Aggregate env steps/s | Resets/s |
|---|---:|---:|---:|---:|
| Direct | 1 | — | 143.36 | 91.80 |
| Async | 1 | 125.17 | 125.17 | 78.76 |
| Async | 2 | 107.34 | 214.68 | 146.79 |
| Async | 4 | 88.77 | 355.07 | 243.16 |
| Async | 8 | 73.64 | 589.13 | 373.50 |
| Async | 12 | 60.96 | 731.53 | 494.47 |
| Async | 16 | 61.81 | 988.96 | 628.46 |
| Async | 20 | 50.16 | 1,003.26 | 660.40 |

Throughput increases with the number of asynchronous environments, but grows by only about **1.4%** from 16 to 20 environments, indicating that scaling is close to saturation on this CPU.

Native VCMI Gym measures the full map environment, including Python/native calls. VCMI-JAX measures batched battle simulation on a GPU. The numerical gap between 1.99M and 1,003 is large, but it is **not** an implementation speedup measured on equivalent workloads.

## VCMI-JAX PPO

**Setup:** `train` preset with 512 environments, rollout length 128, 4 epochs, 16 minibatches, and a CNN with 64 filters and 4 blocks. Each PPO update uses 65,536 rollout transitions and performs 64 gradient steps. The benchmark ran on a GeForce RTX 4060 Ti with JAX 0.11.2, using 1 warm-up and 3 timed runs.

| Case | Result |
|---|---:|
| `ppo/full_step` | 20.42 s/update; about 3.2k env steps/s |
| `ppo/rollout` | 1.78 s; about 36.7k env steps/s |
| `ppo/update` | 18.59 s; about 14.1k transition presentations/s; 3.44 gradient steps/s |

The rollout/update split is estimated from separately timed components: about **8.75% rollout and 91.25% update**. It is not instrumented directly inside the full-step timing, where XLA may fuse or overlap work. Under this configuration, eliminating rollout cost entirely would save roughly 9% of update time; the main bottleneck is network backpropagation and optimizer work, rather than environment simulation. JIT compilation is excluded from the reported throughput; the first compilation of the full PPO graph took about 8 minutes.
