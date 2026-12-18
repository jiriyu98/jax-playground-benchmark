# Hex environment and RL throughput benchmarks

Benchmarks for comparing PGX Hex transitions with a standalone JAX Hex
implementation, and PPO/AlphaZero training throughput across Anakin and
Sebulba execution layouts. PGX itself is JAX-backed, so its environment
benchmark measures API and implementation choices rather than comparing JAX
with a different execution framework.

## Run

With [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run bench-hex
```

### Run the PGX vs Pure JAX Hex benchmark on an NVIDIA GPU

On a Linux server with Git, `uv`, and an NVIDIA driver that supports CUDA 13
(for example, a GeForce RTX 5090), run this from a shell. It clones the repo,
installs the locked Python 3.12 dependencies with CUDA support, checks PGX and
Pure JAX state parity, and measures both implementations on the first visible
GPU:

```sh
git clone https://github.com/jiriyu98/jax-playground-benchmark.git && cd jax-playground-benchmark && uv sync --python 3.12 --extra cuda && CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --python 3.12 bench-hex --batch-sizes 1,64,256,1024,8192 --iterations 100 --repeats 5
```

`bench-hex` reports PGX and Pure JAX transitions per second and their ratio for
each batch size. Set `CUDA_VISIBLE_DEVICES` to the server's GPU index if the
5090 is not GPU 0. The command requires `uv` to be installed; `uv` can download
Python 3.12 if it is not already available.

By default, `bench-hex` uses one JAX device. To shard each batch across all
local GPUs visible to JAX, add `--pmap` and expose the GPUs you want to use:

```sh
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --python 3.12 bench-hex --pmap --batch-sizes 1,64,256,1024,8192 --iterations 100 --repeats 5
```

For example, set `CUDA_VISIBLE_DEVICES=0,1` before that command to use those two
GPUs. Pmap requires equal per-GPU batch sizes, so a requested batch is rounded
up to the next multiple of the GPU count. The output shows `requested/actual`
batch size and environments per device; throughput uses the actual number of
transitions across all devices.

Pmap is not guaranteed to be faster. This benchmark times one batched
`env.step` per host call and includes dispatch overhead. At the same total
batch size, pmap gives each GPU a smaller slice, and the extra multi-GPU
dispatch cost can outweigh parallel execution. To compare aggregate scaling,
keep the per-GPU batch size constant; for example, compare batch 8,192 on one
GPU with batch 16,384 on two GPUs.

To select the CPU when a GPU is available:

```sh
JAX_PLATFORMS=cpu uv run bench-hex
```

For Python 3.11+ and an NVIDIA GPU with a CUDA 13 capable driver, install the
CUDA-enabled JAX plugin instead:

```sh
uv sync --extra cuda
uv run bench-hex
```

## MuJoCo, MJX-JAX, and MJX-Warp throughput

Install the optional MuJoCo backends (and CUDA JAX on an NVIDIA GPU):

```sh
uv sync --extra mujoco --extra cuda
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run bench-mujoco
```

The benchmark uses the bundled contact-rich quadruped model in
[`models/ant.xml`](models/ant.xml). To change batch sizes and timing length:

```sh
uv run bench-mujoco --batch-sizes 1,64,256,1024 --iterations 100 --repeats 5
```

It reports aggregate environment steps per second and microseconds per step for
the native MuJoCo C simulator, vmapped/JIT-compiled MJX-JAX, and MJX-Warp. Model
loading, MJX data setup, compilation, and warmup are outside steady-state
throughput and shown in separate columns. MJX uses a compiled `lax.scan` rollout;
states stay on the selected JAX device between steps. The native baseline
advances independent `MjData` instances serially on the CPU through the Python
bindings. The `vs MuJoCo` column is therefore a practical CPU-serial versus
selected-device comparison, not a same-device kernel-only comparison. The
benchmark does not include policy inference, environment reset, observation
construction, or CPU/GPU transfer.

Use `--device cpu` or `--device cuda:0` to select where MJX runs. `--backends`
can select a subset, for example `--backends mujoco,mjx-jax`. MJX-Warp requires
the Warp optional dependency installed by the `mujoco` extra; GPU execution is
recommended for throughput comparisons. The model and solver settings are
shared, though native MuJoCo uses double precision by default and both MJX
backends normally use float32.

Measured on 2026-11-26 with MuJoCo/MJX 4.0.1, JAX 0.12.0.1, Warp 1.18.0, an
Intel Core i7-6950X, and an RTX 4060 Ti (`cuda:0`):

| Environments | MuJoCo CPU env steps/s | MJX-JAX env steps/s | MJX-Warp env steps/s | JAX / MuJoCo | Warp / MuJoCo |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 71,829 | 1,070 | 4,764 | 0.01× | 0.07× |
| 64 | 69,210 | 80,901 | 278,993 | 1.17× | 4.03× |
| 256 | 69,165 | 267,682 | 1,014,891 | 3.87× | 14.67× |
| 1,024 | 62,851 | 769,603 | 3,280,888 | 12.24× | 52.20× |

The batch-one result favors native MuJoCo; with this model, the GPU backends
pull ahead as the batch grows. These ratios include the serial native CPU
baseline, so they are not a claim about a same-device engine-only speedup. The
full setup and caveats are recorded in [`benchmark_summary.md`](benchmark_summary.md).

Or choose batch sizes and timing length:

```sh
uv run bench-hex --batch-sizes 1,64,256,1024 --iterations 100 --repeats 5
```

The script JIT-compiles and warms each batched step before timing it. It reports
transitions per second for PGX's public `Hex.step` and the standalone JAX
implementation. Inputs are batches of legal, reachable game states. A parity
check covers a non-diagonal swap, illegal actions, both win orientations, and
random reachable states before timings are printed. It compares every state
field, including observations, rewards, and legal-action masks.

Compilation time is excluded. The throughput includes device execution and the
host cost of dispatching each compiled batch call. Results depend on JAX,
XLA, PGX, board size, batch size, and the selected device. The default board
size is 11, matching `pgx.Hex()`.

## What this measures

Each timed call advances a batch of independent games by one action. This makes
batch size explicit and is useful for comparing vectorized environment
throughput. It does not measure complete-episode throughput or policy
inference. By default the script uses JAX's default device; pass `--pmap` to
shard the batch across all local GPUs visible to JAX.

## Plain-language benchmark walkthrough

The benchmark compares these two compiled functions:

```python
import jax
from pgx.hex import Hex
from benchmark_jax import pure_hex

pgx_env = Hex(size=11)          # pgx.hex.Hex
pure_env = pure_hex.Hex(size=11)  # standalone JAX Hex

pgx_step = jax.jit(jax.vmap(pgx_env.step))
pure_jax_step = jax.jit(jax.vmap(pure_env.step))
```

Both sides use the environment object's `.init(key)`, `.step(state, action)`,
and `.observe(state)` interface. One calls PGX's `Hex.step`; the other calls
`pure_hex.Hex.step`. The implementations differ, so the benchmark first checks
that they produce identical game states.

For each batch, the benchmark:

1. Initializes PGX and pure JAX environments with the same random keys.
2. Applies the same legal actions to both and compares their state fields. The
   checks cover swapping after a non-diagonal move, illegal actions, wins in
   both orientations, and rewards.
3. Compiles and warms both functions, then repeatedly steps the batch and waits
   for device work to finish before recording each time.
4. Computes transitions per second as `batch size × calls ÷ median elapsed time`.

This measures the full public PGX `env.step` against the full pure JAX `step`,
including legal-action handling, board updates, terminal states, rewards, and
observations. A `1.5×` result means about 50% more transitions per second at
the same device and batch size.

## Single-step environment throughput by parallel env count

Each batch advances independent Hex environments by one action. The table
reports environment transitions per second for the full PGX or pure JAX
`env.step`, without policy inference or PPO updates. Only the parallel
environment count changes between rows.

Measured on 2026-11-14 on a GeForce RTX 4060 Ti (physical GPU 1, exposed to JAX
as `cuda:0`), with 11×11 Hex, 100 batched calls per sample, and the median of
5 samples. Compilation and warmup are excluded.

| Parallel envs | PGX transitions/s | Pure JAX transitions/s | Pure JAX / PGX |
| ---: | ---: | ---: | ---: |
| 1 | 3,638 | 5,191 | 1.43× |
| 64 | 234,049 | 335,154 | 1.43× |
| 256 | 856,271 | 1,291,816 | 1.51× |
| 1,024 | 3,793,140 | 5,645,840 | 1.49× |
| 8,192 | 28,006,965 | 40,943,530 | 1.46× |

Reproduce with:

```sh
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run bench-hex --batch-sizes 1,64,256,1024,8192 --iterations 100 --repeats 5
```

## PPO benchmark: Anakin vs Sebulba

`bench-ppo-hex` runs the same self-play PPO learner in two execution layouts:

- **Anakin:** JAX runs the environment rollout and PPO updates in compiled
  scans on one device. Compare the `pgx` and `pure` JAX environment backends.
- **Sebulba:** CPU actor workers run the environment and JAX policy inference;
  a separate device runs PPO updates. `envpool` is a C++ Hex environment built
  against EnvPool, while `rust` is the standalone Rust actor backend. `pgx` and
  `pure` can also run as JAX CPU actor environments.

The actor/learner scheduling follows Stoix's PPO Sebulba path: each actor has
its own bounded rollout queue and parameter queue, carries one bootstrap step
between batches, and can collect while the learner processes another actor
batch. The PPO learner update is shared with this repo's Anakin implementation
so the architecture comparison keeps the Hex policy and optimizer the same.
The port is based on [Stoix commit 8fff19c](https://github.com/EdanToledo/Stoix/tree/8fff19c94a478c1e1ff75fbf10396d488aa25d70).

EnvPool uses 11×11 Hex. Its C++ extension is built on first use from EnvPool
v1.2.8 and cached under `.cache/`. The build needs Go, Bazelisk (downloaded by
Go on first build), and a C++ toolchain. EnvPool's Python extra currently
requires Python 3.12 or newer.

Install the CUDA and EnvPool extras, then run both layouts with matching PPO
settings:

```sh
uv sync --extra cuda --extra sebulba

uv run bench-ppo-hex \
  --architecture anakin --backends pgx,pure \
  --device gpu:0 --num-envs 64 --rollout-length 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 \
  --updates-per-chunk 2 --repeats 5

uv run bench-ppo-hex \
  --architecture sebulba --backends envpool \
  --actor-device cpu --learner-device gpu:1 --num-actors 2 \
  --num-envs 64 --rollout-length 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 \
  --updates-per-chunk 2 --repeats 5
```

`transitions/s` counts rollout transitions passed to PPO per second; the
Sebulba run also prints actor-generated transitions/s, actor rollout time,
learner update-cycle time, and mean policy staleness. The first EnvPool run
includes the one-time C++ build, but the measured training rate excludes
compilation and warmup. Use the same environment count, rollout length, model,
PPO settings, and number of training updates when comparing rates. These PPO
numbers include policy inference and learner work, unlike the single-step
environment benchmark above.

### Anakin PPO throughput by parallel env count

The following sweep changes only `--num-envs`. All runs use 11×11 Hex,
rollout length 32, two PPO epochs, four minibatches, hidden size 128, two
updates per chunk, and five timed repeats. The rollout batch per PPO update is
`parallel envs × 32`; each measured chunk contains two updates. Compilation
and warmup are excluded.

Measured on 2026-11-14 on a GeForce RTX 4060 Ti (physical GPU 1, exposed to JAX
as `cuda:0`).

| Parallel envs | Transitions per PPO update | PGX Anakin transitions/s | Pure JAX Anakin transitions/s |
| ---: | ---: | ---: | ---: |
| 1 | 32 | 8,984 | 12,084 |
| 64 | 2,048 | 358,832 | 575,654 |
| 256 | 8,192 | 1,167,592 | 1,642,817 |
| 1,024 | 32,768 | 2,676,141 | 3,305,871 |

Reproduce with:

```sh
for envs in 1 64 256 1024; do
  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    uv run bench-ppo-hex --architecture anakin --backends pgx,pure \
    --device gpu:0 --num-envs "$envs" --rollout-length 32 \
    --update-epochs 2 --minibatches 4 --hidden-size 128 \
    --updates-per-chunk 2 --repeats 5
done
```

### Initial PPO result

One run on 2026-11-13 with two GeForce RTX 4060 Ti GPUs used 64 environments,
32-step rollouts, two PPO epochs, four minibatches, a 128-unit hidden layer,
and ten learner updates. Anakin ran on `cuda:0`; Sebulba used `cuda:1` for the
learner and CPU actors. Rates exclude compilation and warmup.

| Layout | Actor environment | Actor inference | Transitions/s |
| --- | --- | --- | ---: |
| Anakin | PGX JAX | `cuda:0` | 345,650 |
| Anakin | pure JAX | `cuda:0` | 569,396 |
| Sebulba | pure JAX on CPU | CPU | 8,146 |
| Sebulba | EnvPool C++ | CPU | 10,899 |

This first Sebulba harness is much slower end to end than Anakin, and EnvPool
was about 1.34× faster than the JAX CPU actor backend in this setup. That is
the useful comparison here: the same PPO learner with two different CPU actor
environments. These are throughput measurements, not a policy-quality
evaluation; the printed training `win rate` is not an evaluation against a
fixed opponent.

## Hex AlphaZero benchmark

`bench-alphazero-hex` trains the same Hex policy/value network with Mctx's PUCT
search. Self-play stores each position, its MCTS visit distribution, and the
eventual winner from the player-to-move perspective. The learner minimizes
policy cross-entropy and value error on the newly generated game batch.
This benchmark uses online batches and does not keep a historical replay
buffer, so it measures the self-play/search and learner pipeline rather than
AlphaZero training quality.

The default `--env-backend pure` uses the standalone JAX Hex implementation.
`--env-backend rust` keeps Mctx and the Flax policy/value network in JAX, but
routes Hex state transitions through a Rust CPU XLA FFI call. This backend
currently requires 11×11 Hex and `--device cpu`. The Rust and pure JAX states
are checked against each other, including legal moves, the pie swap, terminal
states, observations, and rewards. Its `--rust-backend` can select the serial
FFI loop or a Rayon thread pool; Rayon is the default, and
`--rust-threads` controls its worker count (zero selects available CPUs). The
PPO Rust actor wrapper still uses its separate ctypes interface.

The default `--search-backend jax` uses Mctx's JAX PUCT implementation. The
optional `--search-backend warp` keeps the JAX Hex transition and Flax
policy/value network, while Warp kernels perform PUCT tree traversal and
visit/value backup through JAX FFI. Leaf expansion (Hex step plus network
evaluation), the learner, and game batching still run in JAX. Sebulba actors
run the self-play pipeline on the selected actor device, then send completed
games to the separate learner. The PPO-only EnvPool C++ actor backend cannot
be called from inside a search tree.

To compare pure JAX Hex and Rust Hex under the **same Mctx search**, use the
search-only phase. It warms both variants, searches the same seeded batch of
reachable positions, checks that their Mctx actions and visit distributions
match, and reports search batch latency and MCTS simulation slots/s. Network
inference, tree traversal, and Hex transitions are timed; learner updates and
outer self-play game progression are excluded. Rust uses the CPU custom call,
so keep both runs on CPU:

```sh
JAX_PLATFORMS=cpu uv run bench-alphazero-hex \
  --phase search --env-backend both --device cpu \
  --size 11 --num-envs 32 --simulations 32 --search-depth 32 \
  --hidden-size 128 --root-depth 12 --repeats 20 --seed 7
```

The Rust FFI shim is built on first use and needs Cargo plus a C++ compiler.
Use `--env-backend pure` or `--env-backend rust` to time one implementation.
The full self-play/learner pipeline remains available with
`--phase pipeline`; Rust pipeline runs also require `--device cpu`.

Install Warp and compare the two search backends with identical settings and
seed:

```sh
uv sync --extra cuda --extra warp

uv run bench-alphazero-hex \
  --architecture anakin --search-backend jax --device gpu:0 \
  --size 11 --num-envs 32 --simulations 32 --search-depth 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 --iterations 5 --seed 0

uv run bench-alphazero-hex \
  --architecture anakin --search-backend warp --device gpu:0 \
  --size 11 --num-envs 32 --simulations 32 --search-depth 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 --iterations 5 --seed 0
```

Pipeline-mode rates cover self-play and learner work, so they include
Warp/JAX handoff and are not isolated tree-search timings. Search-only mode
reports the warmed Mctx search batch latency and simulation slots/s directly.
Each pipeline training position is one Hex decision state followed by one
move, so positions and environment steps have the same count there.

An MCTS simulation slot is one configured simulation for one environment lane
in a batched search. The count is `search rounds × batch size × simulations`.
Finished games still occupy lanes until the rest of the static batch finishes,
so their slots are counted too. Slots describe scheduled search work; they are
not unique tree nodes or extra Hex environment steps. Small simulation budgets
may emphasize FFI overhead more than tree-search work.

### Initial search-only CPU comparison: pure JAX vs serial Rust FFI

Measured on 2026-12-10 on an Intel Core i7-6950X (10 physical / 20 logical cores)
with JAX 0.12.0.1, rustc 1.75.0, and Rayon 1.10.0.
Both sides use JAX Mctx, the same initialized policy/value network, seed, and
reachable root positions. The reported time is the median of repeated compiled
search calls; JIT compilation and warmup are excluded. Network inference,
Mctx traversal/backup, and environment transitions inside the tree are
included. Both variants run on CPU.

| Environments | Simulations / depth | Hidden size | Pure JAX search batch | Serial Rust search batch | Pure JAX slots/s | Serial Rust slots/s | Rust / pure |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4 / 4 | 16 | 17.863 ms | 15.778 ms | 14,332 | 16,225 | 1.132× |
| 16 | 16 / 16 | 64 | 14.369 ms | 12.446 ms | 17,817 | 20,569 | 1.154× |
| 32 | 32 / 32 | 128 | 281.097 ms | 273.837 ms | 3,643 | 3,739 | 1.027× |

All three configurations passed Mctx action and visit-distribution parity. In the
larger search, network evaluation and tree traversal dominate, so the Rust
environment produces a smaller overall gain. The 64-root configuration used
3 repeats; the 16-root and 32-root rows used 50 and 10. Reproduce a row with
`--phase search --env-backend both --rust-backend serial --device cpu`, its
listed environment, simulation/depth and network settings, plus
`--root-depth 12 --seed 7` and the corresponding repeat count.

### Initial batch sweep: serial Rust FFI

This sweep holds the search and network settings fixed while changing only
the number of parallel Hex roots. It ran on the same CPU with 16 simulations
and depth 16, a 64-unit network, 12-move roots, seed 7, and 5 timed repeats.

| Environments | Pure JAX batch latency | Rust batch latency | Pure JAX slots/s | Rust slots/s | Rust / pure |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 94.138 ms | 89.427 ms | 10,878 | 11,451 | 1.053× |
| 128 | 177.762 ms | 164.527 ms | 11,521 | 12,448 | 1.080× |
| 256 | 358.696 ms | 344.864 ms | 11,419 | 11,877 | 1.040× |
| 512 | 644.646 ms | 618.859 ms | 12,708 | 13,237 | 1.042× |
| 1,024 | 1,104.105 ms | 1,071.589 ms | 14,839 | 15,289 | 1.030× |
| 4,096 | 3,614.991 ms | 3,652.600 ms | 18,129 | 17,942 | 0.990× |

Mctx actions and visit distributions matched at every batch size. Larger
batches increase slot throughput for both environments. Rust is 3–8% faster
through batch 1,024; at 4,096 the rates are within 2%, with pure JAX slightly
ahead. A separate 9-repeat run showed the same small difference (17,532 pure
JAX slots/s; 17,243 serial Rust slots/s), so treat it as effectively even.
These rows use the original serial Rust FFI path. Reproduce the sweep with:

```sh
JAX_PLATFORMS=cpu uv run bench-alphazero-hex \
  --phase search --env-backend both --device cpu \
  --rust-backend serial \
  --batch-sizes 64,128,256,512,1024,4096 \
  --simulations 16 --search-depth 16 --hidden-size 64 \
  --root-depth 12 --repeats 5 --seed 7
```

### Rayon thread-pool experiments

The Rust Rayon backend parallelizes independent environment transitions within
each Mctx recurrent step. Mctx itself and the policy/value network remain in
JAX. These runs use the same 11×11 Hex rules, CPU device, and seeded roots;
action and visit-distribution parity passed.

| Environments | Simulations / depth | Hidden size | Rust workers | Pure JAX batch | Rayon Rust batch | Pure JAX slots/s | Rayon slots/s | Rayon / pure |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 4 / 4 | 16 | 4 | 15.472 ms | 20.389 ms | 16,546 | 12,556 | 0.759× |
| 4,096 | 16 / 16 | 64 | 10 | 3,619.785 ms | 3,686.150 ms | 18,105 | 17,779 | 0.982× |
| 4,096 | 16 / 16 | 64 | 20 | 3,706.564 ms | 3,726.928 ms | 17,681 | 17,584 | 0.995× |

At 4,096 roots, the 10- and 20-worker runs are effectively tied with pure JAX;
the total search-time difference is smaller than the run-to-run variation.
Four workers were slower at batch 64. Rayon scheduling and FFI state copies
are included in these end-to-end search timings, so keep the serial and Rayon
results as separate implementation points.

Reproduce the 4,096-root, 10-worker run with:

```sh
JAX_PLATFORMS=cpu uv run bench-alphazero-hex \
  --phase search --env-backend both --rust-backend rayon \
  --rust-threads 10 --device cpu --batch-sizes 4096 \
  --simulations 16 --search-depth 16 --hidden-size 64 \
  --root-depth 12 --repeats 5 --seed 7
```

Initial single-run measurements on an RTX 4060 Ti used 11×11 Hex, 16
environments, a 64-unit network, one learner epoch, four minibatches, and seed
7. They cover the full pipeline, not isolated kernel timings:

| Simulations / depth | Batches | Backend | MCTS sim slots/s | Hex env steps/s |
| --- | ---: | --- | ---: | ---: |
| 4 / 16 | 8 | JAX | 55,173 | 12,241 |
| 4 / 16 | 8 | Warp | 50,404 | 11,183 |
| 32 / 32 | 4 | JAX | 21,122 | 590 |
| 32 / 32 | 4 | Warp | 15,157 | 418 |

For the 4-simulation pair, both backends generated the same 13,376 positions
and reported the same final learner losses. At 32 simulations the game
trajectories differed slightly (6,675 JAX positions, 6,622 Warp positions).
These initial numbers suggest Warp is slower in this hybrid implementation;
repeat runs and larger environment batches are needed before drawing a firm
conclusion.

For a matched Anakin/Sebulba comparison, keep the board, total environment
count, MCTS simulations, search depth, network, learner settings, and number
of batches the same:

```sh
uv run bench-alphazero-hex \
  --architecture anakin --device gpu:0 \
  --num-envs 64 --simulations 32 --search-depth 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 \
  --iterations 5

uv run bench-alphazero-hex \
  --architecture sebulba --actor-device cpu --learner-device gpu:1 \
  --num-actors 2 --num-envs 64 --simulations 32 --search-depth 32 \
  --update-epochs 2 --minibatches 4 --hidden-size 128 \
  --iterations 5
```

The report includes trained and generated Hex env steps/s, MCTS simulation
slots/s, and—under Sebulba—policy staleness. PPO transitions/s and AlphaZero
Hex env steps/s both count environment moves, but they are not equal compute
budgets: each AlphaZero move also runs the configured number of MCTS
simulations. Compare the same algorithm across architectures, and use MCTS
simulation slots/s to account for AlphaZero search work.

### Initial PPO/AlphaZero comparison

One matched run used 11×11 Hex, 16 environments, a 64-unit hidden layer, one
learner epoch, four minibatches, and three learner iterations. Anakin ran on
`cuda:0`; Sebulba used two CPU actors and a learner on `cuda:1`. PPO used
122-step rollouts. AlphaZero ran four MCTS simulations per position with a
search depth of 16 and trained on completed games.

| Algorithm | Layout | Training env steps/s | MCTS sim slots/s |
| --- | --- | ---: | ---: |
| PPO | Anakin | 253,576 | — |
| PPO | Sebulba | 3,116 | — |
| AlphaZero | Anakin | 10,072 | 44,766 |
| AlphaZero | Sebulba | 1,090 | 4,850 |

PPO trained on 5,856 transitions in each timed run. AlphaZero trained on 5,083
Anakin env steps and 5,101 Sebulba env steps; the game lengths vary. These
figures compare the four requested setups at similar sample counts. They are
specific to this hardware and configuration. In this run, the Anakin layout
had higher sample throughput for both algorithms. AlphaZero's env steps/s
should not be read as an equal-work comparison with PPO because each step
also runs four MCTS simulations.
