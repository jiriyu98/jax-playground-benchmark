#ifndef BENCHMARK_JAX_ENVPOOL_HEX_H_
#define BENCHMARK_JAX_ENVPOOL_HEX_H_

#include <array>
#include <cstdint>
#include <utility>

#include "envpool/core/async_envpool.h"
#include "envpool/core/env.h"

namespace benchmark_hex {

constexpr int kSize = 11;
constexpr int kCells = kSize * kSize;
constexpr int kActions = kCells + 1;
constexpr int kDsuNodes = kCells + 2;

class HexEnvFns {
 public:
  static decltype(auto) DefaultConfig() { return MakeDict(); }

  template <typename Config>
  static decltype(auto) StateSpec(const Config&) {
    return MakeDict(
        "obs:observation"_.Bind(Spec<bool>({kSize, kSize, 4})),
        "obs:action_mask"_.Bind(Spec<bool>({kActions})));
  }

  template <typename Config>
  static decltype(auto) ActionSpec(const Config&) {
    return MakeDict("action"_.Bind(Spec<int>({}, {0, kActions - 1})));
  }
};

using HexEnvSpec = EnvSpec<HexEnvFns>;

class HexEnv : public Env<HexEnvSpec> {
 public:
  HexEnv(const Spec& spec, int env_id) : Env<HexEnvSpec>(spec, env_id) {}

  bool IsDone() override { return done_; }

  void Reset() override {
    board_.fill(0);
    step_count_ = 0;
    done_ = false;
    ResetDsu();
    WriteState(0.0f);
  }

  void Step(const Action& action) override {
    float reward = 0.0f;
    int action_id = action["action"_];
    if (action_id == kCells && step_count_ == 1) {
      ApplySwap();
      ++step_count_;
    } else if (action_id >= 0 && action_id < kCells && board_[action_id] == 0) {
      const int color = step_count_ % 2;
      PlaceStone(action_id, color);
      ++step_count_;
      if (HasWon(color)) {
        done_ = true;
        reward = 1.0f;
      }
    } else {
      ++step_count_;
      done_ = true;
      reward = -1.0f;
    }

    // Emit a terminal transition with a fresh board as its next observation.
    // The transition's done flag still cuts PPO's return; the reset board lets
    // the actor sample a legal action on the following call without an extra,
    // ignored EnvPool autoreset step.
    if (done_) {
      board_.fill(0);
      step_count_ = 0;
      ResetDsu();
    }
    WriteState(reward);
    if (done_) {
      done_ = false;
      ResetStepCount();
    }
  }

 private:
  std::array<int8_t, kCells> board_{};
  std::array<std::array<int, kDsuNodes>, 2> parent_{};
  std::array<std::array<uint8_t, kDsuNodes>, 2> rank_{};
  int step_count_{0};
  bool done_{false};

  void ResetDsu() {
    for (int color = 0; color < 2; ++color) {
      for (int node = 0; node < kDsuNodes; ++node) {
        parent_[color][node] = node;
        rank_[color][node] = 0;
      }
    }
  }

  int Find(int color, int node) {
    int root = node;
    while (parent_[color][root] != root) {
      root = parent_[color][root];
    }
    while (parent_[color][node] != node) {
      int next = parent_[color][node];
      parent_[color][node] = root;
      node = next;
    }
    return root;
  }

  void Union(int color, int left, int right) {
    int left_root = Find(color, left);
    int right_root = Find(color, right);
    if (left_root == right_root) return;
    if (rank_[color][left_root] < rank_[color][right_root]) {
      std::swap(left_root, right_root);
    }
    parent_[color][right_root] = left_root;
    if (rank_[color][left_root] == rank_[color][right_root]) {
      ++rank_[color][left_root];
    }
  }

  void ConnectBorder(int color, int index) {
    const int row = index / kSize;
    const int col = index % kSize;
    if (color == 0) {
      if (row == 0) Union(color, index, kCells);
      if (row == kSize - 1) Union(color, index, kCells + 1);
    } else {
      if (col == 0) Union(color, index, kCells);
      if (col == kSize - 1) Union(color, index, kCells + 1);
    }
  }

  template <typename Fn>
  void ForEachNeighbor(int index, Fn&& fn) {
    constexpr int row_delta[6] = {0, 1, -1, 1, -1, 0};
    constexpr int col_delta[6] = {-1, -1, 0, 0, 1, 1};
    const int row = index / kSize;
    const int col = index % kSize;
    for (int neighbor = 0; neighbor < 6; ++neighbor) {
      const int next_row = row + row_delta[neighbor];
      const int next_col = col + col_delta[neighbor];
      if (next_row >= 0 && next_row < kSize && next_col >= 0 &&
          next_col < kSize) {
        fn(next_row * kSize + next_col);
      }
    }
  }

  void PlaceStone(int index, int color) {
    board_[index] = static_cast<int8_t>(color + 1);
    ForEachNeighbor(index, [&](int neighbor) {
      if (board_[neighbor] == color + 1) Union(color, index, neighbor);
    });
    ConnectBorder(color, index);
  }

  void RebuildDsu() {
    ResetDsu();
    for (int index = 0; index < kCells; ++index) {
      if (board_[index] == 0) continue;
      const int color = board_[index] - 1;
      ForEachNeighbor(index, [&](int neighbor) {
        if (neighbor > index && board_[neighbor] == board_[index]) {
          Union(color, index, neighbor);
        }
      });
      ConnectBorder(color, index);
    }
  }

  bool HasWon(int color) {
    return Find(color, kCells) == Find(color, kCells + 1);
  }

  void ApplySwap() {
    int index = 0;
    while (index < kCells && board_[index] == 0) ++index;
    if (index == kCells) {
      done_ = true;
      return;
    }
    const int transposed = (index % kSize) * kSize + (index / kSize);
    const int8_t transferred_color = static_cast<int8_t>(3 - board_[index]);
    board_[index] = 0;
    board_[transposed] = transferred_color;
    RebuildDsu();
  }

  void WriteState(float reward) {
    auto state = Allocate();
    const int current_color = step_count_ % 2;
    for (int index = 0; index < kCells; ++index) {
      const int row = index / kSize;
      const int col = index % kSize;
      const int8_t stone = board_[index];
      state["obs:observation"_](row, col, 0) = stone == current_color + 1;
      state["obs:observation"_](row, col, 1) =
          stone != 0 && stone != current_color + 1;
      state["obs:observation"_](row, col, 2) = current_color == 1;
      state["obs:observation"_](row, col, 3) = step_count_ == 1;
      state["obs:action_mask"_][index] =
          stone == 0;
    }
    state["obs:action_mask"_][kCells] = step_count_ == 1;
    state["reward"_] = reward;
  }
};

using HexEnvPool = AsyncEnvPool<HexEnv>;

}  // namespace benchmark_hex

#endif  // BENCHMARK_JAX_ENVPOOL_HEX_H_
