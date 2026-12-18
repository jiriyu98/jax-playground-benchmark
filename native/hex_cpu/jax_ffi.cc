#include <cstdint>
#include <cstring>
#include <vector>

#include "xla/ffi/api/ffi.h"

using HexStepBatch = void (*)(
    size_t batch_size,
    const int32_t* actions,
    int8_t* boards,
    uint32_t* step_counts,
    uint8_t* terminated,
    int32_t* parents,
    uint8_t* ranks,
    float* rewards,
    uint8_t* dones,
    uint8_t* observations,
    uint8_t* legal_masks);

extern "C" void hex_step_batch(size_t, const int32_t*, int8_t*, uint32_t*,
                               uint8_t*, int32_t*, uint8_t*, float*, uint8_t*,
                               uint8_t*, uint8_t*);
extern "C" void hex_step_batch_parallel(size_t, const int32_t*, int8_t*,
                                        uint32_t*, uint8_t*, int32_t*, uint8_t*,
                                        float*, uint8_t*, uint8_t*, uint8_t*);

namespace ffi = xla::ffi;

ffi::Error HexStepImpl(
    HexStepBatch step_batch,
    ffi::BufferR1<ffi::S32> actions,
    ffi::BufferR2<ffi::S8> boards,
    ffi::BufferR1<ffi::U32> step_counts,
    ffi::BufferR1<ffi::U8> terminated,
    ffi::BufferR3<ffi::S32> parents,
    ffi::BufferR3<ffi::U8> ranks,
    ffi::Result<ffi::BufferR2<ffi::S8>> next_boards,
    ffi::Result<ffi::BufferR1<ffi::U32>> next_step_counts,
    ffi::Result<ffi::BufferR1<ffi::U8>> next_terminated,
    ffi::Result<ffi::BufferR3<ffi::S32>> next_parents,
    ffi::Result<ffi::BufferR3<ffi::U8>> next_ranks,
    ffi::Result<ffi::BufferR1<ffi::F32>> rewards,
    ffi::Result<ffi::BufferR4<ffi::U8>> observations,
    ffi::Result<ffi::BufferR2<ffi::U8>> legal_masks) {
  const size_t batch_size = static_cast<size_t>(boards.dimensions()[0]);
  const size_t board_elements = batch_size * 121;
  const size_t set_elements = batch_size * 2 * 123;

  std::memcpy(next_boards->typed_data(), boards.typed_data(), board_elements);
  std::memcpy(next_step_counts->typed_data(), step_counts.typed_data(),
              batch_size * sizeof(uint32_t));
  std::memcpy(next_terminated->typed_data(), terminated.typed_data(), batch_size);
  std::memcpy(next_parents->typed_data(), parents.typed_data(),
              set_elements * sizeof(int32_t));
  std::memcpy(next_ranks->typed_data(), ranks.typed_data(), set_elements);

  std::vector<uint8_t> dones(batch_size);
  step_batch(
      batch_size, actions.typed_data(), next_boards->typed_data(),
      next_step_counts->typed_data(), next_terminated->typed_data(),
      next_parents->typed_data(), next_ranks->typed_data(),
      rewards->typed_data(), dones.data(), observations->typed_data(),
      legal_masks->typed_data());
  return ffi::Error::Success();
}

ffi::Error HexStepParallel(
    ffi::BufferR1<ffi::S32> actions,
    ffi::BufferR2<ffi::S8> boards,
    ffi::BufferR1<ffi::U32> step_counts,
    ffi::BufferR1<ffi::U8> terminated,
    ffi::BufferR3<ffi::S32> parents,
    ffi::BufferR3<ffi::U8> ranks,
    ffi::Result<ffi::BufferR2<ffi::S8>> next_boards,
    ffi::Result<ffi::BufferR1<ffi::U32>> next_step_counts,
    ffi::Result<ffi::BufferR1<ffi::U8>> next_terminated,
    ffi::Result<ffi::BufferR3<ffi::S32>> next_parents,
    ffi::Result<ffi::BufferR3<ffi::U8>> next_ranks,
    ffi::Result<ffi::BufferR1<ffi::F32>> rewards,
    ffi::Result<ffi::BufferR4<ffi::U8>> observations,
    ffi::Result<ffi::BufferR2<ffi::U8>> legal_masks) {
  return HexStepImpl(
      hex_step_batch_parallel, actions, boards, step_counts, terminated, parents,
      ranks, next_boards, next_step_counts, next_terminated, next_parents,
      next_ranks, rewards, observations, legal_masks);
}

ffi::Error HexStepSerial(
    ffi::BufferR1<ffi::S32> actions,
    ffi::BufferR2<ffi::S8> boards,
    ffi::BufferR1<ffi::U32> step_counts,
    ffi::BufferR1<ffi::U8> terminated,
    ffi::BufferR3<ffi::S32> parents,
    ffi::BufferR3<ffi::U8> ranks,
    ffi::Result<ffi::BufferR2<ffi::S8>> next_boards,
    ffi::Result<ffi::BufferR1<ffi::U32>> next_step_counts,
    ffi::Result<ffi::BufferR1<ffi::U8>> next_terminated,
    ffi::Result<ffi::BufferR3<ffi::S32>> next_parents,
    ffi::Result<ffi::BufferR3<ffi::U8>> next_ranks,
    ffi::Result<ffi::BufferR1<ffi::F32>> rewards,
    ffi::Result<ffi::BufferR4<ffi::U8>> observations,
    ffi::Result<ffi::BufferR2<ffi::U8>> legal_masks) {
  return HexStepImpl(
      hex_step_batch, actions, boards, step_counts, terminated, parents, ranks,
      next_boards, next_step_counts, next_terminated, next_parents, next_ranks,
      rewards, observations, legal_masks);
}

auto HexStepBinding() {
  return ffi::Ffi::Bind()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S8>>()
        .Arg<ffi::BufferR1<ffi::U32>>()
        .Arg<ffi::BufferR1<ffi::U8>>()
        .Arg<ffi::BufferR3<ffi::S32>>()
        .Arg<ffi::BufferR3<ffi::U8>>()
        .Ret<ffi::BufferR2<ffi::S8>>()
        .Ret<ffi::BufferR1<ffi::U32>>()
        .Ret<ffi::BufferR1<ffi::U8>>()
        .Ret<ffi::BufferR3<ffi::S32>>()
        .Ret<ffi::BufferR3<ffi::U8>>()
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR4<ffi::U8>>()
        .Ret<ffi::BufferR2<ffi::U8>>();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(hex_step, HexStepParallel, HexStepBinding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    hex_step_serial, HexStepSerial, HexStepBinding());
