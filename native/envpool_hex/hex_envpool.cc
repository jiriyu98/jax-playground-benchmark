#include "envpool/hex/hex_envpool.h"

#include "envpool/core/py_envpool.h"

using HexEnvSpec = PyEnvSpec<benchmark_hex::HexEnvSpec>;
using HexEnvPool = PyEnvPool<benchmark_hex::HexEnvPool>;

PYBIND11_MODULE(hex_envpool, module) { REGISTER(module, HexEnvSpec, HexEnvPool) }
