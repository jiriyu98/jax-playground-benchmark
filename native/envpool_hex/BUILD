load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "hex_envpool_h",
    hdrs = ["hex_envpool.h"],
    deps = [
        "//envpool/core:async_envpool",
        "//envpool/core:env",
        "//envpool/core:env_spec",
    ],
)

pybind_extension(
    name = "hex_envpool",
    srcs = ["hex_envpool.cc"],
    deps = [
        ":hex_envpool_h",
        "//envpool/core:py_envpool",
    ],
)
