#' @useDynLib anvl, .registration = TRUE, .fixes = "C_"
NULL

## CPU kernels as XLA custom calls ---------------------------------------------
#
# A few computations are run on the CPU by anvl kernels (see `src/`), then used
# by XLA as custom calls. These are mostly reserved for parts of a function that
# XLA compiles slowly, with the best candidates being those that already sit
# behind a fusion boundary anyway (such as a while loop): this way, removing
# them from XLA compilation does not lose any fusion opportunity with their
# consumers.
#
# Kernels are written with Google Highway and so automatically compiled for
# every SIMD instruction set of each CPU architecture, with the best one
# available being chosen by runtime dispatch. Multi-core parallelism uses XLA's own intra-op
# thread pool.
#
# Each such computation is a primitive whose StableHLO rule lowers an R function
# in place with `lower_inline()`. When the kernel applies (see
# `use_cpu_kernel()`), that function calls the kernel with `nv_custom_call()`.
# Otherwise it is an R implementation, so the primitive runs on any platform.

# Registers anvl's kernels with pjrt, each under the custom-call target name
# that its primitive's StableHLO rule emits. pjrt registers each handler with
# any plugin already loaded, and with the CPU plugin when it loads later. When
# anvl is unloaded, pjrt forgets the handlers, but a plugin that already has
# them keeps them.
register_cpu_kernels <- function(pkgname) {
  handlers <- .Call(C_cpu_kernel_handlers)
  for (target in names(handlers)) {
    pjrt::pjrt_register_custom_call(target, list(cpu = handlers[[target]]), .package = pkgname)
  }
}

# Returns TRUE if a primitive with operand `x` should use a CPU kernel. This
# requires that the primitive is being lowered for the CPU and that `x` has a
# data type the kernels are compiled for (f32 or f64). It depends on nothing
# else, because a compiled function must not depend on global state that isn't
# part of the compile cache key. The tests mock this function to compare a
# kernel against the lowering used on other platforms.
use_cpu_kernel <- function(x) {
  identical(current_platform(), "cpu") && as.character(dtype(x)) %in% c("f32", "f64")
}

# Lowers `fn`, an R function built from anvl operations, straight into the
# function we are currently building. `operands` is a list of FuncValues, named
# after `fn`'s arguments. We trace `fn` at the types of those operands, then
# emit its operations in place. Returns one FuncValue for each output of `fn`.
lower_inline <- function(fn, operands) {
  avals <- lapply(operands, \(x) nv_aval(dtype(x), r_shape(x)))
  # We run the same graph passes as jit(). Among other things, they turn scalar
  # constants, such as those made by nv_scalar(), into literals.
  graph <- optimize_graph(trace_fn(fn, avals), optimize = TRUE)
  if (length(graph$constants)) {
    cli_abort("Internal error: a function lowered in place must not capture arrays.")
  }
  env <- HloEnv()
  for (i in seq_along(graph$inputs)) {
    env_add(env, graph$inputs[[i]], operands[[i]])
  }
  lower_graph_calls(graph, env, stablehlo::.current_func())
}
