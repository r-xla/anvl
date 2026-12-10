# Changelog

## anvl (development version)

### Breaking changes

- [`prim_custom_gradient()`](https://r-xla.github.io/anvl/dev/reference/prim_custom_gradient.md)
  takes a forward pass as `forward`, which returns the result and
  `residuals` that `rule` receives, instead of a
  [`rule_pullback()`](https://r-xla.github.io/anvl/dev/reference/rule_pullback.md)
  as `rule`, whose backward pass closed over what the forward pass
  computed.
- Batch axes now come last to have consistent col-major semantics
  everywhere. This includes: matrix multiplication, Cholesky
  decomposition, triangular solves, convolutions, scans, and top-k
  operations.
- Random draws fill a shape in column-major order.
- `NULL` (and so [`c()`](https://rdrr.io/r/base/c.html)) is no longer a
  shape; constructors that infer one default to `shape = "auto"`. Write
  the shape of a scalar as
  [`shp()`](https://r-xla.github.io/anvl/dev/reference/shp.md)
  ([\#552](https://github.com/r-xla/anvl/issues/552)).
- `Shape()` is no longer exported; use
  [`shp()`](https://r-xla.github.io/anvl/dev/reference/shp.md).
- The `"reverse"` rule of a primitive is renamed to `"pullback"`.
- `nv_save()`, `nv_read()`, `nv_serialize()` and `nv_unserialize()` are
  removed. Save arrays with
  [`saveRDS()`](https://rdrr.io/r/base/readRDS.html), or with the
  {safetensors} package to exchange them with other frameworks (see
  below).

### Features

- New
  [`pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)
  and
  [`value_and_pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)
  differentiate in forward mode: `pushforward(f)(x)` is the pushforward
  of `f` at `x`, which takes a tangent of the arguments to that of the
  result.
- New
  [`jacobian()`](https://r-xla.github.io/anvl/dev/reference/jacobian.md)
  computes the Jacobian of a function, in reverse or forward mode
  (`mode`), and
  [`hessian()`](https://r-xla.github.io/anvl/dev/reference/hessian.md)
  its Hessian, forward-over-reverse.
- New
  [`nv_head()`](https://r-xla.github.io/anvl/dev/reference/nv_head.md)
  and
  [`nv_tail()`](https://r-xla.github.io/anvl/dev/reference/nv_head.md)
  keep the first or last elements of an array along its leading axes, as
  [`utils::head()`](https://rdrr.io/r/utils/head.html) and
  [`utils::tail()`](https://rdrr.io/r/utils/head.html) do.
  [`head()`](https://rdrr.io/r/utils/head.html) and
  [`tail()`](https://rdrr.io/r/utils/head.html) now work on anvl arrays
  too ([\#708](https://github.com/r-xla/anvl/issues/708)).
- New
  [`nv_split_rng_states()`](https://r-xla.github.io/anvl/dev/reference/nv_split_rng_states.md)
  splits `n` random states off a random state.
- New [`shp()`](https://r-xla.github.io/anvl/dev/reference/shp.md)
  creates a shape vector from its axis sizes: `shp(2, 3)`, or
  [`shp()`](https://r-xla.github.io/anvl/dev/reference/shp.md) for a
  scalar.
- New
  [`skip_if_no_plugin()`](https://r-xla.github.io/anvl/dev/reference/skip_if_no_plugin.md)
  skips a test when no PJRT plugin is available, as on CRAN. The new
  “Depending on anvl” article explains its use.
- New
  [`prim_optimization_barrier()`](https://r-xla.github.io/anvl/dev/reference/prim_optimization_barrier.md)
  and
  [`nv_optimization_barrier()`](https://r-xla.github.io/anvl/dev/reference/nv_optimization_barrier.md)
  which allow to prevent optimizations from moving computations across
  it.
- New
  [`pullback()`](https://r-xla.github.io/anvl/dev/reference/pullback.md)
  and
  [`value_and_pullback()`](https://r-xla.github.io/anvl/dev/reference/pullback.md)
  differentiate in reverse mode: `pullback(f)(x)` is the pullback of `f`
  at `x`, which takes a cotangent of the result to those of the
  arguments.
- Elementwise primitives such as
  [`prim_add()`](https://r-xla.github.io/anvl/dev/reference/prim_add.md)
  now broadcast scalars.
- Experimental: new
  [`vectorize()`](https://r-xla.github.io/anvl/dev/reference/vectorize.md)
  maps a function over axes of its arguments (`in_axes`, `out_axes`, by
  default the last axis), in the spirit of
  [`base::Vectorize()`](https://rdrr.io/r/base/Vectorize.html).
- [`prim_qr()`](https://r-xla.github.io/anvl/dev/reference/prim_qr.md),
  [`prim_lu()`](https://r-xla.github.io/anvl/dev/reference/prim_lu.md),
  [`prim_svd()`](https://r-xla.github.io/anvl/dev/reference/prim_svd.md)
  and
  [`prim_eigh()`](https://r-xla.github.io/anvl/dev/reference/prim_eigh.md),
  and with them
  [`nv_qr()`](https://r-xla.github.io/anvl/dev/reference/nv_qr.md),
  [`nv_svd()`](https://r-xla.github.io/anvl/dev/reference/nv_svd.md) and
  [`nv_eigh()`](https://r-xla.github.io/anvl/dev/reference/nv_eigh.md),
  take a batch of matrices, whose batch axes trail them, as
  [`prim_chol()`](https://r-xla.github.io/anvl/dev/reference/prim_chol.md)
  and
  [`prim_triangular_solve()`](https://r-xla.github.io/anvl/dev/reference/prim_triangular_solve.md)
  already do.
- [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  and
  [`pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)
  differentiate a batched Cholesky or LU decomposition or triangular
  solve.
- [`safetensors::safe_save_file()`](https://mlverse.github.io/safetensors/reference/safe_save_file.html)
  writes `AnvlArray`s, and
  `safetensors::safe_load_file(framework = "anvl")` reads them.
- The `"quickr"` backend accepts a raw payload in
  [`nv_array()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md).
- Experimental:
  [`AnvlBackend()`](https://r-xla.github.io/anvl/dev/reference/AnvlBackend.md),
  [`register_backend()`](https://r-xla.github.io/anvl/dev/reference/register_backend.md)
  and the new
  [`register_rule_type()`](https://r-xla.github.io/anvl/dev/reference/register_rule_type.md)
  let a package add a backend, with its own rules for the primitives.
- Experimental: new
  [`nv_custom_call()`](https://r-xla.github.io/anvl/dev/reference/nv_custom_call.md)
  /
  [`prim_custom_call()`](https://r-xla.github.io/anvl/dev/reference/prim_custom_call.md)
  call an XLA FFI handler registered with
  [`pjrt::pjrt_register_custom_call()`](https://r-xla.github.io/pjrt/reference/pjrt_register_custom_call.html).
  The new “Custom Calls” and “Custom Calls on CUDA” articles show how to
  write one.

### Bug fixes

- Inside [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md),
  an R value that a function wrapped by
  [`with_dtypes()`](https://r-xla.github.io/anvl/dev/reference/with_dtypes.md)
  returns takes the wrapper’s default data types, not those of the
  enclosing trace.
- A missing value (`NA_real_`, `NA_integer_`, `NA`) passed to a jitted
  function or an operation as an R scalar, or written in a traced body,
  behaves as in
  [`nv_array()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  at the data type it takes, instead of being refused with a
  self-contradictory error. An `NA` in an R array passed to a jitted
  function is now reported at `i32` too.
- An empty `wrt` in
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md),
  [`value_and_gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  and
  [`graph_gradient()`](https://r-xla.github.io/anvl/dev/reference/graph_gradient.md)
  differentiates with respect to no argument, rather than all of them.
- `nv_array(byrow = TRUE)` refuses data that does not fill `shape`
  instead of recycling it, and keeps the values of a
  [`bit64::integer64`](https://bit64.r-lib.org/reference/bit64-package.html).
- An array that a branch of
  [`nv_if()`](https://r-xla.github.io/anvl/dev/reference/nv_if.md), the
  body of
  [`nv_while()`](https://r-xla.github.io/anvl/dev/reference/nv_while.md)
  or a function differentiated by
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  closes over now counts toward the device
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) detects,
  as it already did for the jitted function itself.
- [`as_raw()`](https://r-xla.github.io/anvl/dev/reference/as_raw.md) of
  a `"quickr"` array returns the bytes of its data type, in row-major
  order with `row_major = TRUE`.
- The `"quickr"` backend accepts a device given as a string, `"cpu"`.
- A static argument of
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) that is
  an `AbstractArray` reaches the function as that value, instead of
  becoming an input of the program that the call does not supply.

### Performance

- Constructing `AnvlArray`s from R objects is now more efficient.
- The generated XLA programs are more efficient, especially around
  flattening operations.
- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  is up to 6x faster on CPU for large samples, with the same values: an
  optimisation barrier stops XLA computing the random draws again for
  each of their consumers.
- [`nv_sample()`](https://r-xla.github.io/anvl/dev/reference/nv_sample.md)
  is up to 3x faster on CPU for large samples, with the same values: an
  optimisation barrier keeps the random draws out of the gather kernel,
  where they could not be vectorised.

## anvl 0.6.0

### Breaking changes

- `transform_gradient()` is renamed to
  [`graph_gradient()`](https://r-xla.github.io/anvl/dev/reference/graph_gradient.md).
- `prim_rng_bit_generator()` is replaced by
  [`prim_sample_bits()`](https://r-xla.github.io/anvl/dev/reference/prim_sample_bits.md).
- The RNG state is now handled by {anvl} itself and RNG states no longer
  have to be passed around. This comes with functions such as
  [`nv_set_seed()`](https://r-xla.github.io/anvl/dev/reference/nv_set_seed.md).
  See the random numbers article for more details.

### Features

- [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) takes XLA
  options for the pjrt backend, `xla_options`, which apply to that
  function’s compiles only.
- `AnvlArray`s can now be serialized.
- New
  [`nv_bool()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md),
  `nv_int{8,16,32,64}()`, `nv_uint{8,16,32,64}()`,
  [`nv_float32()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md)
  and
  [`nv_float64()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md)
  create an array of the data type in their name.
- New functions for the binomial distribution: `nv_{d,p,q}binom()`.
- New functions for the exponential distribution: `nv_{d,p,q}exp()`.
- A side effects mechanism was added to anvl, which drives the RNG
  handling and provides a basis for more side effects in the future. See
  the side effects section of the internals article for more details.
- Registering custom classes that can be (un-)flattened is now supported
  via
  [`pjrt::register_tree_node()`](https://r-xla.github.io/pjrt/reference/register_tree_node.html).
- Bugfix:
  [`nv_cumsum()`](https://r-xla.github.io/anvl/dev/reference/nv_cumsum.md),
  [`nv_cumprod()`](https://r-xla.github.io/anvl/dev/reference/nv_cumprod.md),
  [`nv_cummax()`](https://r-xla.github.io/anvl/dev/reference/nv_cummax.md),
  [`nv_cummin()`](https://r-xla.github.io/anvl/dev/reference/nv_cummin.md),
  [`nv_extract_diag()`](https://r-xla.github.io/anvl/dev/reference/nv_extract_diag.md),
  [`nv_trace()`](https://r-xla.github.io/anvl/dev/reference/nv_trace.md)
  and
  [`nv_quantile()`](https://r-xla.github.io/anvl/dev/reference/nv_quantile.md)
  now accept an array with a size-0 axis;
  [`nv_quantile()`](https://r-xla.github.io/anvl/dev/reference/nv_quantile.md)
  reducing over one is an informative error.
- New
  [`prim_custom_gradient()`](https://r-xla.github.io/anvl/dev/reference/prim_custom_gradient.md)
  computes a value with one function and differentiates it with another.
  A `rule_reverse()` with a forward pass can take the place of the
  latter, so that the backward pass reads what the forward pass
  computed.
- [`prim_scatter()`](https://r-xla.github.io/anvl/dev/reference/prim_scatter.md)’s
  `update_fn` can be given by name: `"replace"` (the new default,
  replacing `NULL`), `"add"`, `"sub"`, `"mul"`, `"max"` or `"min"`. The
  gradient of a scatter is implemented for each of them, not only for
  replacement; an `update_fn` that is a function is not differentiated.
- [`nv_subset_assign()`](https://r-xla.github.io/anvl/dev/reference/nv_subset_assign.md)
  and `[<-` take `update_fn` too, so
  `nv_subset_assign(x, i, value = v, update_fn = "add")` adds `v` to the
  subset, every value of an index that is repeated in `i`.
- [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  differentiates through
  [`nv_scan()`](https://r-xla.github.io/anvl/dev/reference/nv_scan.md) /
  [`prim_scan()`](https://r-xla.github.io/anvl/dev/reference/prim_scan.md).

### Bug fixes

- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  returns `NaN` for a `NaN` `mean` or a non-finite or negative `sd`,
  like [`rnorm()`](https://rdrr.io/r/stats/Normal.html).
- An unsigned dynamic index of 0 (in `[`, `[<-`,
  [`prim_dynamic_slice()`](https://r-xla.github.io/anvl/dev/reference/prim_dynamic_slice.md),
  [`prim_dynamic_update_slice()`](https://r-xla.github.io/anvl/dev/reference/prim_dynamic_update_slice.md))
  no longer wraps around to the last position.
- [`prim_convolution()`](https://r-xla.github.io/anvl/dev/reference/prim_convolution.md)
  and
  [`nv_conv1d()`](https://r-xla.github.io/anvl/dev/reference/nv_conv1d.md)
  /
  [`nv_conv2d()`](https://r-xla.github.io/anvl/dev/reference/nv_conv2d.md)
  /
  [`nv_conv3d()`](https://r-xla.github.io/anvl/dev/reference/nv_conv3d.md)
  are now differentiable.
- `AnvlArray`s can now be saved with
  [`saveRDS()`](https://rdrr.io/r/base/readRDS.html) and friends; they
  load onto the default device, not the one they were saved from. Arrays
  of the pjrt backend no longer cache their device in a `$device` field.
- A jitted function called without array inputs whose program is pinned
  to a device by an array it closes over no longer recompiles when the
  default device changes.
- A classed R value, such as a
  [`bit64::integer64`](https://bit64.r-lib.org/reference/bit64-package.html)
  array, is an error under
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) instead
  of being read through its storage type.
- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  returns `NaN` for a `NaN` `mean` or a non-finite or negative `sd`,
  like [`rnorm()`](https://rdrr.io/r/stats/Normal.html).
- [`nv_rbinom()`](https://r-xla.github.io/anvl/dev/reference/nv_rbinom.md)
  accepts `size = 0`, like
  [`rbinom()`](https://rdrr.io/r/stats/Binomial.html), and
  [`nv_sample()`](https://r-xla.github.io/anvl/dev/reference/nv_sample.md)
  gives a clear error for an empty population.
- [`nv_seq()`](https://r-xla.github.io/anvl/dev/reference/nv_seq.md)
  counts down at an unsigned data type instead of erroring.
- The gradient of an empty strided
  [`prim_static_slice()`](https://r-xla.github.io/anvl/dev/reference/prim_static_slice.md)
  has the shape of its input.
- The gradient of `x^y` is 0 instead of `NaN` in `y` at base 0 and in
  `x` at exponent 0.
- The gradient of
  [`nv_pad()`](https://r-xla.github.io/anvl/dev/reference/nv_pad.md) /
  [`prim_pad()`](https://r-xla.github.io/anvl/dev/reference/prim_pad.md)
  works for negative edge padding.
- The gradient of
  [`prim_broadcast_in_axes()`](https://r-xla.github.io/anvl/dev/reference/prim_broadcast_in_axes.md)
  is no longer permuted for broadcast axes that are not in increasing
  order.
- An `NA` in an [`array()`](https://rdrr.io/r/base/array.html) subset
  index now gives an informative error.
- The common data type of arrays and R values no longer depends on the
  order of the arguments; the R values take the data type the arrays
  agree on.
- `nv_squeeze(x, axes = integer(0))` no longer drops every axis.
- [`nv_subset()`](https://r-xla.github.io/anvl/dev/reference/nv_subset.md)
  accepts an R value as `x`, like
  [`nv_subset_assign()`](https://r-xla.github.io/anvl/dev/reference/nv_subset_assign.md)
  does.
- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  no longer returns `Inf` / `-Inf` when a uniform draw is exactly 0.
- [`nv_mean()`](https://r-xla.github.io/anvl/dev/reference/nv_mean.md),
  [`nv_var()`](https://r-xla.github.io/anvl/dev/reference/nv_var.md) and
  [`nv_sd()`](https://r-xla.github.io/anvl/dev/reference/nv_sd.md) no
  longer overflow on an integer input, which is now
- The gradient of
  [`prim_dot_general()`](https://r-xla.github.io/anvl/dev/reference/prim_dot_general.md)
  with respect to `lhs` is right when
- `nv_squeeze(x, axes = integer(0))` no longer drops every axis.
- [`nv_subset()`](https://r-xla.github.io/anvl/dev/reference/nv_subset.md)
  accepts an R value as `x`, like
  [`nv_subset_assign()`](https://r-xla.github.io/anvl/dev/reference/nv_subset_assign.md)
  does.
- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  no longer returns `Inf` / `-Inf` when a uniform draw is exactly 0.
- nv_mean()`,`nv_var()`and`nv_sd()\` no longer overflow on an integer
  input, which is now summed at the default float.
- New
  [`nv_bool()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md),
  `nv_int{8,16,32,64}()`, `nv_uint{8,16,32,64}()`,
  [`nv_float32()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md)
  and
  [`nv_float64()`](https://r-xla.github.io/anvl/dev/reference/nv_dtype_constructors.md)
  create an array of the data type in their name.
- New functions for the Poisson distribution:
  [`nv_dpois()`](https://r-xla.github.io/anvl/dev/reference/nv_poisson.md),
  [`nv_ppois()`](https://r-xla.github.io/anvl/dev/reference/nv_poisson.md),
  and
  [`nv_qpois()`](https://r-xla.github.io/anvl/dev/reference/nv_poisson.md).
- New functions for the binomial distribution:
  [`nv_dbinom()`](https://r-xla.github.io/anvl/dev/reference/nv_binomial.md),
  [`nv_pbinom()`](https://r-xla.github.io/anvl/dev/reference/nv_binomial.md)
  and
  [`nv_qbinom()`](https://r-xla.github.io/anvl/dev/reference/nv_binomial.md).
- New functions for the exponential distribution:
  [`nv_dexp()`](https://r-xla.github.io/anvl/dev/reference/nv_exponential.md),
  [`nv_pexp()`](https://r-xla.github.io/anvl/dev/reference/nv_exponential.md),
  and
  [`nv_qexp()`](https://r-xla.github.io/anvl/dev/reference/nv_exponential.md).
- [`nv_chol()`](https://r-xla.github.io/anvl/dev/reference/nv_chol.md) /
  [`prim_chol()`](https://r-xla.github.io/anvl/dev/reference/prim_chol.md)
  now lower to a LAPACK (CPU) / cuSOLVER (CUDA) `potrf` custom call,
  which is about ten times faster on CPU.
- [`nv_triangular_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_triangular_solve.md)
  /
  [`prim_triangular_solve()`](https://r-xla.github.io/anvl/dev/reference/prim_triangular_solve.md),
  and with them
  [`nv_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_solve.md),
  now lower to a BLAS `trsm` custom call on CPU, which runs several
  times faster from about 100 rows on and compiles faster.
- Bugfix: the gradient of
  [`prim_dot_general()`](https://r-xla.github.io/anvl/dev/reference/prim_dot_general.md)
  with respect to `lhs` is right when `lhs` has batching axes but no
  free axes.
- [`nv_broadcast_arrays()`](https://r-xla.github.io/anvl/dev/reference/nv_broadcast_arrays.md)
  broadcasts a size-1 axis that meets a size-0 axis to size 0.
- An update that
  [`prim_scatter()`](https://r-xla.github.io/anvl/dev/reference/prim_scatter.md)
  drops as out of bounds no longer gets a gradient when
  `unique_indices = TRUE`.

### Performance

- Converting `AnvlArray`s to R is now faster.
- Cholesky decomposition is now much faster.
- Linear algebra primitives in `f32` are now faster on windows.

## anvl 0.5.1

- Bugfix: Add r-xla r-universe repo to description again.

## anvl 0.5.0

This release contained many breaking changes. From now on, the API will
be more stable. Because of the amount of changes in this release, we
only list some highlights and top-level overviews here.

### Breaking changes

- Many internal functions and classes were renamed, some no longer
  needed ones removed.
- The main API functions and primitives, as well as their parameters
  were renamed to be more consistent with base R.
- The package now uses col-major semantics to be more consistent with
  base R. This is e.g. noticeable in `prim_flatten`, the broadcasting
  functions, `prim_bitcast_convert`, and the `prim_cum*` primitives.
- The `@jit` roxygen tag was removed; wrap functions in
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) at the
  definition instead.
- The type system of {anvl} was changed to avoid the problems reported
  in issue [\#373](https://github.com/r-xla/anvl/issues/373).
  Specifically, the ambiguity system was replaced with the `RData`
  system and a new system of rules for type promotions. With it, also
  the promotion behavior of various primitives and API functions was
  improved.
- When creating an `AnvlArray` from R data, the inputs are now always
  checked for `NA`s, as well as out-of-range issues.
- [`as_array()`](https://r-xla.github.io/anvl/dev/reference/as_array.md)
  and the [`as.double()`](https://rdrr.io/r/base/double.html) /
  [`as.integer()`](https://rdrr.io/r/base/integer.html) /
  [`bit64::as.integer64()`](https://bit64.r-lib.org/reference/as.integer64.character.html)
  / [`as.logical()`](https://rdrr.io/r/base/logical.html) methods take
  `check = "warn"`, `"err"` or `FALSE` instead of a flag, following
  {pjrt}, and warn by default about a value R’s type cannot hold. Write
  `check = "err"` where you wrote `check = TRUE`, and `check = FALSE` to
  materialize silently.
- [`common_dtype()`](https://r-xla.github.io/anvl/dev/reference/common_dtype.md)
  now errors for `ui64` and a signed integer instead of returning `i64`,
  which could not hold every `ui64` value. Convert one of them with
  [`nv_convert()`](https://r-xla.github.io/anvl/dev/reference/nv_convert.md).
- There is now exactly one backend used at a time and it is configured
  via the `anvl.backend` option. With this change the `device_arg`
  parameter was removed from
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) as it is
  no longer needed.
- The internal graph representation is now pure. Only the top-level
  graph can now have constants.

### Features

- Many new API functions and extensions to existing ones.
- Some new primitives (including `prim_scan`).
- Added support for configuring the default device.
- Added support for configuring the default data types.
- [`as_anvl_array()`](https://r-xla.github.io/anvl/dev/reference/as_anvl_array.md)
  gained a `.promote` argument, naming the data type the input is
  brought to, as
  [`as_anvl_arrays()`](https://r-xla.github.io/anvl/dev/reference/as_anvl_array.md)
  already had.
- Error messages are improved across the package.
- [`nv_array()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  now accepts a [`raw()`](https://rdrr.io/r/base/raw.html) vector.
- [`as.vector()`](https://rdrr.io/r/base/vector.html) now returns a
  [`bit64::integer64`](https://bit64.r-lib.org/reference/bit64-package.html)
  for integer data types that do not fit into R’s 32 bit integers.
- Added support for more base R generics.
- Improved documentation of API functions and primitives.

### Performance

- [`nv_quantile()`](https://r-xla.github.io/anvl/dev/reference/nv_quantile.md)
  and
  [`nv_median()`](https://r-xla.github.io/anvl/dev/reference/nv_median.md)
  select the needed order statistics with `top_k` instead of a full
  sort.
- [`prim_top_k()`](https://r-xla.github.io/anvl/dev/reference/prim_top_k.md)
  gained `indices`; without them the CUDA lowering uses an unstable sort
  of the values and a slice instead of the CHLO op, which costs no more
  than a full sort there. `nv_top_k(indices = FALSE)` and the quantile
  fast path use it.

### Bug fixes

- Many bugs in the API functions and primitives have been fixed.
- [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  now handles values that
  [`prim_if()`](https://r-xla.github.io/anvl/dev/reference/prim_if.md) /
  [`prim_scan()`](https://r-xla.github.io/anvl/dev/reference/prim_scan.md)
  sub-graphs close over, and treats values the differentiated function
  closes over as constants, as in JAX. Several individual gradient rules
  were fixed, too.
- [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) no longer
  evaluates its arguments a second time.
- Arrays created inside a trace or loaded from disk are now placed on
  the right device.
- Type promotion was fixed in several API functions, and floating-point
  functions now refuse boolean inputs.
- Input validation was tightened across the API and primitives, so
  invalid arguments now give a clear error instead of failing inside the
  backend, aborting the R session, or silently returning a wrong result.
- Edge cases of subsetting, such as empty selections and ranges that
  count down, now work.
- Improved the numerics of some functions,
  e.g. [`nv_mod()`](https://r-xla.github.io/anvl/dev/reference/nv_mod.md)
  and
  [`nv_qnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md).

### Tests

- The environment variables that configure only the test suite are now
  spelled with an `ANVL_TEST` prefix: `ANVL_TEST_SKIP_QUICKR`.
  `ANVL_TEST` itself is unchanged.
- The suite can be run with `ANVL_DEFAULT_DEVICE=cpu:1`, which makes
  anything allocating on the first CPU device rather than following the
  trace land on a device of its own instead of agreeing with everything
  else by accident. The `default-device` workflow runs it that way on
  the `full-test` label.
- Moved some of pjrt’s dispatcher tests into anvl.

## anvl 0.4.0

### Breaking changes

- Renamed `dim`/`dims` to `axis`/`axes` throughout the package (an axis
  is an index, a dimension is a size); `ndims()` is now
  [`naxes()`](https://r-xla.github.io/anvl/dev/reference/naxes.md).
- Renamed the primary array argument of `prim_*` / `nv_*` functions from
  `operand` to `x`.
- Renamed the `"xla"` backend to `"pjrt"`.
- `xla()` has been removed; use
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) instead.
- `nv_rdunif()` has been renamed to
  [`nv_sample_int()`](https://r-xla.github.io/anvl/dev/reference/nv_sample_int.md),
  mirroring R’s [`sample.int()`](https://rdrr.io/r/base/sample.html).
- [`nv_runif()`](https://r-xla.github.io/anvl/dev/reference/nv_uniform.md)’s
  `lower`/`upper` arguments are now `min`/`max`,
  [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)’s
  `mu`/`sigma` are now `mean`/`sd`, and
  [`nv_rbinom()`](https://r-xla.github.io/anvl/dev/reference/nv_rbinom.md)’s
  `n` is now `size`, matching the corresponding R functions.

### Bug fixes

- [`nv_sample_int()`](https://r-xla.github.io/anvl/dev/reference/nv_sample_int.md)
  (formerly `nv_rdunif()`) was off by one: the first integer was drawn
  twice as often as it should have been, and the last integer was never
  drawn at all.

### Features

- New
  [`nv_sample()`](https://r-xla.github.io/anvl/dev/reference/nv_sample.md)
  samples from an arbitrary population.
- New
  [`nv_lower_tri()`](https://r-xla.github.io/anvl/dev/reference/nv_lower_tri.md)
  and
  [`nv_upper_tri()`](https://r-xla.github.io/anvl/dev/reference/nv_upper_tri.md)
  (with
  [`nv_lower_tri_like()`](https://r-xla.github.io/anvl/dev/reference/nv_lower_tri.md)
  /
  [`nv_upper_tri_like()`](https://r-xla.github.io/anvl/dev/reference/nv_upper_tri.md))
  return a boolean triangular mask for a given shape, mirroring base R’s
  [`lower.tri()`](https://rdrr.io/r/base/lower.tri.html) /
  [`upper.tri()`](https://rdrr.io/r/base/lower.tri.html).
- New functions for the normal distribution:
  [`nv_dnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md),
  [`nv_qnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md),
  and
  [`nv_pnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)
  thanks to Louis Aslett. They are implemented to be accurate far into
  either tail.
- [`nv_rnorm()`](https://r-xla.github.io/anvl/dev/reference/nv_normal.md)’s
  `mean` and `sd` now accept arrayish inputs.
- Dimension arguments (`dim`, `dims`, `dimension`, `permutation`) now
  accept negative values that count from the end, so `-1` refers to the
  last dimension.
- Reshaping functions accept a single `-1` in shape indicating a
  dimension to be inferred.
- Added support for 1-3 dimensional convolutions, thanks to Troy
  Hernandez.
- `AnvlArray` constructors and converters have gained a `check` argument
  that opts into scanning for `NA` values, see the “Gotchas” vignette
  for more information.
- [`nv_var()`](https://r-xla.github.io/anvl/dev/reference/nv_var.md) and
  [`nv_sd()`](https://r-xla.github.io/anvl/dev/reference/nv_sd.md) now
  default to `dims = NULL`, which reduces over all dimensions and
  returns a scalar, consistent with the other reductions.
- [`trace_fn()`](https://r-xla.github.io/anvl/dev/reference/trace_fn.md)
  gained an `optimize` argument controlling which graph optimization
  passes run on the traced graph. `TRUE` runs all passes, `FALSE`
  (default) runs none, and a character vector (e.g.
  `c("inline_scalars", "remove_unused_constants")`) selects a subset.
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) always
  traces with all passes enabled.
- Improved the installation vignette

### Performance

- Most `nv_*()` API functions are now JIT-compiled internally (via a new
  `@jit` roxygen roclet), speeding up eager-mode execution.
- Tracing
  ([`trace_fn()`](https://r-xla.github.io/anvl/dev/reference/trace_fn.md))
  performance has been improved.
- StableHLO lowering has been sped up.
- Calling
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md)ted
  functions is now significantly faster.

### Bug fixes

- Reductions now reject dimensions that are out of range for the operand
  instead of silently ignoring them.
- `NULL` is now treated as an empty node when flattening and
  unflattening trees.
- `nv_argmax()` / `nv_argmin()` and
  [`nv_cummax()`](https://r-xla.github.io/anvl/dev/reference/nv_cummax.md)
  /
  [`nv_cummin()`](https://r-xla.github.io/anvl/dev/reference/nv_cummin.md)
  now break ties order-independently, so they return the same result on
  GPU as on CPU ([\#368](https://github.com/r-xla/anvl/issues/368)).
  `nv_argmax()` / `nv_argmin()` prefer the smallest index;
  [`nv_cummax()`](https://r-xla.github.io/anvl/dev/reference/nv_cummax.md)
  /
  [`nv_cummin()`](https://r-xla.github.io/anvl/dev/reference/nv_cummin.md)
  prefer the last occurrence.
- [`nv_diag()`](https://r-xla.github.io/anvl/dev/reference/nv_diag.md)
  now errors on non-1-D input instead of silently producing an incorrect
  result.
- [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) now
  rejects static arguments with reference semantics.
- Error messages now speak of arrays instead of tensors.

## anvl 0.3.0

### Breaking Changes

- [`nv_empty()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  /
  [`nv_empty_like()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  return arrays with unspecified contents (no longer zero-initialized).

### New Features

- On CPU, jitted XLA functions now back every non-aliased output with an
  R-owned RAWSXP. anvl appends a phantom donated input per unaliased
  output during lowering, allocates
  [`pjrt::pjrt_empty()`](https://r-xla.github.io/pjrt/reference/pjrt_buffer.html)
  buffers at execute time, and `pjrt` migrates the keepalive onto the
  output XPtr. The output’s host bytes are then managed by R’s GC.
- Renamed user-facing API functions to match base R names: `nv_sine()`
  -\>
  [`nv_sin()`](https://r-xla.github.io/anvl/dev/reference/nv_sin.md),
  `nv_cosine()` -\>
  [`nv_cos()`](https://r-xla.github.io/anvl/dev/reference/nv_cos.md),
  `nv_ceil()` -\>
  [`nv_ceiling()`](https://r-xla.github.io/anvl/dev/reference/nv_ceiling.md),
  `nv_cholesky()` -\>
  [`nv_chol()`](https://r-xla.github.io/anvl/dev/reference/nv_chol.md).
  The corresponding primitives were renamed in step: `prim_sine()` -\>
  [`prim_sin()`](https://r-xla.github.io/anvl/dev/reference/prim_sin.md),
  `prim_cosine()` -\>
  [`prim_cos()`](https://r-xla.github.io/anvl/dev/reference/prim_cos.md),
  `prim_cholesky()` -\>
  [`prim_chol()`](https://r-xla.github.io/anvl/dev/reference/prim_chol.md).
- `nv_reduce_mean()` was renamed to
  [`nv_mean()`](https://r-xla.github.io/anvl/dev/reference/nv_mean.md).
- [`nv_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_solve.md)
  no longer requires `a` to be symmetric positive-definite as it uses LU
  instead of Cholesky decomposition. Because of this, it is no longer
  differentiable, as the reverse rule for LU is not implemented yet.
- [`nv_chol()`](https://r-xla.github.io/anvl/dev/reference/nv_chol.md) /
  [`prim_chol()`](https://r-xla.github.io/anvl/dev/reference/prim_chol.md)
  now default to `lower = FALSE` (upper-triangular factor), matching
  base R’s [`chol()`](https://rdrr.io/r/base/chol.html). Previously
  defaulted to `lower = TRUE`.

### New Features

#### Linear algebra

- New matrix-decomposition primitives and corresponding `nv_*()`
  functions: `qr`, `lu`, `svd`, `eigh`. None of them implement a reverse
  rule yet.
- New API functions:
  - [`nv_triangular_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_triangular_solve.md)
    (wraps the already-existing
    [`prim_triangular_solve()`](https://r-xla.github.io/anvl/dev/reference/prim_triangular_solve.md)).
  - [`nv_det()`](https://r-xla.github.io/anvl/dev/reference/nv_det.md)
    and
    [`nv_determinant()`](https://r-xla.github.io/anvl/dev/reference/nv_determinant.md).
    The latter can also be called via the
    [`determinant()`](https://rdrr.io/r/base/det.html) generic.
  - [`nv_inv()`](https://r-xla.github.io/anvl/dev/reference/nv_inv.md),
    which can also be called via `solve(operand)` (missing second
    argument).
- `qr`, `chol`, and `solve` from base R now dispatch to
  [`nv_qr()`](https://r-xla.github.io/anvl/dev/reference/nv_qr.md),
  [`nv_chol()`](https://r-xla.github.io/anvl/dev/reference/nv_chol.md),
  and
  [`nv_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_solve.md)
  on `AnvlArray` / `AnvlBox` inputs.

#### Element-wise math

- New unary primitives and corresponding `nv_*()` functions: `acos`,
  `acosh`, `asin`, `asinh`, `atan`, `atanh`, `cosh`, `sinh`, `digamma`,
  `lgamma`, `polygamma`, `erf`, `erf_inv`, `erfc`.
- New API functions
  [`nv_mod()`](https://r-xla.github.io/anvl/dev/reference/nv_mod.md)
  (flooring remainder) and
  [`nv_trunc()`](https://r-xla.github.io/anvl/dev/reference/nv_trunc.md)
  (truncation toward zero).

#### Cumulative reductions

- New primitives and corresponding `nv_*()` functions: `cumsum`,
  `cumprod`, `cummax`, `cummin`.
  [`prim_cumprod()`](https://r-xla.github.io/anvl/dev/reference/prim_cumprod.md)
  does not yet have a reverse rule.

#### Sorting and searching

- New primitives
  [`prim_sort()`](https://r-xla.github.io/anvl/dev/reference/prim_sort.md),
  [`prim_top_k()`](https://r-xla.github.io/anvl/dev/reference/prim_top_k.md),
  [`prim_reduce()`](https://r-xla.github.io/anvl/dev/reference/prim_reduce.md),
  `prim_argmax()`, `prim_argmin()`.
- New API functions:
  - [`nv_sort()`](https://r-xla.github.io/anvl/dev/reference/nv_sort.md)
    / `nv_argsort()` – sort along a dimension, or return the permutation
    that does.
  - [`nv_top_k()`](https://r-xla.github.io/anvl/dev/reference/nv_top_k.md)
    – the `k` largest values along a dimension.
  - [`nv_median()`](https://r-xla.github.io/anvl/dev/reference/nv_median.md)
    /
    [`nv_quantile()`](https://r-xla.github.io/anvl/dev/reference/nv_quantile.md)
    – median / quantiles along a dimension.
    [`median()`](https://rdrr.io/r/stats/median.html) dispatches to
    [`nv_median()`](https://r-xla.github.io/anvl/dev/reference/nv_median.md).
  - `nv_argmax()` / `nv_argmin()` – index of the maximum / minimum along
    a dimension (ties broken by smallest index).
  - [`nv_select()`](https://r-xla.github.io/anvl/dev/reference/nv_select.md)
    – select a slice along a dimension by index.

#### Array construction / shape

- [`nv_array()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  gained a `byrow` argument that fills the array from an R object in
  row-major order, mirroring `matrix(byrow = TRUE)`
  ([\#165](https://github.com/r-xla/anvl/issues/165)).
- New `nv_matrix(data, nrow, ncol, ...)` which works like R’s
  [`matrix()`](https://rdrr.io/r/base/matrix.html).
- New API functions
  [`nv_rbind()`](https://r-xla.github.io/anvl/dev/reference/nv_bind.md)
  and
  [`nv_cbind()`](https://r-xla.github.io/anvl/dev/reference/nv_bind.md)
  and corresponding [`rbind()`](https://rdrr.io/r/base/cbind.html) /
  [`cbind()`](https://rdrr.io/r/base/cbind.html) generics.
- New API function
  [`nv_flatten()`](https://r-xla.github.io/anvl/dev/reference/nv_flatten.md)
  for flattening to 1-D.

#### Misc

- New `AnvlArray` -\> R `vector` converters:
  [`as.numeric()`](https://rdrr.io/r/base/numeric.html),
  [`as.double()`](https://rdrr.io/r/base/double.html),
  [`as.integer()`](https://rdrr.io/r/base/integer.html),
  [`as.logical()`](https://rdrr.io/r/base/logical.html),
  [`as.vector()`](https://rdrr.io/r/base/vector.html).
- New function
  [`await()`](https://r-xla.github.io/anvl/dev/reference/await.md) that
  blocks until the underlying computation has finished.
- New tree utilities
  [`map_tree()`](https://r-xla.github.io/anvl/dev/reference/map_tree.md)
  and
  [`pmap_tree()`](https://r-xla.github.io/anvl/dev/reference/map_tree.md)
  for applying functions leaf-wise over (possibly nested) lists.
- Added support for `range` generic.
- Improved NaN handling across various primitives and API functions.

### Other

- `nv_reduce_sum()`, `nv_reduce_prod()`, `nv_reduce_max()`,
  `nv_reduce_min()`, `nv_reduce_any()`, `nv_reduce_all()` and
  [`nv_mean()`](https://r-xla.github.io/anvl/dev/reference/nv_mean.md)
  now default `dims = NULL`, which reduces over all dimensions and
  returns a scalar. Previously, `dims` was required.

### Bug Fixes

- The overloaded `%%` operator now calls the new
  [`nv_mod()`](https://r-xla.github.io/anvl/dev/reference/nv_mod.md) to
  be consistent with base R.
- The reverse rule for `prim_reduce_prod()` no longer produces `NaN` /
  `Inf` gradients when the input contains zeros.
- The CI now actually runs the torch-comparison tests.
- [`nv_runif()`](https://r-xla.github.io/anvl/dev/reference/nv_uniform.md)
  not properly respects the `lower` argument.

## anvl 0.2.0

### Breaking Changes

- The package was renamed from `anvil` to `anvl` to avoid a conflict
  with the Bioconductor package `AnVIL`.
- `AnvilTensor`/`nv_tensor` were renamed to `AnvlArray` and `nv_array`
  to be more in line with R’s
  [`array()`](https://rdrr.io/r/base/array.html). Also, `nv_aten()` was
  renamed to
  [`nv_aval()`](https://r-xla.github.io/anvl/dev/reference/AbstractArray.md).
- Subsetting with [`list()`](https://rdrr.io/r/base/list.html)
  (e.g. `x[list(1, 3)]`) is no longer supported. Use
  [`array()`](https://rdrr.io/r/base/array.html) to wrap the indices
  instead, e.g. `x[array(c(1L, 3L))]`. This mirrors the input convention
  used everywhere else in the package.
- Removed *debug mode*.
- Remove NSE support for `nvl_if`. It now requires passing 0-argument
  closures as `true` and `false` arguments.
- Primitives renamed from `nvl_*` to `prim_*`. The underlying primitive
  object containing the rules and metadata is now part of the
  `JitPrimitive` function via the `primitive` attribute.

### New Features

- Better composability:
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md)ted
  functions can now be used in other
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md)-calls.
  This is the mechanism underlying the new *eager mode*.
- *Eager mode* was added: This means, you can now do
  `nv_add(1, nv_array(1:2))` and it will actually perform the
  computation and not only do type inference.
- An experimental [{quickr}](https://github.com/t-kalinowski/quickr)
  backend was added It only runs on CPU for now and supports a subset of
  available operations. You can enable it via the `backend` argument in
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) and
  [`nv_array()`](https://r-xla.github.io/anvl/dev/reference/AnvlArray.md)
  or via the `anvl.default_backend` option.
- New primitives:
  - `nvl_cholesky()` to compute the Cholesky decomposition of a matrix.
  - `nvl_triangular_solve()` to solve a system of linear equations with
    a triangular matrix.
- New API functions (+ corresponding R generic implementations):
  - [`nv_diag()`](https://r-xla.github.io/anvl/dev/reference/nv_diag.md)
    to create a diagonal matrix from a 1-D tensor.
  - [`nv_eye()`](https://r-xla.github.io/anvl/dev/reference/nv_eye.md)
    to create an identity matrix.
  - [`nv_solve()`](https://r-xla.github.io/anvl/dev/reference/nv_solve.md)
    to solve a system of linear equations.
  - `nv_cholesky()` to compute the Cholesky decomposition of a matrix.
  - [`nv_device()`](https://r-xla.github.io/anvl/dev/reference/nv_device.md)
    constructs a backend-specific device object
    (e.g. `nv_device("cpu")`) that can be passed as `device` to array
    constructors like
    [`nv_fill()`](https://r-xla.github.io/anvl/dev/reference/nv_fill.md)
    or
    [`nv_iota()`](https://r-xla.github.io/anvl/dev/reference/nv_iota.md).
  - [`nv_crossprod()`](https://r-xla.github.io/anvl/dev/reference/nv_crossprod.md)
    and
    [`nv_tcrossprod()`](https://r-xla.github.io/anvl/dev/reference/nv_tcrossprod.md)
    for matrix cross-products.
  - [`nv_outer()`](https://r-xla.github.io/anvl/dev/reference/nv_outer.md)
    for the outer product.
  - [`nv_extract_diag()`](https://r-xla.github.io/anvl/dev/reference/nv_extract_diag.md)
    to extract the diagonal of a matrix.
  - [`nv_trace()`](https://r-xla.github.io/anvl/dev/reference/nv_trace.md)
    to compute the trace of a matrix.
  - [`nv_tril()`](https://r-xla.github.io/anvl/dev/reference/nv_tril.md)
    and
    [`nv_triu()`](https://r-xla.github.io/anvl/dev/reference/nv_triu.md)
    to extract lower/upper triangular parts.
  - [`nv_squeeze()`](https://r-xla.github.io/anvl/dev/reference/nv_squeeze.md)
    and
    [`nv_unsqueeze()`](https://r-xla.github.io/anvl/dev/reference/nv_unsqueeze.md)
    to drop or add length-1 dimensions.
  - [`nv_log2()`](https://r-xla.github.io/anvl/dev/reference/nv_log2.md)
    and
    [`nv_log10()`](https://r-xla.github.io/anvl/dev/reference/nv_log10.md).
  - [`nv_is_infinite()`](https://r-xla.github.io/anvl/dev/reference/nv_is_infinite.md)
    and
    [`nv_is_nan()`](https://r-xla.github.io/anvl/dev/reference/nv_is_nan.md).
  - [`nv_sd()`](https://r-xla.github.io/anvl/dev/reference/nv_sd.md) and
    [`nv_var()`](https://r-xla.github.io/anvl/dev/reference/nv_var.md)
    for standard deviation and variance.
- [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md) now
  accepts integer positions for the `static` argument.
- New S3 methods [`dim()`](https://rdrr.io/r/base/dim.html),
  [`nrow()`](https://rdrr.io/r/base/nrow.html),
  [`ncol()`](https://rdrr.io/r/base/nrow.html), and
  [`length()`](https://rdrr.io/r/base/length.html) for anvl arrays.
- Printing tensors via
  [`nv_print()`](https://r-xla.github.io/anvl/dev/reference/nv_print.md)
  now also works on GPUs.
- R vectors of length 1 and arrays are now auto-converted when being
  passed to `jit`ted functions.
- Improved device handling in
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md)

### Performance

- Many operations are now done asynchronously, which improves
  performance, especially on GPUs.

### Bug Fixes

- +-Inf/NaN are correctly created for `f64` when inlined into the XLA
  exectuable ([\#182](https://github.com/r-xla/anvl/issues/182)). This
  caused wrong results with e.g. `nv_reduce_max()` when working with
  `f64`.
- Corrected argument checks in
  [`nv_iota()`](https://r-xla.github.io/anvl/dev/reference/nv_iota.md).
- Fix check that `wrt` arguments in
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
  must be floats.
- [`nv_subset()`](https://r-xla.github.io/anvl/dev/reference/nv_subset.md)
  and
  [`nv_subset_assign()`](https://r-xla.github.io/anvl/dev/reference/nv_subset_assign.md)
  now error on trailing-comma subscripts
  ([\#273](https://github.com/r-xla/anvl/issues/273)).

### Documentation

- New vignette on implementing Gaussian Processes.
- New vignette on implementing Metropolis-Hastings sampling.

### Platform support and installation

- An installation guide was added.
- Linux on ARM is now supported (CPU only).
- To use the CUDA backend, it is now possible to install the `cuda12.8`
  package (see installation guide), which only requires a compatible
  CUDA driver.

## anvl 0.1.0

Initial release
