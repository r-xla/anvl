test_that("prim_sin", {
  x <- nv_array(c(0, pi / 2, pi, 3 / 2 * pi), dtype = "f64")
  out <- as_array(prim_sin(x))
  expect_equal(c(out), c(0, 1, 0, -1), tolerance = 1e-15)
})

test_that("prim_cos", {
  x <- nv_array(c(0, pi / 2, pi, 3 / 2 * pi), dtype = "f64")
  out <- as_array(prim_cos(x))
  expect_equal(c(out), c(1, 0, -1, 0), tolerance = 1e-15)
})

describe("prim_sample_bits", {
  # Makes the random state with the key words and the counter words (low word
  # first) `words` the global random state.
  set_state <- function(words) {
    nv_set_rng_state(rng_state_of_words(as.numeric(words)))
  }
  # The values of an unsigned integer array as decimal strings, which hold
  # every bit of a `ui32` or `ui64`, in an array of its shape.
  bits <- function(x) {
    # a `ui64` of 2^63 or more reads back wrapped, which is fine for comparing
    a <- as_array(x, check = FALSE)
    if (length(shape(x))) array(as.character(a), shape(x)) else as.character(a)
  }

  it("splits with ThreeFry-2x32 as the known-answer vectors of the reference give it", {
    local_nv_seed(1L)
    # a 32-bit word given in hex, as a number
    h <- function(s) strtoi(substr(s, 1L, 4L), 16L) * 65536 + strtoi(substr(s, 5L, 8L), 16L)
    kat <- list(
      list(ctr = c("00000000", "00000000"), key = c("00000000", "00000000"), out = c("6b200159", "99ba4efe")),
      list(ctr = c("ffffffff", "ffffffff"), key = c("ffffffff", "ffffffff"), out = c("1cb996fc", "bb002be7")),
      list(ctr = c("243f6a88", "85a308d3"), key = c("13198a2e", "03707344"), out = c("c4923a9c", "483df7a0"))
    )
    for (k in kat) {
      # the counter's high word is the hash's first input word, its low word
      # the second, as in JAX's fold_in()
      set_state(h(c(k$key, rev(k$ctr))))
      # the fork returns the split (ThreeFry_k(c)) as the child's key
      expect_identical(as.numeric(as_array(prim_fork_rng_state()$key)), h(k$out))
    }
  })

  it("fills a shape in column-major order", {
    local_nv_seed(1L)
    shapes <- list(integer(), 1L, 0L, 5L, c(4L, 3L), c(3L, 3L), c(2L, 3L, 2L), c(4L, 1L, 3L))
    for (shape in shapes) {
      for (dtype in c("ui8", "ui32", "ui64")) {
        set_state(c(7, 0, 11, 0))
        shaped <- prim_sample_bits(shape, dtype)
        expect_shape(shaped, shape)
        set_state(c(7, 0, 11, 0))
        flat <- prim_sample_bits(prod(shape), dtype)
        expect_identical(as.vector(bits(shaped)), as.vector(bits(flat)))
      }
    }
  })

  it("truncates a 32-bit draw for a narrower data type", {
    local_nv_seed(1L)
    set_state(c(5, 0, 3, 0))
    wide <- as.numeric(as_array(prim_sample_bits(4L, "ui32")))
    for (width in c(8L, 16L)) {
      set_state(c(5, 0, 3, 0))
      expect_identical(as.numeric(as_array(prim_sample_bits(4L, paste0("ui", width)))), wide %% 2^width)
    }
  })

  it("draws every unsigned data type", {
    local_nv_seed(1L)
    for (dtype in c("ui8", "ui16", "ui32", "ui64")) {
      out <- prim_sample_bits(c(2L, 3L), dtype)
      expect_dtype(out, dtype)
      expect_shape(out, c(2L, 3L))
      # the bits are random, not a constant: 64 draws of 8 bits or more repeat
      # a value only rarely
      values <- as.numeric(as.character(as_array(prim_sample_bits(64L, dtype), check = FALSE)))
      expect_gt(length(unique(values)), 40L)
    }
  })

  it("draws a shape with no elements", {
    local_nv_seed(1L)
    expect_shape(prim_sample_bits(c(2L, 0L), "ui32"), c(2L, 0L))
  })

  it("refuses a draw of more values than an R integer holds", {
    lower <- function(shape) stablehlo(trace_fn(function() prim_sample_bits(shape, "ui32"), list()))
    expect_error(lower(c(65536L, 32768L)), "more than 2147483647 values")
  })
})

describe("prim_fork_rng_state() and the generator of prim_sample_bits()", {
  # Known answers computed with JAX 0.11.2, whose
  # `jax.experimental.random.stateful_rng()` derives the key of its n-th draw as
  # `fold_in(key(seed), n)` and draws with `jax.random.bits()` and
  # `jax.random.uniform()` (with `jax_threefry_partitionable`, its default).

  it("derives the keys of the first sampling calls from seed 0", {
    local_nv_seed(0L)
    expect_identical(as.numeric(as_array(prim_fork_rng_state()$key)), c(1797259609, 2579123966))
    expect_identical(as.numeric(as_array(prim_fork_rng_state()$key)), c(928981903, 3453687069))
  })

  it("forks the random state into its split and a zero counter", {
    local_nv_seed(1L)
    child <- prim_fork_rng_state()
    expect_identical(
      state_words(rng_state_of_arrays(child$key, child$counter)),
      c(507451445, 1853169794, 0, 0)
    )
    expect_identical(state_words()[[3L]], 1)
  })

  it("splits at a counter past 2^32 with its high word", {
    local_nv_seed(1L)
    nv_set_rng_state(rng_state_of_words(c(0, 1, 5, 1)))
    expect_identical(as.numeric(as_array(prim_fork_rng_state()$key)), c(4133157646, 253918841))
  })

  it("draws ui64 values, each an encrypted block", {
    local_nv_seed(1L)
    # the values 15912746244612290068, 11621925242097073948 and
    # 3386276387959728876, each as its low and its high 32-bit word
    words <- nv_bitcast_convert(prim_sample_bits(3L, "ui64"), dtype = "ui32")
    expect_identical(
      as.numeric(as_array(words)),
      c(1863054868, 3704974950, 2639757084, 2705940334, 4288801516, 788428910)
    )
  })

  it("draws ui32 and narrower values, each the xor of the two words of a block of its own", {
    draw <- function(dtype) with_nv_seed(1L, as.numeric(as_array(prim_sample_bits(3L, dtype))))
    expect_identical(draw("ui32"), c(3017709682, 1008607346, 3512701570))
    expect_identical(draw("ui16"), c(39026, 8306, 37506))
    expect_identical(draw("ui8"), c(114, 114, 130))
  })

  it("draws f32 and f64 uniforms from the top bits of their values", {
    # each uniform as the integer m of its grid: m 2^-23 for f32, m 2^-52 for f64
    draw <- function(dtype, scale) with_nv_seed(1L, as.numeric(as_array(nv_runif(3L, dtype = dtype))) * scale)
    expect_identical(draw("f32", 2^23), c(5893964, 1969936, 6860745))
    expect_identical(draw("f64", 2^52), c(3884947813626047, 2837384092308855, 826727633779230))
  })

  it("draws values that do not depend on the size of the draw", {
    for (dtype in c("ui8", "ui32", "ui64")) {
      start <- with_nv_seed(1L, as_array(prim_sample_bits(3L, dtype), check = FALSE))
      expect_identical(with_nv_seed(1L, as_array(prim_sample_bits(6L, dtype), check = FALSE))[1:3], start)
    }
    for (dtype in c("f32", "f64")) {
      start <- with_nv_seed(1L, as_array(nv_runif(3L, dtype = dtype)))
      expect_identical(with_nv_seed(1L, as_array(nv_runif(6L, dtype = dtype)))[1:3], start)
    }
  })
})

describe("prim_bitcast_convert", {
  it("keeps the shape when the widths match", {
    expect_shape(nv_bitcast_convert(nv_array(c(1, 2, 3), dtype = "f32"), dtype = "i32"), 3L)
  })

  it("adds a leading axis when narrowing", {
    out <- nv_bitcast_convert(
      nv_array(seq(-1, 1, length.out = 6), dtype = "f64", shape = c(2, 3)),
      dtype = "i32"
    )
    expect_equal(dim(as_array(out)), c(2, 2, 3))
    expect_true(is.integer(as_array(out)))
  })

  it("lays an element's pieces out the way as_raw() writes them", {
    x <- nv_array(c(1L, 2L), dtype = "i32")
    bytes <- nv_flatten(nv_bitcast_convert(x, dtype = "i8"))
    expect_equal(as.integer(as_array(bytes)), as.integer(as_raw(x)))
  })

  it("consumes the leading axis when widening, inverting a narrowing", {
    x <- nv_array(c(1L, 2L), dtype = "i32")
    narrowed <- nv_bitcast_convert(x, dtype = "i8")
    expect_shape(narrowed, c(4L, 2L))
    expect_equal(as_array(nv_bitcast_convert(narrowed, dtype = "i32")), as_array(x))
  })

  it("rejects a leading axis of the wrong size when widening", {
    expect_error(nv_bitcast_convert(nv_array(rep(1L, 3), dtype = "i8"), dtype = "i32"))
  })
})

test_that("prim_static_slice", {
  out <- nv_static_slice(
    nv_array(1:6, dtype = "ui64", shape = c(2, 3)),
    start_indices = c(1, 1),
    end_indices = c(2, 2),
    strides = c(1, 1)
  )
  expect_equal(as_array(out), matrix(c(1:4), nrow = 2))
})

test_that("prim_dynamic_slice", {
  # Basic dynamic slice with scalar indices
  x <- nv_array(1:12, dtype = "i32", shape = c(3, 4))
  # Slice starting at (1, 1) should give [[1, 4], [2, 5]]
  out <- prim_dynamic_slice(x, nv_scalar(1L, dtype = "i32"), nv_scalar(1L, dtype = "i32"), slice_sizes = c(2L, 2L))
  expect_equal(out, nv_array(c(1L, 2L, 4L, 5L), dtype = "i32", shape = c(2, 2)))

  # Slice starting at (2, 2) should give [[5, 8], [6, 9]]
  out <- prim_dynamic_slice(x, nv_scalar(2L, dtype = "i32"), nv_scalar(2L, dtype = "i32"), slice_sizes = c(2L, 2L))
  expect_equal(out, nv_array(c(5L, 6L, 8L, 9L), dtype = "i32", shape = c(2, 2)))

  # 1D case
  x1d <- nv_array(1:10, dtype = "i32", shape = c(10))
  out <- prim_dynamic_slice(x1d, nv_scalar(3L, dtype = "i32"), slice_sizes = c(3L))
  expect_equal(out, nv_array(c(3L, 4L, 5L), dtype = "i32", shape = 3L))
})

test_that("prim_dynamic_update_slice", {
  expect_equal(
    prim_dynamic_update_slice(nv_scalar(1L, dtype = "i32"), nv_scalar(100L, dtype = "i32")),
    nv_scalar(100L, dtype = "i32")
  )

  # Basic dynamic update slice with scalar indices
  x <- nv_array(1:12, dtype = "i32", shape = c(3, 4))
  update <- nv_array(c(100L, 200L, 300L, 400L), dtype = "i32", shape = c(2, 2))

  # Update at (1, 1) - top-left corner
  out <- prim_dynamic_update_slice(x, update, nv_scalar(1L, dtype = "i32"), nv_scalar(1L, dtype = "i32"))
  expect_equal(
    out,
    nv_array(c(100L, 200L, 3L, 300L, 400L, 6L, 7L, 8L, 9L, 10L, 11L, 12L), dtype = "i32", shape = c(3, 4))
  )

  # Update at (2, 3) - bottom-right corner
  out <- prim_dynamic_update_slice(x, update, nv_scalar(2L, dtype = "i32"), nv_scalar(3L, dtype = "i32"))
  expect_equal(
    out,
    nv_array(c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 100L, 200L, 10L, 300L, 400L), dtype = "i32", shape = c(3, 4))
  )

  # 1D case
  x1d <- nv_array(1:10, dtype = "i32", shape = c(10))
  update1d <- nv_array(c(100L, 200L, 300L), dtype = "i32", shape = c(3))
  out <- prim_dynamic_update_slice(x1d, update1d, nv_scalar(4L, dtype = "i32"))
  expect_equal(out, nv_array(c(1L, 2L, 3L, 100L, 200L, 300L, 7L, 8L, 9L, 10L), dtype = "i32", shape = 10L))
})

test_that("prim_concatenate", {
  out <- nv_concatenate(
    nv_array(c(1:6), dtype = "ui64", shape = c(2, 3)),
    nv_array(c(7:10), dtype = "ui64", shape = c(2, 2)),
    axis = 2L
  )
  expect_equal(dim(as_array(out)), c(2, 5))
})

test_that("prim_concatenate negative dimension", {
  x <- nv_array(1:6, dtype = "i32", shape = c(2, 3))
  expect_equal(prim_concatenate(x, x, axis = -1L), prim_concatenate(x, x, axis = 2L))
})

test_that("prim_fill", {
  f <- jit(function(x) nv_fill(x, shape = c(2, 3), dtype = "f32"), static = "x")
  expect_equal(f(1), nv_array(1, shape = c(2, 3), dtype = "f32"))
  expect_equal(f(2), nv_array(2, shape = c(2, 3), dtype = "f32"))

  # scalars
  expect_equal(
    nv_fill(1L, shape = shp(), dtype = "f32"),
    nv_scalar(1, dtype = "f32")
  )
  # `c()` is `NULL`, which is not the shape of a scalar
  expect_error(nv_fill(1L, shape = c(), dtype = "f32"), "Use `shp\\(\\)` for the shape of a scalar")
  expect_equal(
    nv_fill(1L, shape = 1L, dtype = "f32"),
    nv_array(1, shape = 1L, dtype = "f32")
  )
})

test_that("prim_shift_left", {
  x <- nv_array(as.integer(c(1L, 2L, 3L, 8L)), dtype = "i32")
  shift <- nv_array(as.integer(c(0L, 1L, 2L, 3L)), dtype = "i32")
  out <- as.integer(prim_shift_left(x, shift))
  expect_equal(out, as.integer(c(1L, 4L, 12L, 64L)))
  # a scalar shift is broadcast
  expect_equal(as.integer(prim_shift_left(x, 1L)), as.integer(c(2L, 4L, 6L, 16L)))
})

test_that("prim_shift_right_logical", {
  x <- nv_array(as.integer(c(16L, 8L, 7L, 1L)), dtype = "i32")
  shift <- nv_array(as.integer(c(0L, 1L, 2L, 0L)), dtype = "i32")
  out <- as.integer(prim_shift_right_logical(x, shift))
  expect_equal(out, as.integer(c(16L, 4L, 1L, 1L)))
})

test_that("prim_shift_right_arithmetic", {
  x <- nv_array(as.integer(c(-8L, -1L, 8L, -17L)), dtype = "i32")
  shift <- nv_array(as.integer(c(1L, 3L, 2L, 4L)), dtype = "i32")
  out <- as.integer(prim_shift_right_arithmetic(x, shift))
  expect_equal(out, as.integer(c(-4L, -1L, 2L, -2L)))
})

# Reduction ops (simplified hardcoded examples, no torch comparisons)

test_that("prim_sum", {
  x <- array(1:6, c(2, 3))
  out <- as_array(prim_sum(nv_array(x, dtype = "f32"), axes = 2L, drop = TRUE))
  expect_equal(out, array(c(9, 12)))
})

test_that("prim_prod", {
  x <- array(1:6, c(2, 3))
  out <- as_array(prim_prod(nv_array(x, dtype = "f32"), axes = 1L, drop = FALSE))
  expect_equal(out, array(c(2, 12, 30), c(1, 3)))
})

test_that("prim_max", {
  x <- array(c(-1, 4, 0, 2), c(2, 2))
  out <- as_array(prim_max(nv_array(x, dtype = "f32"), axes = 2L, drop = TRUE))
  expect_equal(out, array(c(0, 4)))
  # f64
  x <- nv_max(nv_array(c(1, 2, 3), dtype = "f64"), axes = 1L)
  expect_equal(x, nv_scalar(3, dtype = "f64"))
})

test_that("prim_max drop = FALSE", {
  x <- array(c(-1, 4, 0, 2), c(2, 2))
  out <- as_array(prim_max(nv_array(x, dtype = "f32"), axes = 2L, drop = FALSE))
  expect_equal(out, array(c(0, 4), c(2, 1)))
})

test_that("prim_min", {
  x <- array(c(-1, 4, 0, 2), c(2, 2))
  out <- as_array(prim_min(nv_array(x, dtype = "f32"), axes = 2L, drop = TRUE))
  expect_equal(out, array(c(-1, 2)))
  # f64
  x <- nv_min(nv_array(c(1, 2, 3), dtype = "f64"), axes = 1L)
  expect_equal(x, nv_scalar(1, dtype = "f64"))
})

test_that("prim_min drop = FALSE", {
  x <- array(c(-1, 4, 0, 2), c(2, 2))
  out <- as_array(prim_min(nv_array(x, dtype = "f32"), axes = 2L, drop = FALSE))
  expect_equal(out, array(c(-1, 2), c(2, 1)))
})

test_that("reductions over a zero-size axis return the identity", {
  empty1 <- nv_array(numeric(0), shape = 0L, dtype = "f32")
  empty1_bool <- nv_array(logical(0), shape = 0L, dtype = "bool")
  expect_equal(as_array(prim_sum(empty1, axes = 1L, drop = TRUE)), 0)
  expect_equal(as_array(prim_prod(empty1, axes = 1L, drop = TRUE)), 1)
  expect_equal(as_array(prim_any(empty1_bool, axes = 1L, drop = TRUE)), FALSE)
  expect_equal(as_array(prim_all(empty1_bool, axes = 1L, drop = TRUE)), TRUE)

  # Reducing along an empty axis of a higher-rank array keeps the other axes.
  empty2 <- nv_array(numeric(0), shape = c(2L, 0L), dtype = "f32")
  expect_equal(as_array(prim_sum(empty2, axes = 2L, drop = TRUE)), array(c(0, 0), 2L))
  # Reducing a non-empty axis of an array with a separate empty axis is fine too.
  out <- as_array(prim_max(empty2, axes = 1L, drop = TRUE))
  expect_equal(dim(out), 0L)
})

test_that("prim_any", {
  x <- array(c(TRUE, FALSE, TRUE, FALSE, FALSE, FALSE), c(2, 3))
  out <- as_array(prim_any(nv_array(x, dtype = "bool"), axes = 2L, drop = TRUE))
  expect_equal(out, array(c(TRUE, FALSE)))
})

test_that("prim_all", {
  x <- array(c(TRUE, FALSE, TRUE, FALSE, FALSE, FALSE), c(2, 3))
  out <- as_array(prim_all(nv_array(x, dtype = "bool"), axes = 1L, drop = FALSE))
  expect_equal(out, array(rep(FALSE, 3), c(1, 3)))
})

test_that("reductions accept negative dims", {
  x <- nv_array(array(1:24, c(2, 3, 4)), dtype = "f32")
  b <- x > 10
  expect_equal(prim_sum(x, axes = -1L), prim_sum(x, axes = 3L))
  expect_equal(prim_prod(x, axes = -2L), prim_prod(x, axes = 2L))
  expect_equal(prim_max(x, axes = -3L), prim_max(x, axes = 1L))
  expect_equal(prim_min(x, axes = c(-1L, -3L)), prim_min(x, axes = c(3L, 1L)))
  expect_equal(prim_any(b, axes = -1L), prim_any(b, axes = 3L))
  expect_equal(prim_all(b, axes = -1L, drop = FALSE), prim_all(b, axes = 3L, drop = FALSE))
})

test_that("reductions reject out-of-range and duplicated dims", {
  x <- nv_array(array(1:6, c(2, 3)), dtype = "f32")
  expect_error(prim_sum(x, axes = -3L), "between 1 and 2, or between -2 and -1")
  expect_error(prim_sum(x, axes = 3L), "between 1 and 2, or between -2 and -1")
  expect_error(prim_sum(x, axes = 0L), "between 1 and 2, or between -2 and -1")
  expect_error(prim_sum(x, axes = c(2L, -1L)), "duplicate axes")
})

describe("cumulative ops", {
  # Common semantics across cumsum / cumprod / cummax / cummin.
  # cummax / cummin return list(values, indices); the helper picks values.
  verify_cum <- function(prim_fn, nv_fn, base_fn, has_indices = FALSE) {
    pick <- if (has_indices) function(o) o[[1L]] else function(o) o

    # 1-D: matches base R directly.
    v <- c(3, 1, 4, 1, 5, 9, 2, 6)
    x <- nv_array(v, dtype = "f32")
    expect_equal(as_array(pick(prim_fn(x, axis = 1L))), array(base_fn(v)))

    # 2-D axis = 1 (down columns) and axis = 2 (across rows) match
    # `apply` along the corresponding margin.
    M <- matrix(c(3, 1, 4, 1, 5, 9), nrow = 2)
    xm <- nv_array(M, dtype = "f32")

    expect_equal(as_array(pick(prim_fn(xm, axis = 1L))), apply(M, 2, base_fn))

    expect_equal(as_array(pick(prim_fn(xm, axis = 2L))), t(apply(M, 1, base_fn)))

    # `axis = NULL` flattens column-major, as base R does
    expect_equal(as_array(nv_fn(xm)), array(base_fn(M)))
  }

  it("prim_cumsum matches base R", verify_cum(prim_cumsum, nv_cumsum, base::cumsum))
  it("prim_cumprod matches base R", verify_cum(prim_cumprod, nv_cumprod, base::cumprod))
  it("prim_cummax matches base R", verify_cum(prim_cummax, nv_cummax, base::cummax, has_indices = TRUE))
  it("prim_cummin matches base R", verify_cum(prim_cummin, nv_cummin, base::cummin, has_indices = TRUE))

  it("prim_cumsum rejects out-of-range axis", {
    x <- nv_array(1:4, dtype = "f32")
    expect_error(prim_cumsum(x, axis = 2L), "axis")
    expect_error(prim_cumsum(x, axis = 0L), "axis")
    expect_error(prim_cumsum(x, axis = -2L), "axis")
    expect_error(prim_cumsum(x, axis = c(1L, 1L)), "must have length 1")
  })

  it("cumulative ops accept a negative axis", {
    xm <- nv_array(matrix(c(3, 1, 4, 1, 5, 9), nrow = 2), dtype = "f32")
    expect_equal(prim_cumsum(xm, axis = -1L), prim_cumsum(xm, axis = 2L))
    expect_equal(prim_cumprod(xm, axis = -2L), prim_cumprod(xm, axis = 1L))
    expect_equal(prim_cummax(xm, axis = -1L)[[1L]], prim_cummax(xm, axis = 2L)[[1L]])
    expect_equal(prim_cummin(xm, axis = -1L)[[1L]], prim_cummin(xm, axis = 2L)[[1L]])
  })

  # Index outputs are unique to cummax / cummin -- not covered by the
  # values-only helper. Plateaus break ties to the last occurrence
  # (matching torch).
  it("prim_cummax returns running argmax indices", {
    x <- nv_array(c(3, 1, 4, 1, 5, 9, 2, 6), dtype = "f32")
    out <- prim_cummax(x, axis = 1L)
    expect_named(out, c("values", "indices"))
    expect_equal(c(as_array(out$indices)), c(1L, 1L, 3L, 3L, 5L, 6L, 6L, 6L))
  })
  it("prim_cummin returns running argmin indices with last-occurrence tiebreak", {
    # Tie at j=4 (x_4 == y_3 == 1): last-occurrence picks 4, then carries forward.
    x <- nv_array(c(3, 1, 4, 1, 5, 9, 2, 6), dtype = "f32")
    out <- prim_cummin(x, axis = 1L)
    expect_named(out, c("values", "indices"))
    expect_equal(c(as_array(out$indices)), c(1L, 2L, 2L, 4L, 4L, 4L, 4L, 4L))
  })
  it("prim_cummax plateau breaks ties to last occurrence", {
    x <- nv_array(c(1, 3, 3, 2), dtype = "f32")
    out <- prim_cummax(x, axis = 1L)
    expect_equal(c(as_array(out[[2L]])), c(1L, 2L, 3L, 3L))
  })
  it("prim_cummax integer dtype", {
    x <- nv_array(c(3L, -1L, 4L, -1L, 5L), dtype = "i32")
    out <- prim_cummax(x, axis = 1L)
    expect_equal(c(as_array(out[[1L]])), c(3L, 3L, 4L, 4L, 5L))
    expect_equal(c(as_array(out[[2L]])), c(1L, 1L, 3L, 3L, 5L))
  })
})

test_that("prim_broadcast_in_axes", {
  x <- 1L
  f <- jit(prim_broadcast_in_axes, static = c("shape", "broadcast_axes"))
  expect_equal(
    f(nv_scalar(1L), c(1, 2), integer()),
    nv_array(1L, shape = c(1, 2)),
    tolerance = 1e-5
  )
})

describe("prim_reshape", {
  f <- jit(prim_reshape, static = "shape")

  it("keeps the column-major element order, like base R's dim<-", {
    x <- array(1:6, c(3, 2))
    expect_equal(f(nv_array(x), shape = 6), nv_array(1:6))
    expect_equal(as_array(f(nv_array(x), shape = c(2, 3))), array(1:6, c(2, 3)))
  })

  it("agrees with array() from rank 1 through 4, with size-1 and size-0 axes", {
    shapes <- list(
      list(24L, c(4L, 6L)),
      list(c(2L, 3L, 4L), c(6L, 4L)),
      list(c(2L, 3L, 4L), c(4L, 3L, 2L)),
      list(c(2L, 1L, 3L, 4L), c(3L, 8L)),
      list(c(6L, 4L), c(2L, 3L, 1L, 4L)),
      list(c(2L, 0L, 3L), c(3L, 0L)),
      list(c(0L, 4L), c(2L, 0L, 2L))
    )
    for (s in shapes) {
      x <- array(seq_len(prod(s[[1L]])), s[[1L]])
      out <- f(nv_array(x, dtype = "i32"), shape = s[[2L]])
      expect_shape(out, s[[2L]])
      expect_equal(as_array(out), array(x, s[[2L]]), info = shape_repr(s[[1L]]))
    }
  })

  it("handles a rank-0 side, where there is no axis order to keep", {
    expect_shape(f(nv_scalar(7L, dtype = "i32"), shape = 1L), 1L)
    expect_shape(f(nv_array(7L, shape = 1L, dtype = "i32"), shape = integer()), integer())
    # rank_in > 1 with a rank-0 result is the one corner where the operand is
    # transposed but the result type rides on the reshape rather than a transpose
    out <- f(nv_array(7L, shape = c(1L, 1L), dtype = "i32"), shape = integer())
    expect_shape(out, integer())
    expect_equal(as.vector(as_array(out)), 7L)
  })

  it("infers a -1 axis", {
    x <- nv_array(1:6)
    expect_equal(prim_reshape(x, c(2, -1)), prim_reshape(x, c(2, 3)))
    expect_equal(prim_reshape(x, c(-1, 3)), prim_reshape(x, c(2, 3)))
    expect_equal(prim_reshape(nv_array(1:6, shape = c(2, 3)), -1), nv_array(1:6))
    expect_error(prim_reshape(x, c(-1, -1)), "at most one")
    expect_error(prim_reshape(x, c(4, -1)), "Cannot infer the size of axis")
    expect_error(prim_reshape(x, c(2, -2)), "must contain only non-negative")
  })
})

test_that("prim_transpose", {
  x <- array(1:4, c(2, 2))
  expect_equal(
    t(x),
    as_array(prim_transpose(nv_array(x), c(2, 1)))
  )
})

test_that("prim_transpose accepts a negative permutation", {
  x <- nv_array(array(1:24, c(2, 3, 4)))
  expect_equal(prim_transpose(x, c(-1L, -2L, -3L)), prim_transpose(x, c(3L, 2L, 1L)))
  expect_error(prim_transpose(x, c(1L, -1L, -3L)), "duplicate axes")
})

describe("prim_if", {
  it("can capture non-arguments", {
    f <- jit(function(pred, x) {
      x1 <- nv_mul(x, x)
      x2 <- nv_add(x, x)
      nv_if(pred, \() x1, \() x2)
    })
    expect_equal(
      f(nv_scalar(TRUE), nv_scalar(2)),
      nv_scalar(4)
    )
    expect_equal(
      f(nv_scalar(FALSE), nv_scalar(2)),
      nv_scalar(4)
    )
  })

  it("works in simple example", {
    # simple
    f <- function(pred, x) prim_if(pred, \() x, \() x * x)
    fj <- jit(f)
    expect_equal(fj(nv_scalar(TRUE), nv_scalar(2)), nv_scalar(2))
    expect_equal(fj(nv_scalar(FALSE), nv_scalar(2)), nv_scalar(4))
    graph <- trace_fn(f, list(pred = nv_scalar(TRUE), x = nv_scalar(2)))

    graph <- trace_fn(f, list(pred = nv_scalar(TRUE), x = nv_scalar(2)))

    f <- jit(function(pred, x) {
      prim_if(pred, \() list(list(x)), \() list(list(x * x)))
    })
    expect_equal(
      f(nv_scalar(TRUE), nv_scalar(2)),
      list(list(nv_scalar(2)))
    )
    expect_equal(
      f(nv_scalar(FALSE), nv_scalar(2)),
      list(list(nv_scalar(4)))
    )

    g <- jit(function(pred, x) {
      prim_if(pred, \() list(x[[1]]), \() list(x[[1]] * x[[1]]))
    })
    expect_equal(
      g(nv_scalar(FALSE), list(nv_scalar(2))),
      list(nv_scalar(4))
    )
  })

  it("identical constants in both branches receive the same GraphValue", {
    x <- nv_scalar(1)
    f <- function(y) prim_if(y, \() x, \() x)
    graph <- trace_fn(f, list(y = nv_scalar(TRUE)))
    fj <- jit(f)
    expect_equal(fj(nv_scalar(TRUE)), nv_scalar(1))
    expect_equal(fj(nv_scalar(FALSE)), nv_scalar(1))

    g <- jit(function(pred) {
      y <- nv_scalar(2)
      prim_if(pred, \() y, \() y * nv_scalar(3))
    })
    expect_equal(g(nv_scalar(TRUE)), nv_scalar(2))
    expect_equal(g(nv_scalar(FALSE)), nv_scalar(6))
  })

  it("passes an array both branches close over once", {
    w <- nv_array(c(1, 2), dtype = "f32")
    graph <- trace_fn(function(p) nv_if(p, \() w * 2, \() w + 1), list(p = nv_scalar(TRUE)))
    expect_length(graph$constants, 1L)
    expect_length(graph$statements[[1L]]$inputs, 2L)
    expect_equal(jit(function(p) nv_if(p, \() w * 2, \() w + 1))(nv_scalar(FALSE)), w + 1)
  })

  it("captures a value computed from a closed-over array as that value", {
    # `sin(y)` is computed from the constant `y`, but is not `y`.
    y <- nv_scalar(3, "f32")
    f <- jit(function(x) {
      v <- sin(y)
      nv_if(nv_scalar(TRUE), \() v + x, \() x)
    })
    expect_equal(as.numeric(f(nv_scalar(2, "f32"))), sin(3) + 2, tolerance = 1e-6)
  })

  it("works with literals as predicate", {
    expect_equal(nv_if(TRUE, \() 1, \() 2), nv_scalar(1))
  })

  it("works with multi-element R array branch outputs", {
    f <- jit(function(pred) {
      nv_if(pred, \() array(c(1L, 2L, 3L)), \() array(c(4L, 5L, 6L)))
    })
    expect_equal(f(nv_scalar(TRUE)), nv_array(c(1L, 2L, 3L)))
    expect_equal(f(nv_scalar(FALSE)), nv_array(c(4L, 5L, 6L)))
  })
})


# TODO: Continue here
describe("prim_scan", {
  cumsum_body <- function(carry, x) {
    s <- carry$s + x$x
    list(carry = list(s = s), out = s)
  }

  it("threads the carry and stacks the outputs", {
    f <- jit(function(x) {
      prim_scan(list(s = nv_scalar(0)), list(x = x), cumsum_body, steps = 4L)
    })
    res <- f(nv_array(c(1, 2, 3, 4)))
    expect_equal(as.numeric(as_array(res$out)), cumsum(c(1, 2, 3, 4)))
    expect_equal(as.numeric(as_array(res$carry$s)), 10)
  })

  it("slices xs along the last axis and stacks the outputs along a new last axis", {
    a <- array(as.numeric(1:24), dim = c(2L, 3L, 4L))
    res <- prim_scan(
      list(s = nv_fill(0, shape = c(2L, 3L), dtype = "f64")),
      list(x = nv_array(a)),
      cumsum_body,
      steps = 4L
    )
    expect_equal(as_array(res$out), aperm(apply(a, c(1L, 2L), cumsum), c(2L, 3L, 1L)))
    expect_equal(as_array(res$carry$s), apply(a, c(1L, 2L), sum))
  })

  it("reverse reads and writes at the original positions", {
    res <- prim_scan(
      list(s = nv_scalar(0)),
      list(x = nv_array(c(1, 2, 3, 4))),
      cumsum_body,
      steps = 4L,
      reverse = TRUE
    )
    expect_equal(as.numeric(as_array(res$out)), rev(cumsum(4:1)))
  })

  it("runs a counted loop without xs and stacks several outputs", {
    res <- prim_scan(
      list(i = nv_scalar(1L)),
      list(),
      function(carry, x) {
        expect_null(x)
        list(carry = list(i = carry$i + 1L), out = list(twice = carry$i * 2L, pos = carry$i > 1L))
      },
      steps = 3L
    )
    expect_equal(as.integer(as_array(res$out$twice)), c(2L, 4L, 6L))
    expect_equal(as.logical(as_array(res$out$pos)), c(FALSE, TRUE, TRUE))
    expect_equal(as.integer(as_array(res$carry$i)), 4L)
  })

  it("checks the body's contract", {
    x <- list(x = nv_array(c(1, 2)))
    expect_error(
      prim_scan(list(s = nv_scalar(0)), x, function(c, v) c$s + v$x, steps = 2L),
      "list\\(carry = , out = \\)"
    )
    expect_error(
      prim_scan(list(s = nv_scalar(0)), x, function(c, v) list(carry = c$s, out = c$s), steps = 2L),
      "same structure as `init`"
    )
    expect_error(prim_scan(list(s = nv_scalar(0)), x, cumsum_body, steps = 3L), "size 3 along its last axis")
    expect_error(
      prim_scan(list(s = nv_scalar(0)), x, cumsum_body, steps = -1L),
      "not >= 0"
    )
    expect_error(prim_scan(list(s = nv_scalar(0)), x, "not a function", steps = 2L), "must be a function")
    expect_error(
      prim_scan(list(s = nv_scalar(0)), x, cumsum_body, steps = 2L, reverse = NA),
      "May not be NA"
    )
    expect_error(
      prim_scan(list(s = nv_scalar(0)), list(x = nv_scalar(1)), cumsum_body, steps = 1L),
      "at least one axis"
    )
  })

  it("supports nested carries and multiple out leaves", {
    x <- c(3, 1, 4, 1, 5)
    res <- prim_scan(
      list(acc = list(s = nv_scalar(0), m = nv_scalar(-Inf))),
      list(x = nv_array(x)),
      function(carry, v) {
        s <- carry$acc$s + v$x
        m <- nv_pmax(carry$acc$m, v$x)
        list(carry = list(acc = list(s = s, m = m)), out = list(sum = s, max = m))
      },
      steps = 5L
    )
    expect_named(res$out, c("sum", "max"))
    expect_equal(as.numeric(res$out$sum), cumsum(x))
    expect_equal(as.numeric(res$out$max), cummax(x))
    expect_equal(as.numeric(res$carry$acc$m), max(x))
  })

  it("slices multiple xs leaves in lockstep", {
    x <- c(1, 2, 3, 4)
    w <- c(10, 20, 30, 40)
    res <- prim_scan(
      list(s = nv_scalar(0)),
      list(x = nv_array(x), w = nv_array(w)),
      function(carry, v) {
        s <- carry$s + v$x * v$w
        list(carry = list(s = s), out = s)
      },
      steps = 4L
    )
    expect_equal(as.numeric(res$out), cumsum(x * w))
  })

  it("allows out = NULL for a carry-only loop", {
    res <- prim_scan(
      list(s = nv_scalar(0)),
      list(x = nv_array(c(1, 2, 3, 4))),
      function(carry, v) list(carry = list(s = carry$s + v$x), out = NULL),
      steps = 4L
    )
    expect_null(res$out)
    expect_equal(as.numeric(res$carry$s), 10)
  })

  it("handles a single step", {
    res <- prim_scan(list(s = nv_scalar(0)), list(x = nv_array(7)), cumsum_body, steps = 1L)
    expect_equal(as.numeric(res$out), 7)
    expect_equal(as.numeric(res$carry$s), 7)
  })

  it("nests inside another scan", {
    # Each `while` region declares its own block arguments; a nested scan
    # must not reuse the ids of the region enclosing it.
    m <- matrix(as.numeric(1:6), nrow = 2L)
    col_sums <- function(x) {
      prim_scan(
        list(s = nv_scalar(0)),
        list(x = x),
        function(carry, col) {
          inner <- prim_scan(
            list(s = carry$s),
            list(x = col$x),
            function(acc, e) list(carry = list(s = acc$s + e$x), out = NULL),
            steps = 2L
          )
          list(carry = list(s = inner$carry$s), out = inner$carry$s)
        },
        steps = 3L
      )
    }
    res <- col_sums(nv_array(m))
    expect_equal(as.numeric(res$out), cumsum(colSums(m)))
    expect_equal(as.numeric(res$carry$s), sum(m))

    jitted <- jit(function(x) col_sums(x)$out)
    expect_equal(as.numeric(jitted(nv_array(m))), cumsum(colSums(m)))
  })

  it("names the carry slot whose type changes", {
    expect_error(
      prim_scan(
        list(s = nv_scalar(0, dtype = "f32"), m = nv_scalar(0, dtype = "f32")),
        # Pinned so that `s` stays f32 and `m` is the only slot that changes;
        # at the f64 default `x` would widen `s` too and it would be reported
        # first.
        list(x = nv_array(c(1, 2, 3), dtype = "f32")),
        function(carry, x) {
          list(
            carry = list(s = carry$s + x$x, m = nv_convert(carry$m, "f64")),
            out = NULL
          )
        },
        steps = 3L
      ),
      "`m` enters as"
    )
  })

  it("emits no loop for 0 steps", {
    # The body slices a step off `xs`, which does not type-check against an
    # empty `xs`, so the rule has to skip the `while` rather than let its
    # condition stop it on the first test.
    x <- nv_array(numeric(), shape = 0L)
    f <- jit(function(x) {
      prim_scan(list(s = nv_scalar(0)), list(x = x), cumsum_body, steps = 0L)
    })
    res <- f(x)
    expect_equal(shape(res$out), 0L)
    expect_equal(as.numeric(res$carry$s), 0)

    eager <- prim_scan(list(s = nv_scalar(0)), list(x = x), cumsum_body, steps = 0L)
    expect_equal(shape(eager$out), 0L)
    expect_equal(as.numeric(eager$carry$s), 0)
  })

  it("traces the body once for a zero-step scan and keeps its output structure", {
    seen <- 0L
    res <- prim_scan(
      list(s = nv_scalar(2), m = nv_scalar(1L)),
      list(x = nv_array(numeric(), shape = 0L)),
      function(carry, v) {
        seen <<- seen + 1L
        list(
          carry = list(s = carry$s + v$x, m = carry$m + 1L),
          out = list(run = carry$s, flag = carry$m > 0L)
        )
      },
      steps = 0L
    )
    expect_equal(seen, 1L)
    expect_equal(as.numeric(res$carry$s), 2)
    expect_equal(as.integer(res$carry$m), 1L)
    expect_named(res$out, c("run", "flag"))
    expect_equal(shape(res$out$run), 0L)
    expect_equal(shape(res$out$flag), 0L)
    expect_equal(dtype(res$out$flag), as_dtype("bool"))
  })

  it("keeps the leading axes of a zero-step scan's outputs", {
    res <- prim_scan(
      list(s = nv_fill(0, shape = 3L)),
      list(x = nv_array(array(numeric(), dim = c(3L, 0L)))),
      cumsum_body,
      steps = 0L
    )
    expect_equal(shape(res$out), c(3L, 0L))
    expect_equal(as.numeric(res$carry$s), c(0, 0, 0))
  })
})

describe("prim_while", {
  it("works in simple case", {
    f <- jit(function(n) {
      nv_while(list(i = nv_scalar(1L)), \(i) i <= n, \(i) {
        i <- i + nv_scalar(1L)
        list(i = i)
      })
    })

    expect_equal(
      f(nv_scalar(10L)),
      list(i = nv_scalar(11L))
    )
  })

  it("can use literals in the loop", {
    f <- jit(function(n) {
      nv_while(list(i = nv_scalar(1L)), \(i) i <= n, \(i) {
        i <- i + 1L
        list(i = i)
      })
    })
    expect_equal(f(nv_scalar(10L)), list(i = nv_scalar(11L)))
  })

  it("works with two state variables", {
    f <- jit(function(n) {
      nv_while(
        list(i = nv_scalar(1L), s = nv_scalar(0L)),
        \(i, s) i <= n,
        \(i, s) {
          i <- i + nv_scalar(1L)
          s <- s + i
          list(i = i, s = s)
        }
      )
    })

    res <- f(nv_scalar(10L))
    expect_equal(
      res$i,
      nv_scalar(11L)
    )
    expect_equal(
      res$s,
      nv_scalar(sum(2:11))
    )
  })

  it("works with two states where one is unused", {
    f <- jit(function(n) {
      nv_while(
        list(i = nv_scalar(1L), j = nv_scalar(2L)),
        \(i, j) {
          # nolint
          i <= n
        },
        \(i, j) {
          i <- i + nv_scalar(1L)
          list(i = i, j = j)
        }
      ) # nolint
    })

    expect_equal(
      f(nv_scalar(10L)),
      list(i = nv_scalar(11L), j = nv_scalar(2L))
    )
  })

  it("works with nested state", {
    f <- jit(function(n) {
      nv_while(
        list(i = list(nv_scalar(1L))),
        \(i) {
          i[[1]] <= n
        },
        \(i) {
          i <- i[[1L]]
          i <- i + nv_scalar(1L)
          list(i = list(i))
        }
      )
    })
    expect_equal(
      f(nv_scalar(10L)),
      list(i = list(nv_scalar(11L)))
    )
  })

  it("works with literal initial state", {
    f <- jit(function(n, x) {
      i <- 1L
      out <- nv_while(list(i = i), \(i) i <= n, \(i) {
        i <- i + 1L
        list(i = i)
      })
      x + out$i
    })
    expect_equal(f(nv_scalar(10L), nv_scalar(5L)), nv_scalar(16L))
  })

  it("works with multi-element R array initial state", {
    f <- jit(function(n) {
      v <- array(c(1L, 2L, 3L))
      nv_while(list(i = nv_scalar(0L), v = v), \(i, v) i < n, \(i, v) {
        list(i = i + 1L, v = v + 1L)
      })
    })
    out <- f(nv_scalar(5L))
    expect_equal(out$i, nv_scalar(5L))
    expect_equal(out$v, nv_array(c(6L, 7L, 8L)))
  })

  it("errors", {
    # TODO:
  })
})

describe("prim_custom_gradient", {
  zero_rule <- function(x, out, grad, required) list()

  it("returns the result of fn", {
    f <- function(x) prim_custom_gradient(list(x = x), fn = function(x) x * x + 1, rule = zero_rule)
    expect_equal(jit(f)(nv_array(c(1, 2, 3))), nv_array(c(2, 5, 10)))
    # eagerly too
    expect_equal(f(nv_array(c(1, 2, 3))), nv_array(c(2, 5, 10)))
  })

  it("lowers fn in place, with no trace of rule", {
    f <- function(x) prim_custom_gradient(list(x = x), fn = function(x) exp(x), rule = zero_rule)
    graph <- trace_fn(f, list(x = nv_aval("f32", 2L)))
    mlir <- repr(stablehlo(graph)[[1L]])
    expect_match(mlir, "stablehlo.exponential")
    expect_no_match(mlir, "func.call|stablehlo.if|stablehlo.case")
  })

  it("passes arguments by name, in any order", {
    f <- jit(function(a, b) {
      prim_custom_gradient(
        list(b = b, a = a),
        fn = function(a, b) a - b,
        rule = function(a, b, out, grad, required) list()
      )
    })
    expect_equal(f(nv_scalar(1), nv_scalar(3)), nv_scalar(-2))
  })

  it("takes and returns trees", {
    f <- jit(function(p) {
      prim_custom_gradient(
        list(p = p),
        fn = function(p) list(s = p$w + p$b, d = list(p$w - p$b)),
        rule = function(p, out, grad, required) list()
      )
    })
    out <- f(list(w = nv_scalar(3), b = nv_scalar(1)))
    expect_equal(out, list(s = nv_scalar(4), d = list(nv_scalar(2))))
  })

  it("can capture values", {
    k <- nv_scalar(10)
    f <- jit(function(x) {
      y <- x + 1
      prim_custom_gradient(list(x = x), fn = function(x) x * k + y, rule = zero_rule)
    })
    expect_equal(f(nv_scalar(2)), nv_scalar(23))
  })

  it("materializes an R value in args at its default", {
    f <- jit(function(x) {
      prim_custom_gradient(
        list(x = x, c = 3),
        fn = function(x, c) x * c,
        rule = function(x, c, out, grad, required) list()
      )
    })
    expect_equal(f(nv_scalar(2)), nv_scalar(6))
  })

  it("runs a loop in fn", {
    f <- jit(function(x, n) {
      prim_custom_gradient(
        list(x = x, n = n),
        fn = function(x, n) {
          prim_while(
            init = list(i = 1L, y = x),
            cond = function(i, y) i < n,
            body = function(i, y) list(i = i + 1L, y = y * x)
          )$y
        },
        rule = function(x, n, out, grad, required) list()
      )
    })
    expect_equal(f(nv_scalar(2), nv_scalar(5L)), nv_scalar(32))
  })
})

describe("prim_chol", {
  random_spd <- function(n) {
    m <- matrix(rnorm(n * n), n, n)
    crossprod(m) + diag(n)
  }

  it("matches base R chol() for either triangle in f32 and f64", {
    withr::local_seed(1L)
    A <- random_spd(20L)
    for (dt in c("f32", "f64")) {
      tol <- if (dt == "f64") 1e-10 else 1e-4
      x <- nv_array(A, dtype = dt)
      U <- prim_chol(x, lower = FALSE)
      L <- prim_chol(x, lower = TRUE)
      expect_dtype(U, dt)
      expect_equal(as_array(U), chol(A), tolerance = tol)
      expect_equal(as_array(L), t(chol(A)), tolerance = tol)
    }
  })

  it("reads only the triangle it factors, as base R chol() does", {
    withr::local_seed(1L)
    A <- random_spd(5L)
    upper <- A
    upper[lower.tri(upper)] <- 0
    lower <- A
    lower[upper.tri(lower)] <- 0
    U <- as_array(prim_chol(nv_array(upper, dtype = "f64"), lower = FALSE))
    L <- as_array(prim_chol(nv_array(lower, dtype = "f64"), lower = TRUE))
    expect_equal(U, chol(A))
    expect_equal(L, t(chol(A)))
    # in a batch, each matrix is read the same way
    Ub <- as_array(prim_chol(nv_array(array(c(upper, upper), c(5L, 5L, 2L)), dtype = "f64"), lower = FALSE))
    expect_equal(Ub[,, 2L], chol(A))
  })

  it("zeros out the triangle it does not compute", {
    A <- nv_matrix(c(4, 2, 2, 3), nrow = 2, dtype = "f64")
    expect_equal(as_array(prim_chol(A, lower = TRUE))[1L, 2L], 0)
    expect_equal(as_array(prim_chol(A, lower = FALSE))[2L, 1L], 0)
  })

  it("fills the factor of a matrix that is not positive definite with NaN", {
    A <- diag(c(1, 2, -1, 3))
    for (dt in c("f32", "f64")) {
      for (lower in c(TRUE, FALSE)) {
        out <- as_array(prim_chol(nv_array(A, dtype = dt), lower = lower))
        tri <- if (lower) lower.tri(A, diag = TRUE) else upper.tri(A, diag = TRUE)
        expect_true(all(is.nan(out[tri])))
        expect_true(all(out[!tri] == 0))
      }
    }
  })

  it("factors every matrix of a batch along the trailing axes, and only the failing one to NaN", {
    withr::local_seed(2L)
    n <- 5L
    a <- array(0, c(n, n, 2L, 3L))
    for (i in 1:2) {
      for (j in 1:3) {
        a[,, i, j] <- random_spd(n)
      }
    }
    a[,, 1L, 2L] <- -diag(n)
    for (lower in c(TRUE, FALSE)) {
      out <- as_array(prim_chol(nv_array(a, dtype = "f64"), lower = lower))
      tri <- if (lower) lower.tri(diag(n), diag = TRUE) else upper.tri(diag(n), diag = TRUE)
      for (i in 1:2) {
        for (j in 1:3) {
          if (i == 1L && j == 2L) {
            expect_true(all(is.nan(out[,, i, j][tri])))
          } else {
            expected <- chol(a[,, i, j])
            expect_equal(out[,, i, j], if (lower) t(expected) else expected, tolerance = 1e-10)
          }
        }
      }
    }
  })
})

describe("prim_triangular_solve", {
  it("solves a lower triangular system, with and without transposing a", {
    # Solve L %*% x = b where L = [[3, 0], [1, 2]]
    L <- nv_matrix(c(3, 1, 0, 2), nrow = 2, dtype = "f64")
    b <- nv_matrix(c(6, 5), nrow = 2, dtype = "f64")
    x <- as_array(prim_triangular_solve(
      L,
      b,
      left_side = TRUE,
      lower = TRUE,
      unit_diagonal = FALSE,
      transpose_a = FALSE
    ))
    # x = L^{-1} b: 3*x1 = 6 -> x1 = 2; x1 + 2*x2 = 5 -> x2 = 1.5
    expect_equal(c(x), c(2, 1.5), tolerance = 1e-5)

    # Verify: solve with transpose_a = TRUE
    x2 <- as_array(prim_triangular_solve(
      L,
      b,
      left_side = TRUE,
      lower = TRUE,
      unit_diagonal = FALSE,
      transpose_a = TRUE
    ))
    # L^T x = b: [[3,1],[0,2]] x = [6,5] -> 2*x2=5 -> x2=2.5; 3*x1+x2=6 -> x1=7/6
    expect_equal(c(x2), c(7 / 6, 2.5), tolerance = 1e-5)
  })

  it("solves a batch of right-side, transposed systems through trsm on CPU", {
    withr::local_seed(1L)
    a <- array(rnorm(18L), c(3L, 3L, 2L))
    b <- array(rnorm(24L), c(4L, 3L, 2L))
    for (i in 1:2) {
      diag(a[,, i]) <- 3
    }
    x <- as_array(prim_triangular_solve(
      nv_array(a, dtype = "f64"),
      nv_array(b, dtype = "f64"),
      left_side = FALSE,
      lower = TRUE,
      unit_diagonal = FALSE,
      transpose_a = TRUE
    ))
    for (i in 1:2) {
      l <- a[,, i]
      l[upper.tri(l)] <- 0
      expect_equal(x[,, i], b[,, i] %*% solve(t(l)), tolerance = 1e-10)
    }
  })
})

# Sanity smoke tests for the linalg primitives.
# All of these custom calls are already properly tested in pjrt.
# Here we just test the anvl wiring.

# `prim` on a batch of matrices `x`, of shape (m, n, 2, 3), gives what it gives
# on each matrix alone, at the matrix's position in the trailing batch axes.
expect_decomposes_batch <- function(prim, x) {
  out <- lapply(prim(nv_array(x, dtype = "f64")), as_array)
  for (i in 1:2) {
    for (j in 1:3) {
      one <- lapply(prim(nv_array(x[,, i, j], dtype = "f64")), as_array)
      for (nm in names(one)) {
        expect_equal(dim(out[[nm]]), c(dim(one[[nm]]) %||% length(one[[nm]]), 2L, 3L))
        n <- length(dim(out[[nm]]))
        slice <- do.call(`[`, c(list(out[[nm]]), rep(list(TRUE), n - 2L), list(i, j)))
        expect_equal(as.numeric(slice), as.numeric(one[[nm]]), tolerance = 1e-10, info = nm)
      }
    }
  }
}

describe("prim_qr", {
  it("decomposes a tall matrix", {
    # Use a rectangular (m > n) matrix so the reduced-QR shapes (m, k) and
    # (k, n) with k = min(m, n) are visibly different and worth checking.
    m <- 4L
    n <- 2L
    k <- min(m, n)
    A <- nv_matrix(c(12, 6, -4, 1, -51, 167, 24, 5), nrow = m, dtype = "f64")
    out <- prim_qr(A)
    expect_named(out, c("Q", "R"))
    Q <- as_array(out$Q)
    R <- as_array(out$R)
    expect_equal(dim(Q), c(m, k))
    expect_equal(dim(R), c(k, n))
    expect_equal(Q %*% R, as_array(A), tolerance = 1e-5)
    # Documented: Q has orthonormal columns, R is upper triangular.
    expect_equal(t(Q) %*% Q, diag(k), tolerance = 1e-5)
    expect_equal(R[lower.tri(R)], rep(0, sum(lower.tri(R))))
  })

  it("decomposes a wide matrix", {
    # With m < n, k = m and R spans all rows of the packed factor.
    A <- nv_matrix(c(2, 1, -1, 3, 0, 4), nrow = 2L, dtype = "f64")
    out <- prim_qr(A)
    Q <- as_array(out$Q)
    R <- as_array(out$R)
    expect_equal(dim(Q), c(2L, 2L))
    expect_equal(dim(R), c(2L, 3L))
    expect_equal(Q %*% R, as_array(A), tolerance = 1e-5)
    expect_equal(R[lower.tri(R)], rep(0, sum(lower.tri(R))))
  })

  it("decomposes a batch of matrices, tall and wide", {
    withr::local_seed(1L)
    expect_decomposes_batch(prim_qr, array(rnorm(4L * 2L * 6L), c(4L, 2L, 2L, 3L)))
    expect_decomposes_batch(prim_qr, array(rnorm(2L * 4L * 6L), c(2L, 4L, 2L, 3L)))
  })

  it("lowers without a transpose", {
    expect_lowers_without_transpose(prim_qr, list(x = nv_aval("f64", c(4L, 2L))))
    expect_lowers_without_transpose(prim_qr, list(x = nv_aval("f64", c(2L, 4L))))
    expect_lowers_without_transpose(prim_qr, list(x = nv_aval("f64", c(2L, 4L, 5L))))
  })

  it("rejects invalid inputs", {
    vec <- nv_array(c(1, 2, 3), dtype = "f32")
    expect_error(prim_qr(vec), "must have at least 2 axes")
    empty <- nv_matrix(numeric(0), nrow = 0, ncol = 2, dtype = "f32")
    expect_error(prim_qr(empty), "zero-sized")
    int_mat <- nv_matrix(1:4, nrow = 2, dtype = "i32")
    expect_error(prim_qr(int_mat), "float data type")
  })
})

describe("prim_lu", {
  it("decomposes a square matrix", {
    A <- nv_matrix(c(4, 3, 6, 3), nrow = 2, dtype = "f64")
    out <- prim_lu(A)
    expect_named(out, c("LU", "pivots", "permutation"))
    expect_shape(out$LU, c(2L, 2L))
    expect_shape(out$pivots, 2L)
    expect_shape(out$permutation, 2L)
    LU <- as_array(out$LU)
    pivots <- as_array(out$pivots)
    # `as.integer()`: the permutation follows the default integer data type, and
    # an `i64` array materializes as a `bit64::integer64`, which cannot index.
    permutation <- as.integer(as_array(out$permutation))
    # Documented: pivots are 1-based, each in 1..m; permutation is a 1-based
    # permutation of 1..m such that (P %*% A)[i, ] == A[permutation[i], ].
    expect_true(all(pivots >= 1L & pivots <= nrow(LU)))
    expect_setequal(permutation, seq_len(nrow(LU)))
    # Reconstruct: L unit-lower-triangular, U upper-triangular; P A == L U.
    L <- LU
    L[upper.tri(L)] <- 0
    diag(L) <- 1
    U <- LU
    U[lower.tri(U)] <- 0
    A_mat <- as_array(A)
    expect_equal(L %*% U, A_mat[permutation, , drop = FALSE], tolerance = 1e-5)
  })

  it("decomposes a batch of matrices, tall and wide", {
    withr::local_seed(1L)
    expect_decomposes_batch(prim_lu, array(rnorm(4L * 2L * 6L), c(4L, 2L, 2L, 3L)))
    expect_decomposes_batch(prim_lu, array(rnorm(2L * 4L * 6L), c(2L, 4L, 2L, 3L)))
  })

  it("lowers without a transpose", {
    expect_lowers_without_transpose(prim_lu, list(x = nv_aval("f64", c(4L, 2L))))
    expect_lowers_without_transpose(prim_lu, list(x = nv_aval("f64", c(2L, 4L))))
    expect_lowers_without_transpose(prim_lu, list(x = nv_aval("f64", c(2L, 4L, 5L))))
  })

  it("rejects invalid inputs", {
    vec <- nv_array(c(1, 2, 3), dtype = "f32")
    expect_error(prim_lu(vec), "must have at least 2 axes")
    empty <- nv_matrix(numeric(0), nrow = 0, ncol = 2, dtype = "f32")
    expect_error(prim_lu(empty), "zero-sized")
    int_mat <- nv_matrix(1:4, nrow = 2, dtype = "i32")
    expect_error(prim_lu(int_mat), "float data type")
  })
})

describe("prim_svd", {
  expect_thin_svd <- function(A) {
    m <- nrow(A)
    n <- ncol(A)
    k <- min(m, n)
    out <- prim_svd(A)
    expect_named(out, c("d", "u", "vt"))
    d <- as_array(out$d)
    u <- as_array(out$u)
    vt <- as_array(out$vt)
    expect_equal(dim(u), c(m, k))
    expect_equal(length(d), k)
    expect_equal(dim(vt), c(k, n))
    expect_equal(u %*% diag(d) %*% vt, as_array(A), tolerance = 1e-5)
    expect_true(all(d >= 0))
    expect_equal(d, sort(d, decreasing = TRUE))
    expect_equal(t(u) %*% u, diag(k), tolerance = 1e-5)
    expect_equal(vt %*% t(vt), diag(k), tolerance = 1e-5)
  }

  it("decomposes a tall matrix", {
    # Returns `vt` (LAPACK form, shape (k, n)) — not `v` like base::svd().
    A <- nv_matrix(c(1, 0, 0, 1, 0, 1), nrow = 3L, dtype = "f64")
    expect_thin_svd(A)
  })

  # On CUDA this exercises the layout-flip path in prim_svd[["stablehlo"]]
  # (transposed = TRUE + column-major x / U / Vt layouts), which the
  # cuSOLVER FFI handler resolves by swapping m / n and the U / Vt slots.
  it("decomposes a wide matrix", {
    A <- nv_matrix(c(1, 0, 0, 1, 0, 1), nrow = 2L, dtype = "f64")
    expect_thin_svd(A)
  })

  it("decomposes a batch of matrices, tall and wide", {
    withr::local_seed(1L)
    expect_decomposes_batch(prim_svd, array(rnorm(4L * 2L * 6L), c(4L, 2L, 2L, 3L)))
    expect_decomposes_batch(prim_svd, array(rnorm(2L * 4L * 6L), c(2L, 4L, 2L, 3L)))
  })

  it("lowers without a transpose", {
    expect_lowers_without_transpose(prim_svd, list(x = nv_aval("f64", c(4L, 2L))))
    expect_lowers_without_transpose(prim_svd, list(x = nv_aval("f64", c(2L, 4L))))
    expect_lowers_without_transpose(prim_svd, list(x = nv_aval("f64", c(2L, 4L, 5L))))
  })

  it("rejects invalid inputs", {
    vec <- nv_array(c(1, 2, 3), dtype = "f32")
    expect_error(prim_svd(vec), "must have at least 2 axes")
    empty <- nv_matrix(numeric(0), nrow = 0, ncol = 2, dtype = "f32")
    expect_error(prim_svd(empty), "zero-sized")
    int_mat <- nv_matrix(1:4, nrow = 2, dtype = "i32")
    expect_error(prim_svd(int_mat), "float data type")
  })
})

describe("prim_eigh", {
  it("decomposes a symmetric matrix", {
    A <- nv_matrix(c(2, 1, 1, 2), nrow = 2, dtype = "f64")
    out <- prim_eigh(A)
    # Names and order match base::eigen(): values, vectors.
    expect_named(out, c("values", "vectors"))
    values <- as_array(out$values)
    vectors <- as_array(out$vectors)
    expect_equal(length(values), 2L)
    expect_equal(dim(vectors), c(2L, 2L))
    expect_equal(
      vectors %*% diag(values) %*% t(vectors),
      as_array(A),
      tolerance = 1e-5
    )
    # Documented: values in ascending order; vectors has orthonormal columns.
    expect_equal(values, sort(values))
    expect_equal(t(vectors) %*% vectors, diag(ncol(vectors)), tolerance = 1e-5)
  })

  it("decomposes a batch of matrices", {
    withr::local_seed(1L)
    expect_decomposes_batch(prim_eigh, array(rnorm(3L * 3L * 6L), c(3L, 3L, 2L, 3L)))
  })

  it("lowers without a transpose", {
    expect_lowers_without_transpose(prim_eigh, list(x = nv_aval("f64", c(3L, 3L))))
    expect_lowers_without_transpose(prim_eigh, list(x = nv_aval("f64", c(3L, 3L, 5L))))
  })

  it("rejects invalid inputs", {
    vec <- nv_array(c(1, 2, 3), dtype = "f32")
    expect_error(prim_eigh(vec), "must have at least 2 axes")
    empty <- nv_matrix(numeric(0), nrow = 0, ncol = 0, dtype = "f32")
    expect_error(prim_eigh(empty), "zero-sized")
    int_mat <- nv_matrix(1:4, nrow = 2, dtype = "i32")
    expect_error(prim_eigh(int_mat), "float data type")
    rect <- nv_matrix(1:6, nrow = 2, dtype = "f32")
    expect_error(prim_eigh(rect), "square")
  })
})


test_that("error when multiplying lists in if-statement", {
  f <- jit(function(pred, x) {
    prim_if(pred, \() x + x, \() x * x)
  })
  expect_error(
    f(nv_scalar(FALSE), list(nv_scalar(2))),
    "non-numeric argument to binary operator"
  )
})

test_that("prim_is_finite", {
  x <- nv_array(c(1.0, Inf, -Inf, NaN), dtype = "f32")
  expect_equal(prim_is_finite(x), nv_array(c(TRUE, FALSE, FALSE, FALSE), dtype = "bool"))
})

test_that("prim_clamp", {
  x <- nv_array(c(-2.0, -0.5, 0.5, 2.0), dtype = "f32")
  lo <- nv_broadcast_to(nv_scalar(-1.0, "f32"), shape(x))
  hi <- nv_broadcast_to(nv_scalar(1.0, "f32"), shape(x))
  expected <- nv_array(c(-1.0, -0.5, 0.5, 1.0), dtype = "f32")
  expect_equal(prim_clamp(x, lo, hi), expected)
  expect_equal(prim_clamp(x, -1, 1), expected)
  # a scalar `x` is broadcast to the shape of bounds that are arrays
  expect_equal(
    prim_clamp(0, nv_array(c(-1, 0.5, 1), dtype = "f32"), 2),
    nv_array(c(0, 0.5, 1), dtype = "f32")
  )
})

describe("prim_poisson_series", {
  # A reference that sums the series term by term in double precision. Where
  # lambda <= k this is lambda / (k + 1) + lambda^2 / ((k + 1)(k + 2)) + ...,
  # and elsewhere it is k / lambda + k (k - 1) / lambda^2 + ..., which has k
  # terms.
  ref_series <- function(k, lambda) {
    mapply(
      function(k, lambda) {
        s <- 0
        t <- 1
        j <- 0
        repeat {
          r <- if (lambda <= k) lambda / (k + j + 1) else max(k - j, 0) / lambda
          t <- t * r
          if (t <= s * 2^-60) {
            break
          }
          s <- s + t
          j <- j + 1
        }
        s
      },
      k,
      lambda
    )
  }
  # Counts above and below their means, all in the regions where `ppois_raw()`
  # uses the series.
  k <- c(0, 0, 1, 3, 5, 10, 40, 100, 150, 1000, 1, 4, 10, 30, 90, 900)
  lambda <- c(0.5, 7, 1, 2.5, 0.1, 9, 33, 100, 120, 900, 3, 20, 40, 60, 130, 1200)
  # Runs the primitive with or without the CPU kernel. To go without it, we
  # mock `use_cpu_kernel()` for the duration of the call. We make a fresh jit()
  # each time, because the choice is made when a function is compiled, and the
  # compile cache doesn't know about the mock.
  series <- function(k, lambda, kernel = TRUE) {
    if (!kernel) {
      local_mocked_bindings(use_cpu_kernel = function(x) FALSE)
    }
    jit(\(k, lambda) prim_poisson_series(k, lambda))(k, lambda)
  }

  it("calls the kernel on the CPU and lowers the R implementation elsewhere", {
    g <- trace_fn(\(k, lambda) prim_poisson_series(k, lambda), list(nv_aval("f64", 3L), nv_aval("f64", integer())))
    cpu <- repr(stablehlo(g, platform = "cpu")[[1L]])
    expect_match(cpu, "@anvl_poisson_series", fixed = TRUE)
    expect_no_match(cpu, "stablehlo.while", fixed = TRUE)
    cuda <- repr(stablehlo(g, platform = "cuda")[[1L]])
    expect_no_match(cuda, "anvl_poisson_series", fixed = TRUE)
    expect_match(cuda, "stablehlo.while", fixed = TRUE)
  })

  it("sums the upper series where lambda <= k and the lower one elsewhere", {
    for (dt in c("f32", "f64")) {
      out <- as.vector(series(nv_array(k, dtype = dt), nv_array(lambda, dtype = dt)))
      # The reference uses the inputs after rounding them to the data type.
      kk <- as.vector(nv_array(k, dtype = dt))
      ll <- as.vector(nv_array(lambda, dtype = dt))
      expect_equal(out, ref_series(kk, ll), tolerance = if (dt == "f32") 1e-6 else 1e-14, info = dt)
    }
  })

  it("agrees with the plain StableHLO lowering used off the CPU", {
    for (dt in c("f32", "f64")) {
      x <- nv_array(k, dtype = dt)
      y <- nv_array(lambda, dtype = dt)
      expect_equal(
        as.vector(series(x, y, kernel = TRUE)),
        as.vector(series(x, y, kernel = FALSE)),
        tolerance = if (dt == "f32") 1e-6 else 1e-14,
        info = dt
      )
    }
  })

  it("broadcasts a scalar operand and keeps the shape", {
    lam <- nv_scalar(4, dtype = "f64")
    m <- nv_array(c(0, 1, 5, 10, 2, 3), shape = c(2L, 3L), dtype = "f64")
    out <- series(m, lam)
    expect_equal(shape(out), c(2L, 3L))
    expect_equal(c(as_array(out)), ref_series(c(0, 1, 5, 10, 2, 3), 4), tolerance = 1e-14)
    out <- series(nv_scalar(10, dtype = "f64"), nv_array(c(5, 8, 20), dtype = "f64"))
    expect_equal(as.vector(out), ref_series(10, c(5, 8, 20)), tolerance = 1e-14)
    expect_equal(
      as.vector(series(nv_scalar(3, dtype = "f32"), nv_scalar(2, dtype = "f32"))),
      ref_series(3, 2),
      tolerance = 1e-6
    )
  })

  it("is zero without terms, small for a tiny mean, and NaN for NaN", {
    out <- as.vector(series(
      nv_array(c(0, 5, NaN, 3), dtype = "f64"),
      nv_array(c(2, 1e-310, 1, NaN), dtype = "f64")
    ))
    expect_identical(out[[1L]], 0)
    # With a tiny lambda the first term underflows. Callers treat any sum below
    # the smallest normal number as having underflowed, so that is all we check.
    expect_true(out[[2L]] < 2^-1022)
    expect_true(all(is.nan(out[3:4])))
  })

  it("gives an element the same result whatever its neighbours and the batch size", {
    # Some of these elements need many more terms than others, so neighbouring
    # lanes stop at different times. A batch this size is also split across
    # several threads.
    kk <- rep(k, 2000)
    ll <- rep(lambda, 2000)
    for (dt in c("f32", "f64")) {
      alone <- as.vector(series(nv_array(k, dtype = dt), nv_array(lambda, dtype = dt)))
      batch <- as.vector(series(nv_array(kk, dtype = dt), nv_array(ll, dtype = dt)))
      expect_identical(batch, rep(alone, 2000), info = dt)
      one <- vapply(
        seq_along(k),
        \(i) as.vector(series(nv_scalar(k[i], dtype = dt), nv_scalar(lambda[i], dtype = dt))),
        numeric(1L)
      )
      expect_identical(one, alone, info = dt)
    }
  })
})

describe("the elementwise primitives", {
  it("record a scalar operand as it is and broadcast it in the lowering", {
    graph <- trace_fn(
      \(x, y) prim_add(prim_mul(x, 2), y),
      list(x = nv_aval("f32", c(2L, 3L)), y = nv_aval("f32", integer()))
    )
    expect_equal(vapply(graph$statements, \(call) call$primitive$name, character(1L)), c("mul", "add"))
    expect_equal(shape(graph$outputs[[1L]]), c(2L, 3L))
    out <- jit(\(x, y) prim_add(prim_mul(x, 2), y))(
      nv_array(1:6, shape = c(2L, 3L), dtype = "f32"),
      nv_scalar(1, "f32")
    )
    expect_equal(out, nv_array(seq(3, 13, by = 2), shape = c(2L, 3L), dtype = "f32"))
  })

  it("refuse two operands that are arrays of different shapes", {
    expect_error(
      prim_add(nv_array(1:4), nv_array(1:6)),
      "must have the same shape, unless one of them is a scalar"
    )
  })
})

test_that("prim_rev", {
  x <- nv_array(1:5, dtype = "i32")
  expect_equal(prim_rev(x, 1L), nv_array(5:1, dtype = "i32"))

  # 2D reverse
  x2 <- nv_matrix(1:6, nrow = 2, ncol = 3, dtype = "i32")
  expect_equal(prim_rev(x2, 2L), nv_matrix(c(5L, 6L, 3L, 4L, 1L, 2L), nrow = 2, ncol = 3, dtype = "i32"))
})

test_that("prim_iota", {
  expect_equal(prim_iota(1L, 5L, "i32", start = 0L), nv_array(0:4, dtype = "i32"))

  expect_equal(prim_iota(1L, 5L, "i32", start = 1L), nv_array(1:5, dtype = "i32"))

  # 2D along first axis (default start = 1)
  expected <- matrix(c(1L, 2L, 3L, 1L, 2L, 3L), 3, 2)
  expect_equal(prim_iota(1L, c(3L, 2L), "i32"), nv_array(expected, dtype = "i32"))
})

test_that("prim_rev negative dims", {
  x <- nv_matrix(1:6, nrow = 2, ncol = 3, dtype = "i32")
  expect_equal(prim_rev(x, axes = -1L), prim_rev(x, axes = 2L))
  expect_equal(prim_rev(x, axes = c(-1L, -2L)), prim_rev(x, axes = c(2L, 1L)))
})

test_that("prim_iota negative dim", {
  expect_equal(prim_iota(-1L, c(3L, 2L), "i32"), prim_iota(2L, c(3L, 2L), "i32"))
  expect_error(prim_iota(-3L, c(3L, 2L), "i32"), "between 1 and 2, or between -2 and -1")
})

test_that("prim_popcnt", {
  x <- nv_array(c(0L, 1L, 2L, 3L, 7L, 255L), dtype = "i32")
  expect_equal(prim_popcnt(x), nv_array(c(0L, 1L, 1L, 2L, 3L, 8L), dtype = "i32"))
})

test_that("prim_gather", {
  # Simple 1D gather: select elements at specific indices
  x <- nv_array(c(10L, 20L, 30L, 40L, 50L), dtype = "i32")
  indices <- nv_array(c(1L, 3L, 5L), dtype = "i64", shape = c(3, 1))
  out <- prim_gather(
    x = x,
    start_indices = indices,
    slice_sizes = c(1L),
    offset_axes = integer(),
    collapsed_slice_axes = 1L,
    x_batching_axes = integer(),
    start_indices_batching_axes = integer(),
    start_index_map = 1L,
    index_vector_axis = 2L,
    indices_are_sorted = FALSE,
    unique_indices = FALSE
  )
  expect_equal(out, nv_array(c(10L, 30L, 50L), dtype = "i32"))
})

test_that("prim_scatter", {
  # Simple 1D scatter: update elements at specific indices
  f <- jit(function(x, indices, updates) {
    prim_scatter(
      x = x,
      scatter_indices = indices,
      update = updates,
      update_window_axes = integer(),
      inserted_window_axes = 1L,
      x_batching_axes = integer(),
      scatter_indices_batching_axes = integer(),
      scatter_axes_to_x_axes = 1L,
      index_vector_axis = 2L,
      indices_are_sorted = FALSE,
      unique_indices = TRUE,
      update_fn = function(old, new) new
    )
  })

  x <- nv_array(c(1L, 2L, 3L, 4L, 5L), dtype = "i32")
  indices <- nv_array(c(1L, 3L, 5L), dtype = "i64", shape = c(3, 1))
  updates <- nv_array(c(100L, 300L, 500L), dtype = "i32")
  out <- f(x, indices, updates)
  expect_equal(out, nv_array(c(100L, 2L, 300L, 4L, 500L), dtype = "i32"))
})

test_that("prim_print", {
  f <- jit(function(x) prim_print(x))
  x <- nv_array(c(1.0, 2.0, 3.0), dtype = "f32")
  expect_snapshot({
    out <<- f(x)
  })
  expect_equal(x, out)
})

describe("prim_print", {
  it("prints an array with a size-0 axis", {
    x <- nv_array(array(numeric(), c(2L, 0L, 3L)), dtype = "f32")
    expect_snapshot(out <- jit(function(x) prim_print(x))(x))
    expect_equal(shape(out), c(2L, 0L, 3L))
  })
})

test_that("prim_print shows the R type where a value has no data type yet", {
  # The snapshot records the data type the footer names, so it is pinned to the
  # registered pair rather than whatever the run configured.
  local_registered_default_dtypes()
  # A print is not a use site that settles an R value: reporting the data type
  # this call materializes it at would name one nothing else in the program has
  # -- here `x` is uploaded at f64 for the addition. Rendering the value does
  # need a data type, so the footer says which one it used.
  g <- jit(function(x) {
    prim_print(x)
    x + nv_scalar(0.3, "f64")
  })
  expect_snapshot(invisible(g(1)))
  # The shape and the R storage type are known, and are reported.
  h <- jit(function(x) prim_print(x))
  expect_snapshot(invisible(h(matrix(1:4, nrow = 2))))
})

test_that("prim_print hands its argument back untouched", {
  # A print is an observation: it must not change what the program computes. `x`
  # stays unmaterialized, so the multiplication still sees a value with no data
  # type and settles it at f64 -- materializing it at its default first would
  # have rounded it through f32.
  with_print <- jit(function(x) prim_print(x) * nv_scalar(1, dtype = "f64"))
  without <- jit(function(x) x * nv_scalar(1, dtype = "f64"))
  # `expect_output()` hands the value back, so the print is checked without an
  # assignment buried in the call.
  out <- expect_output(with_print(sqrt(2)))
  expect_identical(as_array(out), sqrt(2))
  expect_identical(as_array(out), as_array(without(sqrt(2))))

  # A value that already has a data type comes back as itself.
  x <- nv_array(c(1, 2, 3), dtype = "f32")
  same <- expect_output(jit(function(x) prim_print(x))(x))
  expect_equal(same, x)
})

describe("prim_optimization_barrier", {
  x <- nv_array(c(1, 4, 9), dtype = "f64")
  i <- nv_array(1:6, shape = c(2L, 3L), dtype = "i32")
  p <- nv_scalar(TRUE)
  a <- nv_array(as.double(1:24), shape = c(2L, 3L, 4L), dtype = "f32")
  empty <- nv_array(numeric(), shape = c(0L, 2L), dtype = "f32")

  it("returns its arrays unchanged, with their names", {
    xs <- list(x = x, i = i, p = p, a = a, empty = empty)
    expect_equal(prim_optimization_barrier(xs), xs)
    expect_equal(jit(prim_optimization_barrier)(xs), xs)
  })

  it("takes a single array, in a list of its own", {
    expect_equal(prim_optimization_barrier(list(x)), list(x))
  })

  it("passes the values computed before it on to what comes after it", {
    f <- jit(function(x) {
      out <- prim_optimization_barrier(list(a = sqrt(x), b = x * 2))
      out$a + out$b
    })
    expect_equal(f(x), nv_array(c(3, 10, 21), dtype = "f64"))
  })

  it("lowers to one barrier over all of its arrays", {
    f <- function(x, i) prim_optimization_barrier(list(x, i))
    graph <- trace_fn(f, list(x = nv_aval("f32", 3L), i = nv_aval("i32", c(2L, 3L))))
    mlir <- repr(stablehlo(graph)[[1L]])
    expect_length(gregexpr("stablehlo.optimization_barrier", mlir, fixed = TRUE)[[1L]], 1L)
    # an array of R shape (2, 3) is the XLA tensor 3x2 (see R/lowering-axes.R)
    expect_match(mlir, "(tensor<3xf32>, tensor<3x2xi32>) -> (tensor<3xf32>, tensor<3x2xi32>)", fixed = TRUE)
  })

  it("takes a list of arrays, not an array", {
    expect_error(prim_optimization_barrier(x), "non-empty list")
    expect_error(prim_optimization_barrier(list()), "non-empty list")
  })
})

describe("prim_sort", {
  it("sorts a 1D vector", {
    x <- nv_array(c(3, 1, 4, 2, 5))
    expect_equal(prim_sort(list(x), axis = 1L)[[1L]], nv_array(c(1, 2, 3, 4, 5)))
  })

  it("sorts each row (axis = 2) of a matrix", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(prim_sort(list(m), axis = 2L)[[1L]], nv_matrix(c(1, 3, 5, 0, 2, 4), nrow = 2, byrow = TRUE))
  })

  it("variadic: carried array is permuted by the key", {
    x <- nv_array(c(3, 1, 4, 2, 5))
    idx <- nv_iota(axis = 1L, shape = 5L, dtype = "i64")
    out <- prim_sort(list(x, idx), axis = 1L)
    expect_equal(
      out,
      list(nv_array(c(1, 2, 3, 4, 5)), nv_array(c(2L, 4L, 1L, 3L, 5L), dtype = "i64"))
    )
  })

  it("float ascending: all NaN values land at the end regardless of sign", {
    out <- as.numeric(prim_sort(list(arr(c(NaN, 1, 2, -NaN))), axis = 1L)[[1L]])
    expect_equal(out[1:2], c(1, 2))
    expect_true(all(is.nan(out[3:4])))
  })

  it("float descending: NaN values land at the beginning", {
    out <- as.numeric(
      prim_sort(list(arr(c(1, NaN, 2, -NaN))), axis = 1L, decreasing = TRUE)[[1L]]
    )
    expect_true(all(is.nan(out[1:2])))
    expect_equal(out[3:4], c(2, 1))
  })

  it("float ordering interleaves -Inf, finite, +Inf, NaN correctly", {
    out <- as.numeric(
      prim_sort(list(arr(c(-0, 1, -1, 0, NaN, Inf, -Inf))), axis = 1L)[[1L]]
    )
    # -Inf < -1 < {-0, +0} (tied) < 1 < +Inf < NaN
    expect_equal(out[1:2], c(-Inf, -1))
    expect_equal(out[3:4], c(0, 0))
    expect_equal(out[5:6], c(1, Inf))
    expect_true(is.nan(out[7]))
  })

  it("argsort puts NaN positions last under ascending sort", {
    x <- arr(c(1, NaN, 2, -NaN))
    idx <- nv_iota(axis = 1L, shape = 4L, dtype = "i32")
    perm <- as.integer(prim_sort(list(x, idx), axis = 1L)[[2L]])
    # values at perm[1:2] are non-NaN (positions of 1 and 2 = 1 and 3),
    # perm[3:4] are the NaN positions in some order
    expect_equal(perm[1:2], c(1L, 3L))
    expect_setequal(perm[3:4], c(2L, 4L))
  })

  it("integer keys are unaffected by the float canonicalization path", {
    x <- nv_array(c(3L, 1L, 4L, 1L, 5L))
    expect_equal(prim_sort(list(x), axis = 1L)[[1L]], nv_array(c(1L, 1L, 3L, 4L, 5L)))
  })

  it("stable sort: signed zeros and NaNs canonicalize to equal keys, so argsort is 1:n", {
    # -0/+0 collapse to +0, -NaN/+NaN collapse to +NaN, so within each group
    # all keys compare equal under TOTALORDER. With stable = TRUE the input
    # order must be preserved, giving indices 1:n (0s before NaNs).
    x <- arr(c(-0, 0, 0, -0, -NaN, NaN, -NaN, NaN))
    idx <- nv_iota(axis = 1L, shape = 8L, dtype = "i32")
    perm <- as.integer(prim_sort(list(x, idx), axis = 1L, stable = TRUE)[[2L]])
    expect_equal(perm, 1:8)
  })

  it("accepts a negative dim", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(prim_sort(list(m), axis = -1L)[[1L]], prim_sort(list(m), axis = 2L)[[1L]])
    expect_error(prim_sort(list(m), axis = -3L), "between 1 and 2, or between -2 and -1")
  })
})

describe("prim_top_k", {
  it("returns values and indices along axis 1", {
    out <- prim_top_k(nv_array(c(3, 1, 4, 1, 5, 9, 2, 6)), k = 3L, indices = TRUE)
    expect_length(out, 2L)
    expect_named(out, c("values", "indices"))
    expect_equal(as.vector(out$values), c(9, 6, 5))
    expect_equal(as.vector(out$indices), c(6L, 8L, 5L))
    expect_dtype(out$indices, default_int())
  })

  it("operates per column on a matrix", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 3)
    out <- prim_top_k(m, k = 2L, indices = TRUE)
    expect_equal(as_array(out[[1L]]), matrix(c(5, 3, 4, 2), nrow = 2))
    expect_equal(as_array(out[[2L]]), matrix(c(3L, 1L, 2L, 1L), nrow = 2))
  })

  it("treats the trailing axes as batch axes", {
    withr::local_seed(1L)
    x <- array(rnorm(5L * 3L * 2L), c(5L, 3L, 2L))
    out <- prim_top_k(nv_array(x, dtype = "f64"), k = 2L, indices = TRUE)
    expect_equal(
      as_array(out$values),
      apply(x, c(2L, 3L), function(v) sort(v, decreasing = TRUE)[seq_len(2L)])
    )
    expect_equal(
      as_array(out$indices),
      apply(x, c(2L, 3L), function(v) order(v, decreasing = TRUE)[seq_len(2L)])
    )
  })

  it("breaks ties with the smaller index", {
    out <- prim_top_k(nv_array(c(1, 5, 5, 3)), k = 2L, indices = TRUE)
    expect_equal(as.vector(out[[1L]]), c(5, 5))
    expect_equal(as.vector(out[[2L]]), c(2L, 3L))
  })

  it("preserves the input dtype on values output", {
    out <- prim_top_k(nv_array(c(5L, 2L, 8L, 1L), dtype = "i32"), k = 2L, indices = FALSE)
    expect_dtype(out[[1L]], "i32")
    expect_equal(as.vector(out[[1L]]), c(8L, 5L))
  })

  it("returns only the values without indices", {
    x <- nv_matrix(c(3, 1, 5, 2, 4, 0, 5, 5, 1), nrow = 3, byrow = TRUE)
    out <- prim_top_k(x, k = 2L, indices = FALSE)
    expect_length(out, 1L)
    expect_named(out, "values")
    expect_equal(as_array(out$values), as_array(prim_top_k(x, k = 2L, indices = TRUE)$values))
    expect_equal(as_array(jit(function(x) prim_top_k(x, k = 2L, indices = FALSE)$values)(x)), as_array(out$values))
  })

  it("lowers values-only top_k to a sort and slice on CUDA and to chlo top_k elsewhere", {
    g <- trace_fn(
      function(x) prim_top_k(x, k = 2L, indices = FALSE)$values,
      list(nv_aval("f32", shape = c(3L, 5L)))
    )
    cuda <- repr(stablehlo(g, platform = "cuda")[[1L]])
    expect_match(cuda, "stablehlo.sort", fixed = TRUE)
    expect_match(cuda, "stablehlo.slice", fixed = TRUE)
    expect_no_match(cuda, "top_k", fixed = TRUE)
    cpu <- repr(stablehlo(g, platform = "cpu")[[1L]])
    expect_match(cpu, "top_k", fixed = TRUE)
    expect_no_match(cpu, "stablehlo.sort", fixed = TRUE)
  })

  it("rejects k larger than axis 1", {
    expect_error(prim_top_k(nv_array(c(1, 2, 3)), k = 5L, indices = FALSE))
    expect_error(prim_top_k(nv_array(1:6, shape = c(2L, 3L)), k = 3L, indices = FALSE), "axis 1")
  })
})

describe("prim_which_max", {
  it("returns the 1-based index of the max along a 1D array", {
    expect_equal(as_array(prim_which_max(nv_array(c(3, 1, 4, 1, 5, 9, 2, 6)), axis = 1L)), 6L)
  })

  it("breaks ties with the smallest index", {
    expect_equal(as_array(prim_which_max(nv_array(c(1, 5, 5, 3)), axis = 1L)), 2L)
  })

  it("operates per-row on a matrix", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(as.vector(prim_which_max(m, axis = 2L)), c(3L, 2L))
  })

  it("supports drop = FALSE", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    out <- prim_which_max(m, axis = 2L, drop = FALSE)
    expect_shape(out, c(2L, 1L))
    expect_equal(as.vector(out), c(3L, 2L))
  })

  it("returns dtype i32", {
    out <- prim_which_max(nv_array(c(1, 2, 3)), axis = 1L)
    expect_dtype(out, default_int())
  })

  it("works with integer input", {
    out <- prim_which_max(nv_array(c(5L, 2L, 8L, 1L), dtype = "i32"), axis = 1L)
    expect_equal(as_array(out), 3L)
  })

  it("errors at trace time when reducing along a size-0 axis", {
    expect_error(
      prim_which_max(nv_array(numeric(0), shape = 0L), axis = 1L),
      "must have elements along the axis this reads"
    )
    expect_error(
      prim_which_max(nv_matrix(numeric(0), nrow = 3, ncol = 0), axis = 2L),
      "must have elements along the axis this reads"
    )
    # Inside jit too.
    expect_error(
      jit(function(x) prim_which_max(x, axis = 1L))(nv_array(numeric(0), shape = 0L)),
      "must have elements along the axis this reads"
    )
  })

  it("permits reducing along a non-empty axis when another axis is size 0", {
    # 2D with shape (0, 3): reducing along axis 2 (size 3) is well-defined and
    # produces an empty (length-0) i32 vector.
    m <- nv_matrix(numeric(0), nrow = 0, ncol = 3)
    out <- prim_which_max(m, axis = 2L)
    expect_shape(out, 0L)
    expect_dtype(out, default_int())
  })

  it("accepts a negative axis", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(prim_which_max(m, axis = -1L), prim_which_max(m, axis = 2L))
    expect_error(prim_which_max(m, axis = -3L), "between 1 and 2, or between -2 and -1")
  })
})

describe("prim_which_min", {
  it("returns the 1-based index of the min along a 1D array", {
    expect_equal(as_array(prim_which_min(nv_array(c(3, 1, 4, 1, 5, 9, 2, 6)), axis = 1L)), 2L)
  })

  it("breaks ties with the smallest index", {
    expect_equal(as_array(prim_which_min(nv_array(c(3, 1, 4, 1, 5)), axis = 1L)), 2L)
  })

  it("operates per-column on a matrix (axis = 1)", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(as.vector(prim_which_min(m, axis = 1L)), c(2L, 1L, 2L))
  })

  it("errors at trace time when reducing along a size-0 axis", {
    expect_error(
      prim_which_min(nv_array(numeric(0), shape = 0L), axis = 1L),
      "must have elements along the axis this reads"
    )
  })

  it("accepts a negative axis", {
    m <- nv_matrix(c(3, 1, 5, 2, 4, 0), nrow = 2, byrow = TRUE)
    expect_equal(prim_which_min(m, axis = -2L), prim_which_min(m, axis = 1L))
  })
})

describe("prim_reduce", {
  it("sum via prim_add", {
    out <- prim_reduce(nv_array(c(1, 2, 3, 4)), init = nv_scalar(0), axes = 1L, reducer = prim_add)
    expect_equal(as_array(out), 10)
  })

  it("product via prim_mul", {
    out <- prim_reduce(nv_array(c(1, 2, 3, 4)), init = nv_scalar(1), axes = 1L, reducer = prim_mul)
    expect_equal(as_array(out), 24)
  })

  it("custom max via prim_pmax with -Inf init", {
    out <- prim_reduce(nv_array(c(3, 1, 4, 1, 5, 9, 2)), init = nv_scalar(-Inf), axes = 1L, reducer = prim_pmax)
    expect_equal(as_array(out), 9)
  })

  it("supports drop = FALSE", {
    m <- nv_matrix(c(1, 2, 3, 4, 5, 6), nrow = 2)
    out <- prim_reduce(m, init = nv_scalar(0), axes = 2L, drop = FALSE, reducer = prim_add)
    expect_shape(out, c(2L, 1L))
    expect_equal(as.vector(out), c(9, 12))
  })

  it("rejects mismatched init dtype", {
    # `x` and `init` must agree, and the rule converts neither.
    expect_error(
      prim_reduce(nv_array(c(1, 2, 3)), init = nv_scalar(0L, dtype = "i32"), axes = 1L, reducer = prim_add),
      "no common data type"
    )
  })

  it("rejects non-scalar init", {
    expect_error(
      prim_reduce(nv_array(c(1, 2, 3)), init = nv_array(c(0, 0)), axes = 1L, reducer = prim_add),
      "scalar"
    )
  })

  it("accepts negative dims", {
    m <- nv_matrix(c(1, 2, 3, 4, 5, 6), nrow = 2)
    expect_equal(
      prim_reduce(m, init = nv_scalar(0), axes = -1L, reducer = prim_add),
      prim_reduce(m, init = nv_scalar(0), axes = 2L, reducer = prim_add)
    )
    expect_error(
      prim_reduce(m, init = nv_scalar(0), axes = -3L, reducer = prim_add),
      "between 1 and 2, or between -2 and -1"
    )
  })
})

describe("prim_dot_general", {
  batched_matmul <- function(x, y) {
    prim_dot_general(x, y, contracting_axes = list(2L, 1L), batching_axes = list(3L, 3L))
  }

  it("puts the trailing batch axes after the free axes", {
    withr::local_seed(1L)
    x <- array(rnorm(24L), c(2L, 3L, 4L))
    y <- array(rnorm(60L), c(3L, 5L, 4L))
    out <- as_array(jit(batched_matmul)(nv_array(x, dtype = "f64"), nv_array(y, dtype = "f64")))
    expect_equal(dim(out), c(2L, 5L, 4L))
    for (b in seq_len(4L)) {
      expect_equal(out[,, b], x[,, b] %*% y[,, b])
    }
  })

  it("moves leading batch axes to the end", {
    withr::local_seed(2L)
    x <- array(rnorm(24L), c(4L, 2L, 3L))
    y <- array(rnorm(60L), c(4L, 3L, 5L))
    f <- jit(function(x, y) {
      prim_dot_general(x, y, contracting_axes = list(3L, 2L), batching_axes = list(1L, 1L))
    })
    out <- as_array(f(nv_array(x, dtype = "f64"), nv_array(y, dtype = "f64")))
    expect_equal(dim(out), c(2L, 5L, 4L))
    for (b in seq_len(4L)) {
      expect_equal(out[,, b], x[b, , ] %*% y[b, , ])
    }
  })

  it("orders the batch axes as `batching_axes` names them", {
    withr::local_seed(3L)
    x <- array(rnorm(144L), c(2L, 3L, 4L, 6L))
    y <- array(rnorm(360L), c(3L, 5L, 6L, 4L))
    f <- jit(function(x, y) {
      prim_dot_general(x, y, contracting_axes = list(2L, 1L), batching_axes = list(c(4L, 3L), c(3L, 4L)))
    })
    out <- as_array(f(nv_array(x, dtype = "f64"), nv_array(y, dtype = "f64")))
    expect_equal(dim(out), c(2L, 5L, 6L, 4L))
    for (j in seq_len(6L)) {
      for (k in seq_len(4L)) {
        expect_equal(out[,, j, k], x[,, k, j] %*% y[,, j, k])
      }
    }
  })
})

test_that("prim_dot_general precision", {
  A <- nv_matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, ncol = 3, dtype = "f32")
  B <- nv_matrix(c(6, 5, 4, 3, 2, 1), nrow = 3, ncol = 2, dtype = "f32")
  ref <- as_array(A) %*% as_array(B)

  for (prec in c("default", "high", "highest")) {
    out <- jit(function(a, b) {
      prim_dot_general(
        a,
        b,
        contracting_axes = list(2L, 1L),
        batching_axes = list(integer(), integer()),
        precision = prec
      )
    })(A, B)
    expect_equal(as_array(out), ref, tolerance = 1e-4)
  }

  # the chosen precision is lowered into the StableHLO IR (uppercased)
  g <- trace_fn(
    function(a, b) {
      prim_dot_general(
        a,
        b,
        contracting_axes = list(2L, 1L),
        batching_axes = list(integer(), integer()),
        precision = "high"
      )
    },
    list(nv_aval("f32", shape = c(2, 3)), nv_aval("f32", shape = c(3, 2)))
  )
  expect_match(repr(stablehlo(g)[[1L]]), "precision = [HIGH, HIGH]", fixed = TRUE)

  # the default precision is "highest"
  g_default <- trace_fn(
    function(a, b) {
      prim_dot_general(
        a,
        b,
        contracting_axes = list(2L, 1L),
        batching_axes = list(integer(), integer())
      )
    },
    list(nv_aval("f32", shape = c(2, 3)), nv_aval("f32", shape = c(3, 2)))
  )
  expect_match(repr(stablehlo(g_default)[[1L]]), "precision = [HIGHEST, HIGHEST]", fixed = TRUE)

  # invalid precision is rejected
  expect_error(
    prim_dot_general(
      A,
      B,
      contracting_axes = list(2L, 1L),
      batching_axes = list(integer(), integer()),
      precision = "bogus"
    ),
    "`precision` must be one of"
  )
})

test_that("nv_matmul exposes precision and defaults to highest", {
  A <- nv_matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, ncol = 3, dtype = "f32")
  B <- nv_matrix(c(6, 5, 4, 3, 2, 1), nrow = 3, ncol = 2, dtype = "f32")
  ref <- as_array(A) %*% as_array(B)
  expect_equal(as_array(nv_matmul(A, B, precision = "high")), ref, tolerance = 1e-4)

  g <- trace_fn(
    function(a, b) nv_matmul(a, b),
    list(nv_aval("f32", shape = c(2, 3)), nv_aval("f32", shape = c(3, 2)))
  )
  expect_match(repr(stablehlo(g)[[1L]]), "precision = [HIGHEST, HIGHEST]", fixed = TRUE)
})

# we don't want to include torch in Suggests just for the tests, as it's a relatively
# heavy dependency
# We have a CI job that installs torch, so it's at least tested once

if (nzchar(system.file(package = "torch"))) {
  source(system.file("extra-tests", "test-primitives-stablehlo-torch.R", package = "anvl"), local = TRUE)
}

test_that("prim_custom_call", {
  # lowers to a stablehlo.custom_call; "eigh" is registered by {pjrt}
  A <- nv_matrix(c(2, 1, 1, 2), nrow = 2, dtype = "f64")
  out <- prim_custom_call(
    list(A),
    target_name = "eigh",
    output_types = list(AbstractArray("f64", c(2, 2)), AbstractArray("f64", 2))
  )
  expect_length(out, 2L)
  expect_equal(as_array(out[[2L]]), as_array(nv_eigh(A)$values))
})

describe("prim_scatter update_fn", {
  scatter_with <- function(update_fn) {
    prim_scatter(
      nv_array(c(0, 0, 0), dtype = "f64"),
      nv_array(matrix(c(1L, 3L), ncol = 1)),
      nv_array(c(10, 30), dtype = "f64"),
      update_window_axes = integer(0),
      inserted_window_axes = 1L,
      x_batching_axes = integer(0),
      scatter_indices_batching_axes = integer(0),
      scatter_axes_to_x_axes = 1L,
      index_vector_axis = 2L,
      update_fn = update_fn
    )
  }

  it("scatters with the default and with a combiner", {
    expect_equal(as.numeric(scatter_with("replace")), c(10, 0, 30))
    expect_equal(as.numeric(scatter_with(function(old, new) prim_add(old, new))), c(10, 0, 30))
  })

  it("combines by name", {
    scatter_named <- function(update_fn) {
      out <- prim_scatter(
        nv_array(c(2, 5, 3), dtype = "f64"),
        nv_array(matrix(c(1L, 3L, 3L), ncol = 1)),
        nv_array(c(4, 1, 6), dtype = "f64"),
        update_window_axes = integer(0),
        inserted_window_axes = 1L,
        x_batching_axes = integer(0),
        scatter_indices_batching_axes = integer(0),
        scatter_axes_to_x_axes = 1L,
        index_vector_axis = 2L,
        update_fn = update_fn
      )
      as.numeric(out)
    }
    expect_equal(scatter_named("add"), c(6, 5, 10))
    expect_equal(scatter_named("sub"), c(-2, 5, -4))
    expect_equal(scatter_named("mul"), c(8, 5, 18))
    expect_equal(scatter_named("max"), c(4, 5, 6))
    expect_equal(scatter_named("min"), c(2, 5, 1))
  })

  it("rejects an unknown name", {
    expect_error(scatter_with("plus"), "must be a function or one of")
    expect_error(scatter_with(NULL), "must be a function or one of")
  })

  it("rejects a combiner that returns another data type", {
    # Type inference took the operand's data type for the result, so a
    # combiner returning something else made the inferred type a lie.
    expect_error(
      scatter_with(function(old, new) prim_convert(new, "f32")),
      "`update_fn` must return a value with the same data type as `x`"
    )
    expect_error(
      scatter_with(function(old, new) prim_gt(new, old)),
      "`update_fn` returns \"bool\""
    )
  })
})

describe("prim_reduce reducer", {
  x <- nv_array(c(1, 2, 3, 4), dtype = "f64")

  it("accepts a reducer whatever its arguments are named", {
    # The two scalars are matched positionally, so `reducer` is not obliged
    # to call them `lhs` and `rhs`.
    expect_equal(
      as.numeric(prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = function(a, b) prim_add(a, b))),
      10
    )
    expect_equal(
      as.numeric(prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = function(lhs, rhs) {
        prim_add(lhs, rhs)
      })),
      10
    )
    expect_equal(as.numeric(prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = prim_add)), 10)
    expect_equal(as.numeric(prim_reduce(x, init = nv_scalar(1, "f64"), axes = 1L, reducer = prim_mul)), 24)
  })

  it("works the same under jit", {
    f <- jit(function(x) {
      prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = function(a, b) prim_add(a, b))
    })
    expect_equal(as.numeric(f(x)), 10)
  })
})

describe("prim_any / prim_all input data type", {
  it("reduces a boolean array", {
    b <- nv_array(c(TRUE, FALSE, TRUE))
    expect_true(as_array(prim_any(b, 1L)))
    expect_false(as_array(prim_all(b, 1L)))
  })

  it("rejects a non-boolean input at trace time", {
    # The declared output is `bool` whatever the input is, so nothing used to
    # stop a non-boolean operand before the lowering.
    i <- nv_array(c(1L, 0L, 3L))
    expect_error(prim_any(i, 1L), "`x` must have a boolean data type")
    expect_error(prim_all(i, 1L), "`x` must have a boolean data type")
    expect_error(nv_any(i), "`x` must have a boolean data type")
    expect_error(
      nv_any(nv_array(c(1, 0))),
      paste0("Got \"", as.character(default_float()), "\"")
    )
  })
})

test_that("prim_fill names `shape` in its own error", {
  expect_error(prim_fill(0, shape = -1L, dtype = "f32"), "negative axis size")
  expect_error(prim_fill(0, shape = NULL, dtype = "f32"), "`shape` must be a whole number vector")
  expect_equal(shape(prim_fill(0, shape = shp(), dtype = "f32")), integer())
  expect_equal(shape(prim_fill(0, shape = 0L, dtype = "f32")), 0L)
})

test_that("prim_fill() checks that `value` is something `dtype` can hold", {
  expect_error(prim_fill(1.5, 2L, dtype = "i32"), "must be a whole number")
  expect_error(prim_fill(Inf, 2L, dtype = "i32"), "must be a whole number")
  expect_error(prim_fill(TRUE, 2L, dtype = "i32"), "must be a whole number")
  expect_error(prim_fill(-1L, 2L, dtype = "ui8"), "must be a non-negative whole number")
  expect_error(prim_fill(-1, 2L, dtype = "ui8"), "must be a non-negative whole number")
  expect_error(prim_fill(3L, 2L, dtype = "bool"), "must be a logical")
  # ... and that it is in range, rather than leaving the overflow to StableHLO.
  expect_error(prim_fill(300L, 2L, dtype = "i8"), "outside the range of .i8.")
  expect_error(prim_fill(300L, 2L, dtype = "ui8"), "outside the range of .ui8.")
  expect_error(prim_fill(NA, 2L, dtype = "f32"), "must not be")
  expect_error(prim_fill(c(1, 2), 2L, dtype = "f32"), "must be a scalar")
  # A whole double is built as an R integer, so a larger one would arrive as
  # `NA` rather than the value that was written.
  expect_error(prim_fill(2^40, 2L, dtype = "i64"), "must be no larger than")

  expect_equal(as.vector(prim_fill(0L, 2L, dtype = "bool")), c(FALSE, FALSE))
  expect_equal(as.integer(prim_fill(2L, 2L, dtype = "i8")), c(2L, 2L))
  expect_equal(as.vector(prim_fill(1.5, 2L, dtype = "f32")), c(1.5, 1.5))
})

test_that("prim_fill() takes a whole number at an integer data type", {
  # `1` and `1L` both build at `i32`, the same way a literal meeting an `i32`
  # array does. This is also what the fills that do not know their data type
  # statically (`nv_eye()`, `nv_diag()`, the gradient zeroing) write.
  expect_equal(as.integer(prim_fill(1, 2L, dtype = "i32")), c(1L, 1L))
  expect_equal(as.integer(prim_fill(-3, 2L, dtype = "i64")), c(-3L, -3L))
  expect_equal(as.integer(prim_fill(3, 2L, dtype = "ui8")), c(3L, 3L))
  expect_equal(as.vector(prim_fill(1, 2L, dtype = "bool")), c(TRUE, TRUE))
  expect_equal(as.vector(prim_fill(0, 2L, dtype = "bool")), c(FALSE, FALSE))
  expect_equal(as.integer(nv_fill(1, shape = 2L, dtype = "i32")), c(1L, 1L))
})

describe("prim_dynamic_slice", {
  it("brings a bare R integer start index to the other indices' data type", {
    m <- nv_array(1:6, shape = c(2, 3))
    expect_equal(
      as.integer(prim_dynamic_slice(m, nv_scalar(1L, "i64"), 2L, slice_sizes = c(1L, 2L))),
      c(3L, 5L)
    )
  })
  it("clamps an unsigned start index of 0 to the first position", {
    v <- nv_array(c(10L, 20L, 30L, 40L))
    for (dt in c("ui8", "ui32", "ui64")) {
      out <- prim_dynamic_slice(v, nv_scalar(0L, dtype = dt), slice_sizes = 2L)
      expect_equal(as.integer(as_array(out)), c(10L, 20L))
    }
  })
})

describe("prim_dynamic_update_slice", {
  it("brings a bare R integer start index to the other indices' data type", {
    m <- nv_array(1:6, shape = c(2, 3))
    out <- prim_dynamic_update_slice(m, nv_array(9L, shape = c(1, 1)), nv_scalar(2L, "i64"), 1L)
    expect_equal(as.integer(out), c(1L, 9L, 3L, 4L, 5L, 6L))
  })
  it("clamps an unsigned start index of 0 to the first position", {
    v <- nv_array(c(10L, 20L, 30L, 40L))
    for (dt in c("ui8", "ui32", "ui64")) {
      out <- prim_dynamic_update_slice(v, nv_array(c(1L, 2L)), nv_scalar(0L, dtype = dt))
      expect_equal(as.integer(as_array(out)), c(1L, 2L, 30L, 40L))
    }
  })
})

describe("prim_gather", {
  it("clamps an unsigned index of 0 to the first position, like a signed one", {
    v <- nv_array(c(10L, 20L, 30L, 40L))
    for (dt in c("i32", "ui8", "ui32", "ui64")) {
      expect_equal(as.integer(as_array(v[nv_scalar(0L, dtype = dt)])), 10L)
      expect_equal(as.integer(as_array(v[nv_scalar(2L, dtype = dt)])), 20L)
    }
  })
})

describe("prim_scatter", {
  it("treats an unsigned index like a signed one", {
    for (dt in c("i32", "ui8", "ui32", "ui64")) {
      v <- nv_array(c(10L, 20L, 30L, 40L))
      v[nv_scalar(0L, dtype = dt)] <- 99L
      expect_equal(as.integer(as_array(v)), c(10L, 20L, 30L, 40L))
      v[nv_scalar(2L, dtype = dt)] <- 99L
      expect_equal(as.integer(as_array(v)), c(10L, 99L, 30L, 40L))
    }
  })
})

test_that("the dynamic slicing primitives check their arguments", {
  v <- nv_array(c(10, 20, 30))
  # These built their output aval by hand, so none of the constraints below was
  # checked: the mistakes reached the PJRT compiler and came back as raw MLIR
  # dumps.
  expect_error(
    prim_dynamic_slice(v, nv_scalar(1.5), slice_sizes = 1L),
    "must have an integer or unsigned integer data type"
  )
  expect_error(
    prim_dynamic_slice(v, nv_scalar(1L), nv_scalar(1L), slice_sizes = 1L),
    "one start index per axis"
  )
  expect_error(
    prim_dynamic_slice(v, nv_scalar(1L), slice_sizes = 9L),
    "must not exceed the shape"
  )
  expect_error(
    prim_dynamic_update_slice(v, nv_array(99), nv_scalar(1.5)),
    "must have an integer or unsigned integer data type"
  )
  expect_error(
    prim_dynamic_update_slice(v, nv_array(c(1, 2, 3, 4), shape = c(2, 2)), nv_scalar(1L)),
    "must have as many axes as"
  )

  # The valid calls still give what they always did.
  expect_equal(as.vector(prim_dynamic_slice(v, nv_scalar(1L), slice_sizes = 2L)), c(10, 20))
  expect_equal(
    as.vector(prim_dynamic_update_slice(v, nv_array(99), nv_scalar(1L))),
    c(99, 20, 30)
  )
})

test_that("prim_broadcast_in_axes reports a bad `broadcast_axes` in anvl's terms", {
  x <- nv_array(c(1, 2, 3))
  expect_error(
    prim_broadcast_in_axes(x, shape = c(2L, 3L), broadcast_axes = 3L),
    "`broadcast_axes` must contain axes between 1 and 2",
    fixed = TRUE
  )
  expect_error(
    prim_broadcast_in_axes(x, shape = c(2L, 3L), broadcast_axes = c(1L, 2L)),
    "`broadcast_axes` must have one entry per axis of `x`",
    fixed = TRUE
  )
})

test_that("prim_static_slice requires a stride of at least 1", {
  x <- nv_array(1:10)
  expect_error(
    prim_static_slice(x, start_indices = 1L, end_indices = 5L, strides = 0L),
    "strides"
  )
  expect_equal(
    as.integer(prim_static_slice(x, start_indices = 1L, end_indices = 5L, strides = 2L)),
    c(1L, 3L, 5L)
  )
})

test_that("prim_sort takes a list of arrays, not an array", {
  expect_error(prim_sort(nv_array(c(3, 1, 2)), axis = 1L), "non-empty list")
  expect_equal(
    as.vector(as_array(prim_sort(list(nv_array(c(3, 1, 2))), axis = 1L)[[1L]])),
    c(1, 2, 3)
  )
})

describe("a reducer or update_fn that closes over a value", {
  x <- nv_array(c(1, 2, 3), dtype = "f64")
  w <- nv_scalar(5, "f64")

  it("inlines a scalar array as a literal", {
    # the reducer must be associative and commutative: backends such as CUDA
    # reduce as a tree and also apply the reducer to partial results
    f <- function(x) {
      prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = function(a, b) nv_pmax(nv_pmax(a, b), w))
    }
    graph <- trace_fn(f, list(x = x))
    reducer <- graph$statements[[length(graph$statements)]]$params$reducer
    expect_length(reducer$constants, 0L)
    expect_length(reducer$inputs, 2L)
    expect_equal(as.numeric(jit(f)(x)), 5)
  })

  it("refuses a traced value", {
    f <- jit(function(x, w) {
      prim_reduce(x, init = nv_scalar(0, "f64"), axes = 1L, reducer = function(a, b) a + b * w)
    })
    expect_error(f(x, w), "must not close over a traced value")
    g <- jit(function(x, w) {
      prim_scatter(
        x,
        scatter_indices = nv_array(1L, dtype = "i64", shape = c(1, 1)),
        update = nv_array(5, dtype = "f64"),
        update_window_axes = integer(),
        inserted_window_axes = 1L,
        x_batching_axes = integer(),
        scatter_indices_batching_axes = integer(),
        scatter_axes_to_x_axes = 1L,
        index_vector_axis = 2L,
        indices_are_sorted = FALSE,
        unique_indices = TRUE,
        update_fn = function(old, new) new * w
      )
    })
    expect_error(g(x, w), "must not close over a traced value")
  })
})
