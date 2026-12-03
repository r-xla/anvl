build_extra_args <- function(args_f, shp, dtype) {
  if (is.null(args_f)) {
    return(list(list(), list()))
  }
  args_f(shp, dtype)
}

wrap_uni_anvl <- function(.f, args_anvl, shp) {
  if (identical(shp, integer())) {
    return(\(x) {
      do.call(.f, c(list(x), args_anvl))
    })
  }

  \(x) {
    res <- do.call(.f, c(list(x), args_anvl))
    nv_sum(res, axes = seq_along(shape(res)), drop = TRUE)
  }
}

wrap_uni_torch <- function(.g, args_torch, shp) {
  if (identical(shp, integer())) {
    return(\(x) {
      do.call(.g, c(list(x), args_torch))
    })
  }

  \(x) {
    res <- do.call(.g, c(list(x), args_torch))
    torch::torch_sum(res, dim = seq_along(res$shape), keepdim = FALSE)
  }
}

wrap_biv_anvl <- function(.f, args_anvl, shp) {
  if (identical(shp, integer())) {
    return(\(lhs, rhs) {
      do.call(.f, c(list(lhs, rhs), args_anvl))
    })
  }

  \(lhs, rhs) {
    x <- do.call(.f, c(list(lhs, rhs), args_anvl))
    nv_sum(x, axes = seq_along(shape(x)), drop = TRUE)
  }
}

wrap_biv_torch <- function(.g, args_torch, shp) {
  \(lhs, rhs) {
    x <- do.call(.g, c(list(lhs, rhs), args_torch))
    num_remaining <- length(shp)
    if (num_remaining > 0L) torch::torch_sum(x, dim = seq_len(num_remaining)) else x
  }
}

verify_grad_uni_scalar <- function(
  .f,
  .g,
  naxes = 0L,
  dtypes = "f32",
  args_f = NULL,
  tol = 1e-5,
  non_negative = FALSE,
  gen = NULL
) {
  dtype <- sample(dtypes, 1L)
  shp <- integer()

  if (is.null(gen)) {
    x <- generate_test_data(integer(), dtype, non_negative = non_negative)
  } else {
    x <- gen(shp, dtype)
  }

  x_anvl <- nv_scalar(x, dtype = dtype)

  # I think there is a bug in torch, so we can't use torch_scalar_tensor
  x_torch <- torch::torch_scalar_tensor(x, requires_grad = TRUE, dtype = str_to_torch_dtype(dtype))
  x_torch$retain_grad()

  args <- build_extra_args(args_f, shp, dtype)
  args_anvl <- args[[1L]]
  args_torch <- args[[2L]]

  .f_anvl <- \(x) {
    do.call(.f, c(list(x), args_anvl))
  }
  .g_torch <- \(x) {
    do.call(.g, c(list(x), args_torch))
  }

  grads_anvl <- jit(gradient(.f_anvl))(x_anvl)
  out <- .g_torch(x_torch)
  out$backward(retrain_graph = TRUE)

  expect_equal(to_abstract(grads_anvl[[1L]], TRUE), to_abstract(x_anvl, TRUE))

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[1L]]),
    as_array_torch(x_torch$grad),
    tolerance = tol
  )
}

verify_grad_uni_array <- function(
  .f,
  .g,
  naxes = sample(1:3, 1L),
  dtypes = "f32",
  args_f = NULL,
  shape = NULL,
  tol = 1e-5,
  non_negative = FALSE,
  gen = NULL
) {
  shp <- if (is.null(shape)) sample(1:3, naxes, replace = TRUE) else shape
  dtype <- sample(dtypes, 1L)

  if (is.null(gen)) {
    x <- array(
      generate_test_data(shp, dtype = dtype, non_negative = non_negative),
      shp
    )
  } else {
    x <- gen(shp, dtype)
  }

  x_anvl <- nv_array(x, dtype = dtype)

  x_torch <- torch::torch_tensor(
    x,
    requires_grad = TRUE,
    dtype = str_to_torch_dtype(dtype)
  )

  args <- build_extra_args(args_f, shp, dtype)
  args_anvl <- args[[1L]]
  args_torch <- args[[2L]]

  .f_anvl <- wrap_uni_anvl(.f, args_anvl, shp)
  .g_torch <- wrap_uni_torch(.g, args_torch, shp)

  grads_anvl <- jit(gradient(.f_anvl))(x_anvl)
  .g_torch(x_torch)$backward()

  expect_equal(to_abstract(grads_anvl[[1L]], TRUE), to_abstract(x_anvl, TRUE))

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[1L]]),
    as_array_torch(x_torch$grad),
    tolerance = tol
  )
}

verify_grad_biv_scalar <- function(
  .f,
  .g,
  naxes = 0L,
  dtypes = "f32",
  args_f = NULL,
  tol = 1e-5,
  non_negative = list(FALSE, FALSE),
  gen_lhs = NULL,
  gen_rhs = NULL
) {
  dtype <- sample(dtypes, 1L)
  shp <- integer()

  if (length(non_negative) < 2) {
    non_negative <- rep(non_negative, 2)
  }

  if (is.null(gen_lhs)) {
    lhs <- generate_test_data(integer(), dtype, non_negative = non_negative[[1]])
  } else {
    lhs <- gen_lhs(shp, dtype)
  }
  if (is.null(gen_rhs)) {
    rhs <- generate_test_data(integer(), dtype, non_negative = non_negative[[2]])
  } else {
    rhs <- gen_rhs(shp, dtype)
  }

  lhs_anvl <- nv_scalar(lhs, dtype = dtype)
  rhs_anvl <- nv_scalar(rhs, dtype = dtype)

  # I think there is a bug in torch, so we can't use torch_scalar_tensor
  lhs_torch <- torch::torch_scalar_tensor(lhs, requires_grad = TRUE, dtype = str_to_torch_dtype(dtype))
  lhs_torch$retain_grad()
  rhs_torch <- torch::torch_scalar_tensor(rhs, requires_grad = TRUE, dtype = str_to_torch_dtype(dtype))
  rhs_torch$retain_grad()

  args <- build_extra_args(args_f, shp, dtype)
  args_anvl <- args[[1L]]
  args_torch <- args[[2L]]

  .f_anvl <- \(lhs, rhs) {
    do.call(.f, c(list(lhs, rhs), args_anvl))
  }
  .g_torch <- \(lhs, rhs) {
    do.call(.g, c(list(lhs, rhs), args_torch))
  }

  grads_anvl <- jit(gradient(.f_anvl))(lhs_anvl, rhs_anvl)
  out <- .g_torch(lhs_torch, rhs_torch)
  out$backward(retrain_graph = TRUE)

  expect_equal(to_abstract(grads_anvl[[1L]], TRUE), to_abstract(lhs_anvl, TRUE))
  expect_equal(to_abstract(grads_anvl[[2L]], TRUE), to_abstract(rhs_anvl, TRUE))

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[1L]]),
    as_array_torch(lhs_torch$grad), # nolint
    tolerance = tol
  )

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[2L]]),
    as_array_torch(rhs_torch$grad), # nolint
    tolerance = tol
  )
}

verify_grad_biv_array <- function(
  .f,
  .g,
  naxes = sample(1:3, 1L),
  dtypes = "f32",
  args_f = NULL,
  shape = NULL,
  tol = 1e-5,
  non_negative = list(FALSE, FALSE),
  gen_lhs = NULL,
  gen_rhs = NULL
) {
  # Prefer shapes without size-0 or size-1 axes to avoid backend broadcast edge-cases
  shp <- if (is.null(shape)) sample(1:3, naxes, replace = TRUE) else shape
  dtype <- sample(dtypes, 1)

  if (length(non_negative) < 2) {
    non_negative <- rep(non_negative, 2)
  }

  if (is.null(gen_lhs)) {
    lhs <- array(
      generate_test_data(shp, dtype = dtype, non_negative = non_negative[[1]]), # nolint
      shp
    )
  } else {
    lhs <- gen_lhs(shp, dtype)
  }
  if (is.null(gen_rhs)) {
    rhs <- array(
      generate_test_data(shp, dtype = dtype, non_negative = non_negative[[2]]), # nolint
      shp
    )
  } else {
    rhs <- gen_rhs(shp, dtype)
  }

  lhs_anvl <- nv_array(lhs)
  rhs_anvl <- nv_array(rhs)

  lhs_torch <- torch::torch_tensor(lhs, requires_grad = TRUE)
  rhs_torch <- torch::torch_tensor(rhs, requires_grad = TRUE)

  args <- build_extra_args(args_f, shp, dtype)
  args_anvl <- args[[1L]]
  args_torch <- args[[2L]]

  .f_anvl <- wrap_biv_anvl(.f, args_anvl, shp)
  .g_torch <- wrap_biv_torch(.g, args_torch, shp)

  grads_anvl <- jit(gradient(.f_anvl))(lhs_anvl, rhs_anvl)
  .g_torch(lhs_torch, rhs_torch)$backward()

  expect_equal(to_abstract(grads_anvl[[1L]], TRUE), to_abstract(lhs_anvl, TRUE))
  expect_equal(to_abstract(grads_anvl[[2L]], TRUE), to_abstract(rhs_anvl, TRUE))

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[1L]]),
    as_array_torch(lhs_torch$grad), # nolint
    tolerance = tol # nolint
  )

  testthat::expect_equal(
    xlamisc::as_array(grads_anvl[[2L]]),
    as_array_torch(rhs_torch$grad),
    tolerance = tol
  )
}

# One operand is a scalar, which the primitive broadcasts to the shape of the
# other, so its gradient sums over that shape. Both orders are checked.
verify_grad_biv_broadcast <- function(
  .f,
  .g,
  naxes = sample(1:3, 1L),
  dtypes = "f32",
  tol = 1e-5,
  non_negative = list(FALSE, FALSE),
  gen_lhs = NULL,
  gen_rhs = NULL
) {
  shp <- sample(2:3, naxes, replace = TRUE)
  dtype <- sample(dtypes, 1L)
  if (length(non_negative) < 2L) {
    non_negative <- rep(non_negative, 2L)
  }
  gens <- list(gen_lhs, gen_rhs)

  for (scalar in 1:2) {
    shapes <- list(shp, shp)
    shapes[[scalar]] <- integer()
    vals <- lapply(1:2, function(i) {
      vals <- if (is.null(gens[[i]])) {
        generate_test_data(shapes[[i]], dtype = dtype, non_negative = non_negative[[i]])
      } else {
        gens[[i]](shapes[[i]], dtype)
      }
      if (length(shapes[[i]])) array(vals, shapes[[i]]) else vals
    })
    args_anvl <- Map(\(v, s) if (length(s)) nv_array(v, dtype = dtype) else nv_scalar(v, dtype = dtype), vals, shapes)
    torch_dtype <- str_to_torch_dtype(dtype)
    args_torch <- Map(
      \(v, s) {
        if (length(s)) {
          torch::torch_tensor(v, requires_grad = TRUE, dtype = torch_dtype)
        } else {
          torch::torch_scalar_tensor(v, dtype = torch_dtype)$requires_grad_(TRUE)
        }
      },
      vals,
      shapes
    )

    grads_anvl <- jit(gradient(function(lhs, rhs) {
      out <- .f(lhs, rhs)
      nv_sum(out, axes = seq_along(shape(out)), drop = TRUE)
    }))(args_anvl[[1L]], args_anvl[[2L]])
    torch::torch_sum(.g(args_torch[[1L]], args_torch[[2L]]))$backward()

    for (i in 1:2) {
      expect_equal(shape(grads_anvl[[i]]), shapes[[i]])
      expect_equal(
        xlamisc::as_array(grads_anvl[[i]]),
        as_array_torch(args_torch[[i]]$grad),
        tolerance = tol
      )
    }
  }
}

verify_grad_biv <- function(
  f,
  g,
  naxes = sample(1:3, 1L),
  dtypes = "f32",
  args_f = NULL,
  tol = 1e-5,
  non_negative = list(FALSE, FALSE),
  gen_lhs = NULL,
  gen_rhs = NULL
) {
  verify_grad_biv_scalar(
    f,
    g,
    naxes = 0L,
    dtypes = dtypes,
    args_f = args_f,
    tol = tol,
    non_negative = non_negative,
    gen_lhs = gen_lhs,
    gen_rhs = gen_rhs
  )
  verify_grad_biv_array(
    f,
    g,
    naxes = naxes,
    dtypes = dtypes,
    args_f = args_f,
    tol = tol,
    non_negative = non_negative,
    gen_lhs = gen_lhs,
    gen_rhs = gen_rhs
  )
  if (is.null(args_f)) {
    verify_grad_biv_broadcast(
      f,
      g,
      naxes = max(naxes, 1L),
      dtypes = dtypes,
      tol = tol,
      non_negative = non_negative,
      gen_lhs = gen_lhs,
      gen_rhs = gen_rhs
    )
  }
}

verify_grad_uni <- function(
  f,
  g,
  naxes = sample(1:3, 1L),
  dtypes = "f32",
  args_f = NULL,
  tol = 1e-5,
  non_negative = FALSE,
  skip_scalar = FALSE,
  gen = NULL
) {
  if (!skip_scalar) {
    verify_grad_uni_scalar(
      f,
      g,
      naxes = 0L,
      dtypes = dtypes,
      args_f = args_f,
      tol = tol,
      non_negative = non_negative,
      gen = gen
    )
  }
  verify_grad_uni_array(
    f,
    g,
    naxes = naxes,
    dtypes = dtypes,
    args_f = args_f,
    tol = tol,
    non_negative = non_negative,
    gen = gen
  )
}


test_that("prim_add", {
  verify_grad_biv(prim_add, torch::torch_add)
})

test_that("prim_sub", {
  verify_grad_biv(prim_sub, torch::torch_sub)
})

test_that("prim_mul", {
  verify_grad_biv(prim_mul, torch::torch_mul)
})

test_that("prim_negate", {
  verify_grad_uni(prim_negate, torch::torch_neg)
})

test_that("prim_exp", {
  withr::local_seed(12)
  verify_grad_uni(prim_exp, torch::torch_exp, tol = 1e-4)
})

test_that("prim_log", {
  verify_grad_uni(prim_log, torch::torch_log)
})

test_that("prim_div", {
  # TODO:
  # Need to determine what to do with non-differentiable values:
  # https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions
  verify_grad_biv(prim_div, torch::torch_div)
})

test_that("prim_pow", {
  # TODO:
  # Need to determine what to do with non-differentiable values:
  # https://docs.pytorch.org/docs/stable/notes/autograd.html#gradients-for-non-differentiable-functions
  verify_grad_biv(prim_pow, torch::torch_pow, non_negative = list(TRUE, FALSE), tol = 1e-5)
  verify_grad_biv(prim_pow, torch::torch_pow, non_negative = list(FALSE, TRUE), tol = 1e-5)
})

test_that("prim_sum", {
  x_arr <- array(1:6, c(2, 3))
  x <- nv_array(x_arr, dtype = "f32")
  f <- function(a) {
    y <- prim_sum(a, axes = 2L, drop = TRUE)
    prim_sum(y, axes = 1L, drop = TRUE)
  }
  grads <- jit(gradient(f))(x)
  expect_equal(xlamisc::as_array(grads[[1L]]), array(1, dim = c(2, 3)))
  # TODO: Also test with drop = FALSE
  f <- function(a) {
    y <- prim_sum(a, axes = 2L, drop = FALSE)
    prim_sum(y, axes = 1:2, drop = TRUE)
  }
  grads <- jit(gradient(f))(x)
  expect_equal(xlamisc::as_array(grads[[1L]]), array(1, dim = c(2, 3)))
})

test_that("prim_transpose", {
  verify_grad_uni_array(prim_transpose, \(x, permutation) x$permute(permutation), naxes = 3L, args_f = \(shp, dtype) {
    axes <- sample(seq_along(shp))
    list(
      list(perm = axes),
      list(permutation = axes)
    )
  })
})

describe("prim_cumsum", {
  it("vector gradient", {
    verify_grad_uni_array(
      prim_cumsum,
      torch::torch_cumsum,
      shape = 5L,
      args_f = \(shp, dtype) list(list(axis = 1L), list(dim = 1L))
    )
  })
  it("matrix gradient along each axis", {
    for (d in 1:2) {
      verify_grad_uni_array(
        prim_cumsum,
        torch::torch_cumsum,
        shape = c(3L, 4L),
        args_f = local({
          dl <- d
          \(shp, dtype) list(list(axis = dl), list(dim = dl))
        })
      )
    }
  })
})

test_that("prim_broadcast_in_axes", {
  input_shape <- c(2L, 1L, 3L)
  # anvl aligns axes from the first and torch from the last, so the torch side
  # appends the size-1 axis itself for the two to mean the same broadcast.
  target_shape <- c(2L, 5L, 3L, 4L)

  verify_grad_uni_array(
    nv_broadcast_to,
    \(x, shape) x$reshape(c(x$shape, 1L))$broadcast_to(shape),
    shape = input_shape,
    args_f = \(shp, dtype) {
      list(
        list(shape = target_shape),
        list(shape = target_shape)
      )
    }
  )
})

test_that("prim_ifelse", {
  shp <- c(2L, 3L)
  x_arr <- generate_test_data(shp, dtype = "bool")
  x_anvl <- nv_array(x_arr, dtype = "bool")
  x_torch <- torch::torch_tensor(x_arr, dtype = torch::torch_bool())

  a_arr <- generate_test_data(shp, dtype = "f32")
  b_arr <- generate_test_data(shp, dtype = "f32")
  a_anvl <- nv_array(a_arr, dtype = "f32")
  b_anvl <- nv_array(b_arr, dtype = "f32")
  a_torch <- torch::torch_tensor(a_arr, requires_grad = TRUE, dtype = torch::torch_float32())
  b_torch <- torch::torch_tensor(b_arr, requires_grad = TRUE, dtype = torch::torch_float32())

  f_anvl <- function(a, b) {
    out <- prim_ifelse(x_anvl, a, b)
    nv_sum(out, axes = 1:2, drop = TRUE)
  }
  grads <- jit(gradient(f_anvl))(a_anvl, b_anvl)

  out_t <- torch::torch_where(x_torch, a_torch, b_torch)
  torch::torch_sum(out_t)$backward()

  expect_equal(xlamisc::as_array(grads[[1L]]), as_array_torch(a_torch$grad), tolerance = 1e-6)
  expect_equal(xlamisc::as_array(grads[[2L]]), as_array_torch(b_torch$grad), tolerance = 1e-6)

  # a scalar branch is broadcast, so its gradient sums where it is selected
  b_scalar <- generate_test_data(integer(), dtype = "f32")
  grads <- jit(gradient(f_anvl))(a_anvl, nv_scalar(b_scalar, dtype = "f32"))
  b_torch <- torch::torch_scalar_tensor(b_scalar, dtype = torch::torch_float32())$requires_grad_(TRUE)
  torch::torch_sum(torch::torch_where(x_torch, a_torch, b_torch))$backward()
  expect_equal(shape(grads[[2L]]), integer())
  expect_equal(xlamisc::as_array(grads[[2L]]), as_array_torch(b_torch$grad), tolerance = 1e-6)
})

test_that("prim_reshape", {
  in_shape <- c(2L, 3L)
  out_shape <- c(3L, 2L)
  verify_grad_uni_array(
    prim_reshape,
    function(x, shape) x$reshape(shape),
    shape = in_shape,
    args_f = function(shp, dtype) list(list(shape = out_shape), list(shape = out_shape))
  )
})

test_that("prim_convert", {
  target_dtype <- "f64"
  verify_grad_uni_array(
    \(x, dtype) prim_convert(x, dtype = dtype),
    function(x, dtype) x$to(dtype = dtype),
    dtypes = "f32",
    args_f = function(shp, dtype) {
      list(
        list(dtype = target_dtype),
        list(dtype = torch::torch_float64())
      )
    }
  )
})

test_that("prim_sqrt", {
  verify_grad_uni(prim_sqrt, torch::torch_sqrt, non_negative = TRUE, tol = 1e-5)
})

test_that("prim_rsqrt", {
  # f64 to avoid log message
  verify_grad_uni(prim_rsqrt, torch::torch_rsqrt, non_negative = TRUE, tol = 1e-5, dtypes = "f64")
})

test_that("prim_tanh", {
  withr::local_seed(12)
  verify_grad_uni(prim_tanh, torch::torch_tanh, tol = 1e-4)
})

test_that("prim_tan", {
  # values near pi/2 cause divergence -> avoid unlucky seed
  withr::local_seed(12)
  verify_grad_uni_array(
    prim_tan,
    torch::torch_tan,
    tol = 1e-4
  )
})

test_that("prim_sin", {
  verify_grad_uni(prim_sin, torch::torch_sin, tol = 1e-5)
})

test_that("prim_cos", {
  verify_grad_uni(prim_cos, torch::torch_cos, tol = 1e-5)
})

# CHLO ops: inverse trig, hyperbolic, gamma family.
# `sampler_unif()` comes from `tests/testthat/helper.R`.

test_that("prim_acos", {
  verify_grad_uni(prim_acos, torch::torch_acos, tol = 1e-4, gen = sampler_unif(-0.95, 0.95))
})

test_that("prim_acosh", {
  verify_grad_uni(prim_acosh, torch::torch_acosh, tol = 1e-4, gen = sampler_unif(1.5, 5))
})

test_that("prim_asin", {
  verify_grad_uni(prim_asin, torch::torch_asin, tol = 1e-4, gen = sampler_unif(-0.95, 0.95))
})

test_that("prim_asinh", {
  verify_grad_uni(prim_asinh, torch::torch_asinh, tol = 1e-5)
})

test_that("prim_atan", {
  verify_grad_uni(prim_atan, torch::torch_atan, tol = 1e-5)
})

test_that("prim_atanh", {
  verify_grad_uni(prim_atanh, torch::torch_atanh, tol = 1e-4, gen = sampler_unif(-0.95, 0.95))
})

test_that("prim_cosh", {
  verify_grad_uni(prim_cosh, torch::torch_cosh, tol = 1e-4)
})

test_that("prim_sinh", {
  verify_grad_uni(prim_sinh, torch::torch_sinh, tol = 1e-4)
})

test_that("prim_digamma", {
  verify_grad_uni(prim_digamma, torch::torch_digamma, tol = 1e-4, gen = sampler_unif(0.5, 5))
})

test_that("prim_lgamma", {
  verify_grad_uni(prim_lgamma, torch::torch_lgamma, tol = 1e-4, gen = sampler_unif(0.5, 5))
})

test_that("prim_psigamma", {
  # Verify gradient w.r.t. x against torch::torch_polygamma
  shp <- c(2, 3)
  for (n_val in c(1L, 2L)) {
    x <- sampler_unif(0.5, 5)(shp, "f32")
    x_th <- torch::torch_tensor(x, requires_grad = TRUE, dtype = torch::torch_float32())
    torch::torch_sum(torch::torch_polygamma(n_val, x_th))$backward()

    # the order as an array of the shape of `x`, and as a scalar broadcast to it
    for (deriv in list(array(as.numeric(n_val), shp), as.numeric(n_val))) {
      f_nv <- function(x_t) {
        out <- prim_psigamma(x_t, deriv)
        nv_sum(out, axes = seq_along(shape(out)), drop = TRUE)
      }
      grad_nv <- jit(gradient(f_nv))(nv_array(x, dtype = "f32"))[[1L]]

      testthat::expect_equal(
        xlamisc::as_array(grad_nv),
        as_array_torch(x_th$grad),
        tolerance = 1e-4
      )
    }
  }
})

test_that("prim_erf", {
  verify_grad_uni(prim_erf, torch::torch_erf, tol = 1e-4)
})

test_that("prim_erfc", {
  verify_grad_uni(prim_erfc, torch::torch_erfc, tol = 1e-4)
})

test_that("prim_erf_inv", {
  verify_grad_uni(prim_erf_inv, torch::torch_erfinv, tol = 1e-4, gen = sampler_unif(-0.95, 0.95))
})

test_that("prim_abs", {
  verify_grad_uni_array(
    prim_abs,
    torch::torch_abs,
    tol = 1e-5
  )
})

test_that("prim_pmax", {
  verify_grad_biv(prim_pmax, torch::torch_maximum, tol = 1e-5)
})

test_that("prim_pmin", {
  verify_grad_biv(prim_pmin, torch::torch_minimum, tol = 1e-5)
})

test_that("prim_floor", {
  verify_grad_uni(prim_floor, torch::torch_floor)
})

test_that("prim_ceiling", {
  verify_grad_uni(prim_ceiling, torch::torch_ceil)
})

test_that("prim_sign", {
  verify_grad_uni(prim_sign, torch::torch_sign)
})

test_that("prim_round", {
  verify_grad_uni(prim_round, torch::torch_round)
})

test_that("prim_cbrt", {
  verify_grad_uni(
    prim_cbrt,
    \(x) torch::torch_pow(x, 1 / 3),
    non_negative = TRUE,
    tol = 1e-4
  )
})

test_that("prim_expm1", {
  withr::local_seed(12)
  verify_grad_uni(prim_expm1, torch::torch_expm1, tol = 1e-5)
})

test_that("prim_log1p", {
  verify_grad_uni(prim_log1p, torch::torch_log1p, non_negative = TRUE, tol = 1e-5)
})

test_that("prim_plogis", {
  verify_grad_uni(prim_plogis, torch::torch_sigmoid, tol = 1e-5)
})

test_that("prim_clamp", {
  shp <- c(2L, 3L)
  dtype <- "f32"

  x_arr <- array(sample(c(-0.6, -0.5, -0.1, 0.0, 0.1, 0.5, 0.6), prod(shp), replace = TRUE), shp)
  x_nv <- nv_array(x_arr, dtype = dtype)
  x_th <- torch::torch_tensor(x_arr, requires_grad = TRUE, dtype = torch::torch_float32())

  min_val <- -0.5
  max_val <- 0.5

  f_nv <- function(x) {
    y <- prim_clamp(x, min_val, max_val)
    nv_sum(y, axes = seq_len(naxes(y)), drop = TRUE)
  }

  grads_nv <- jit(gradient(f_nv))(x_nv)

  out_th <- torch::torch_clamp(x_th, min = min_val, max = max_val)
  torch::torch_sum(out_th)$backward()

  expect_equal(
    xlamisc::as_array(grads_nv[[1L]]),
    as_array_torch(x_th$grad),
    tolerance = 1e-5
  )

  # a scalar `x` between bounds that are arrays is broadcast to their shape
  lower <- array(c(-1, -0.5, 0, 0.1, 0.2, 0.3), shp)
  f_nv <- function(x) {
    y <- prim_clamp(x, nv_array(lower, dtype = dtype), nv_array(lower + 0.25, dtype = dtype))
    nv_sum(y, axes = seq_len(naxes(y)), drop = TRUE)
  }
  grad_nv <- jit(gradient(f_nv))(nv_scalar(0.1, dtype = dtype))[[1L]]
  x_th <- torch::torch_scalar_tensor(0.1, dtype = torch::torch_float32())$requires_grad_(TRUE)
  bounds_th <- lapply(list(lower, lower + 0.25), torch::torch_tensor, dtype = torch::torch_float32())
  torch::torch_sum(torch::torch_clamp(x_th, min = bounds_th[[1L]], max = bounds_th[[2L]]))$backward()
  expect_equal(shape(grad_nv), integer())
  expect_equal(xlamisc::as_array(grad_nv), as_array_torch(x_th$grad), tolerance = 1e-5)
})

test_that("prim_rev", {
  verify_grad_uni(
    prim_rev,
    torch::torch_flip,
    naxes = 3L,
    args_f = \(shp, dtype) {
      axes_to_reverse <- sample(seq_along(shp), size = sample.int(length(shp), 1L))
      list(
        list(axes = axes_to_reverse),
        list(dims = axes_to_reverse)
      )
    },
    tol = 1e-5,
    skip_scalar = TRUE
  )
})

test_that("prim_atan2", {
  # Avoid (0, 0) which is undefined.
  verify_grad_biv(
    prim_atan2,
    torch::torch_atan2,
    tol = 1e-5,
    gen_lhs = sampler_nonzero(0.5),
    gen_rhs = sampler_nonzero(0.5)
  )
})

test_that("prim_concatenate", {
  verify_grad_concatenate <- function(shapes, axis = 2L, dtype = "f32", tol = 1e-5) {
    n <- length(shapes)
    arrs <- lapply(shapes, function(shp) generate_test_data(shp, dtype = dtype))
    nvs <- lapply(arrs, function(arr) nv_array(arr, dtype = dtype))
    ths <- lapply(arrs, function(arr) torch::torch_tensor(arr, requires_grad = TRUE))

    f_nv <- function(...) {
      args <- list(...)
      out <- do.call(prim_concatenate, c(args, list(axis = axis)))
      nv_sum(out, axes = seq_len(naxes(out)), drop = TRUE)
    }

    grads_nv <- do.call(jit(gradient(f_nv)), nvs)

    out_th <- torch::torch_cat(ths, dim = axis)
    torch::torch_sum(out_th)$backward()

    for (i in seq_len(n)) {
      testthat::expect_equal(
        xlamisc::as_array(grads_nv[[i]]),
        as_array_torch(ths[[i]]$grad),
        tolerance = tol
      )
    }
  }
  verify_grad_concatenate(list(c(2L, 3L), c(2L, 4L)))
  verify_grad_concatenate(list(c(2L, 2L), c(2L, 3L), c(2L, 1L)))
  verify_grad_concatenate(list(c(1, 3), c(2, 3)), 1L)
})

test_that("prim_prod", {
  # Avoid division by zero in the per-element gradient.
  shp <- c(2L, 3L)
  dtype <- "f32"

  check_against_torch <- function(x_arr, axis) {
    x_nv <- nv_array(x_arr, dtype = "f32")
    x_th <- torch::torch_tensor(x_arr, requires_grad = TRUE, dtype = torch::torch_float32())

    f_nv <- function(x) {
      y <- prim_prod(x, axes = axis, drop = TRUE)
      nv_sum(y, axes = seq_along(shape(y)), drop = TRUE)
    }
    grads_nv <- jit(gradient(f_nv))(x_nv)

    out_th <- torch::torch_prod(x_th, dim = axis, keepdim = FALSE)
    torch::torch_sum(out_th)$backward()

    expect_equal(xlamisc::as_array(grads_nv[[1L]]), as_array_torch(x_th$grad), tolerance = 1e-4)
  }

  x <- array(runif(6), dim = c(2, 3))
  check_against_torch(x, 1)

  # Safe at zeros: matches PyTorch's prod_safe_zeros_backward.
  x_zero <- array(c(2, 0, 5, 1, 4, 6), dim = c(2L, 3L))
  check_against_torch(x_zero, 2L)

  x_two_zeros <- array(c(2, 0, 0, 1, 4, 6), dim = c(2L, 3L))
  check_against_torch(x_two_zeros, 2L)

  # Reducing multiple axes at once is not supported by torch::torch_prod,
  # so check against a hand-crafted expected gradient.
  x_multi <- array(c(1, 2, 3, 4, 5, 6), dim = c(2L, 3L))
  x_nv <- nv_array(x_multi, dtype = "f32")
  f_multi <- function(x) prim_prod(x, axes = c(1L, 2L), drop = TRUE)
  grads_nv <- jit(gradient(f_multi))(x_nv)
  expected <- array(prod(x_multi) / x_multi, dim = dim(x_multi))
  expect_equal(xlamisc::as_array(grads_nv[[1L]]), expected, tolerance = 1e-4)
})

describe("prim_static_slice", {
  verify_slice_grad <- function(shp, start_indices, end_indices, strides, torch_slice_fn) {
    dtype <- "f32"
    x_arr <- generate_test_data(shp, dtype = dtype)
    x_nv <- nv_array(x_arr, dtype = dtype)
    x_th <- torch::torch_tensor(x_arr, requires_grad = TRUE, dtype = torch::torch_float32())

    f_nv <- function(x) {
      out <- prim_static_slice(x, start_indices, end_indices, strides)
      nv_sum(out, axes = seq_len(naxes(out)), drop = TRUE)
    }

    grads_nv <- jit(gradient(f_nv))(x_nv)
    out_th <- torch_slice_fn(x_th)
    torch::torch_sum(out_th)$backward()

    testthat::expect_equal(xlamisc::as_array(grads_nv[[1L]]), as_array_torch(x_th$grad), tolerance = 1e-5)
  }

  it("works with unit strides", {
    verify_slice_grad(
      c(4L, 5L),
      c(2L, 2L),
      c(4L, 4L),
      c(1L, 1L),
      \(x) x[2:4, 2:4]
    )
  })

  it("works with non-unit strides", {
    verify_slice_grad(
      c(6L, 8L),
      c(1L, 1L),
      c(6L, 8L),
      c(2L, 2L),
      \(x) {
        x[c(1, 3, 5), c(1, 3, 5, 7)]
      }
    )
  })
})

test_that("prim_remainder", {
  # Compare against torch_fmod (truncating, sign-of-dividend) which matches
  # StableHLO `remainder` semantics. torch_remainder is flooring and would only
  # agree with us on same-sign inputs.
  gen_nonzero <- function(shp, dtype) {
    vals <- generate_test_data(shp, dtype = dtype)
    # Shift values away from zero to avoid division by zero
    if (length(shp) == 0L) {
      if (abs(vals) < 0.5) vals <- vals + sign(vals + 0.1) * 1
    } else {
      vals[abs(vals) < 0.5] <- vals[abs(vals) < 0.5] + sign(vals[abs(vals) < 0.5] + 0.1) * 1
    }
    if (length(shp) == 0L) vals else array(vals, shp)
  }

  verify_grad_biv(
    prim_remainder,
    torch::torch_fmod,
    tol = 1e-5,
    gen_rhs = sampler_nonzero(0.5) # avoid zero divisors
  )
})

gen_spd_matrix <- function(n) {
  R <- matrix(rnorm(n * n), n, n)
  A <- R %*% t(R) + diag(n)
  array(A, dim = c(n, n))
}

gen_tri_matrix <- function(n, lower, unit_diagonal) {
  M <- matrix(0, n, n)
  if (lower) {
    M[lower.tri(M, diag = TRUE)] <- rnorm(n * (n + 1) / 2)
  } else {
    M[upper.tri(M, diag = TRUE)] <- rnorm(n * (n + 1) / 2)
  }
  if (unit_diagonal) {
    diag(M) <- 1
  }
  M
}

# An array whose trailing batch axes, after its first two, come first instead,
# as torch takes them, and back.
to_batch_first <- function(x) {
  n <- length(dim(x))
  if (n <= 2L) x else aperm(x, c(seq_len(n - 2L) + 2L, 1L, 2L))
}

from_batch_first <- function(x, n_batch) {
  if (!n_batch) x else aperm(x, c(n_batch + 1L, n_batch + 2L, seq_len(n_batch)))
}

describe("prim_chol", {
  # `batch` is the shape of the trailing batch axes, which torch puts first.
  verify_cholesky_grad <- function(lower, batch = integer()) {
    n <- sample(2:4, 1L)
    A_r <- array(replicate(max(prod(batch), 1L), gen_spd_matrix(n)), c(n, n, batch))

    A_anvl <- nv_array(A_r, dtype = "f64")
    A_torch <- torch::torch_tensor(to_batch_first(A_r), requires_grad = TRUE, dtype = torch::torch_float64())

    f_anvl <- function(A) {
      L <- prim_chol(A, lower = lower)
      nv_sum(L, axes = seq_len(naxes(L)))
    }
    grad_anvl <- as_array(jit(gradient(f_anvl))(A_anvl)[[1L]])

    L_torch <- torch::linalg_cholesky(A_torch)
    if (!lower) {
      L_torch <- L_torch$transpose(-2L, -1L)
    }
    torch::torch_sum(L_torch)$backward()
    grad_torch <- from_batch_first(as_array_torch(A_torch$grad), length(batch))

    expect_equal(grad_anvl, grad_torch, tolerance = 1e-5)
  }

  it("lower = TRUE", verify_cholesky_grad(lower = TRUE))
  it("lower = FALSE", verify_cholesky_grad(lower = FALSE))
  it("batched, lower = TRUE", verify_cholesky_grad(lower = TRUE, batch = c(2L, 3L)))
  it("batched, lower = FALSE", verify_cholesky_grad(lower = FALSE, batch = 2L))
})

describe("prim_triangular_solve", {
  # `batch` is the shape of the trailing batch axes, which torch puts first.
  verify_triangular_solve_grad <- function(left_side, lower, transpose_a, unit_diagonal, batch = integer()) {
    n <- sample(2:4, 1L)
    m <- sample(1:3, 1L)
    size <- max(prod(batch), 1L)
    a_r <- array(replicate(size, gen_tri_matrix(n, lower, unit_diagonal)), c(n, n, batch))
    b_shape <- if (left_side) c(n, m) else c(m, n)
    b_r <- array(rnorm(n * m * size), c(b_shape, batch))

    a_anvl <- nv_array(a_r, dtype = "f64")
    b_anvl <- nv_array(b_r, dtype = "f64")

    a_torch <- torch::torch_tensor(to_batch_first(a_r), requires_grad = TRUE, dtype = torch::torch_float64())
    b_torch <- torch::torch_tensor(to_batch_first(b_r), requires_grad = TRUE, dtype = torch::torch_float64())

    f_anvl <- function(a, b) {
      x <- prim_triangular_solve(
        a,
        b,
        left_side = left_side,
        lower = lower,
        unit_diagonal = unit_diagonal,
        transpose_a = transpose_a
      )
      nv_sum(x, axes = seq_len(naxes(x)))
    }
    grads_anvl <- jit(gradient(f_anvl))(a_anvl, b_anvl)

    is_upper <- if (transpose_a) lower else !lower
    a_effective <- if (transpose_a) a_torch$transpose(-2L, -1L) else a_torch
    x_torch <- torch::linalg_solve_triangular(
      a_effective,
      b_torch,
      upper = is_upper,
      left = left_side,
      unitriangular = unit_diagonal
    )
    torch::torch_sum(x_torch)$backward()

    n_batch <- length(batch)
    expect_equal(as_array(grads_anvl[[1L]]), from_batch_first(as_array_torch(a_torch$grad), n_batch), tolerance = 1e-5)
    expect_equal(as_array(grads_anvl[[2L]]), from_batch_first(as_array_torch(b_torch$grad), n_batch), tolerance = 1e-5)
  }

  it(
    "left_side, lower, no transpose",
    verify_triangular_solve_grad(
      left_side = TRUE,
      lower = TRUE,
      transpose_a = FALSE,
      unit_diagonal = FALSE
    )
  )
  it(
    "left_side, lower, transpose",
    verify_triangular_solve_grad(
      left_side = TRUE,
      lower = TRUE,
      transpose_a = TRUE,
      unit_diagonal = FALSE
    )
  )
  it(
    "left_side, upper, no transpose",
    verify_triangular_solve_grad(
      left_side = TRUE,
      lower = FALSE,
      transpose_a = FALSE,
      unit_diagonal = FALSE
    )
  )
  it(
    "right_side, lower, no transpose",
    verify_triangular_solve_grad(
      left_side = FALSE,
      lower = TRUE,
      transpose_a = FALSE,
      unit_diagonal = FALSE
    )
  )
  it(
    "right_side, upper, transpose",
    verify_triangular_solve_grad(
      left_side = FALSE,
      lower = FALSE,
      transpose_a = TRUE,
      unit_diagonal = FALSE
    )
  )
  it(
    "left_side, lower, unit_diagonal",
    verify_triangular_solve_grad(
      left_side = TRUE,
      lower = TRUE,
      transpose_a = FALSE,
      unit_diagonal = TRUE
    )
  )

  it(
    "batched, left_side, lower, transpose",
    verify_triangular_solve_grad(
      left_side = TRUE,
      lower = TRUE,
      transpose_a = TRUE,
      unit_diagonal = FALSE,
      batch = c(2L, 3L)
    )
  )
  it(
    "batched, right_side, upper, unit_diagonal",
    verify_triangular_solve_grad(
      left_side = FALSE,
      lower = FALSE,
      transpose_a = FALSE,
      unit_diagonal = TRUE,
      batch = 2L
    )
  )

  # Verify the gradient zeros out non-triangular elements even when input is dense
  verify_triangular_solve_masking <- function(lower, unit_diagonal) {
    n <- 3L
    a_r <- matrix(seq_len(n * n), n, n) + 0
    diag(a_r) <- n + seq_len(n)
    b_r <- matrix(rnorm(n * 2L), n, 2L)

    a <- nv_array(a_r, dtype = "f64")
    b <- nv_array(b_r, dtype = "f64")

    f <- function(a, b) {
      x <- prim_triangular_solve(
        a,
        b,
        left_side = TRUE,
        lower = lower,
        unit_diagonal = unit_diagonal,
        transpose_a = FALSE
      )
      nv_sum(x, axes = c(1L, 2L))
    }
    grad_a <- as_array(jit(gradient(f))(a, b)[[1L]])

    if (lower) {
      expect_true(all(grad_a[upper.tri(grad_a)] == 0))
    } else {
      expect_true(all(grad_a[lower.tri(grad_a)] == 0))
    }
    if (unit_diagonal) {
      expect_true(all(diag(grad_a) == 0))
    }
  }

  it("masking: lower", verify_triangular_solve_masking(lower = TRUE, unit_diagonal = FALSE))
  it("masking: upper", verify_triangular_solve_masking(lower = FALSE, unit_diagonal = FALSE))
  it("masking: lower, unit_diagonal", verify_triangular_solve_masking(lower = TRUE, unit_diagonal = TRUE))
  it("masking: upper, unit_diagonal", verify_triangular_solve_masking(lower = FALSE, unit_diagonal = TRUE))
})

describe("prim_lu", {
  # `batch` is the shape of the trailing batch axes, which torch puts first.
  # torch's `torch_lu()` factors like LAPACK's getrf, so it packs the same `LU`
  # with the same pivots.
  verify_lu_grad <- function(m, n, batch = integer()) {
    withr::local_seed(1L)
    shp <- c(m, n, batch)
    x_r <- array(rnorm(prod(shp)), shp)
    w_r <- array(rnorm(prod(shp)), shp)

    f_anvl <- function(x, w) nv_sum(prim_lu(x)$LU * w)
    grad_anvl <- jit(gradient(f_anvl, wrt = "x"))(nv_array(x_r, dtype = "f64"), nv_array(w_r, dtype = "f64"))$x

    x_torch <- torch::torch_tensor(to_batch_first(x_r), requires_grad = TRUE, dtype = torch::torch_float64())
    w_torch <- torch::torch_tensor(to_batch_first(w_r), dtype = torch::torch_float64())
    torch::torch_sum(torch::torch_lu(x_torch)[[1L]] * w_torch)$backward()

    expect_equal(as_array(grad_anvl), from_batch_first(as_array_torch(x_torch$grad), length(batch)), tolerance = 1e-8)
  }

  it("matches torch's gradient for a square matrix", verify_lu_grad(3L, 3L))
  it("matches torch's gradient for a tall matrix", verify_lu_grad(4L, 2L))
  it("matches torch's gradient for a wide matrix", verify_lu_grad(2L, 4L))
  it("matches torch's gradient for a batch of square matrices", verify_lu_grad(3L, 3L, batch = c(2L, 3L)))
  it("matches torch's gradient for a batch of wide matrices", verify_lu_grad(2L, 3L, batch = 2L))
})

describe("prim_scan", {
  # An RNN, h_t = tanh(W h_{t-1} + x_t), differentiated with respect to the
  # initial state, the inputs and the weight it closes over.
  verify_rnn_grad <- function(reverse) {
    n <- sample(2:4, 1L)
    steps <- sample(2:5, 1L)
    W_r <- matrix(rnorm(n * n, sd = 0.5), n, n)
    h0_r <- rnorm(n)
    xs_r <- matrix(rnorm(steps * n), steps, n)

    f_anvl <- function(W, h0, xs) {
      body <- function(carry, x) {
        h <- tanh(nv_matmul(W, carry$h) + x$v)
        list(carry = list(h = h), out = h)
      }
      r <- prim_scan(list(h = h0), list(v = xs), body, steps = steps, reverse = reverse)
      nv_sum(r$out) + nv_sum(r$carry$h)
    }
    grads <- jit(gradient(f_anvl))(
      nv_array(W_r, dtype = "f64"),
      nv_array(h0_r, dtype = "f64", shape = c(n, 1L)),
      nv_array(aperm(xs_r), dtype = "f64", shape = c(n, 1L, steps))
    )

    W <- torch::torch_tensor(W_r, dtype = torch::torch_float64(), requires_grad = TRUE)
    h0 <- torch::torch_tensor(h0_r, dtype = torch::torch_float64(), requires_grad = TRUE)
    xs <- torch::torch_tensor(xs_r, dtype = torch::torch_float64(), requires_grad = TRUE)
    h <- h0
    loss <- torch::torch_zeros(1L, dtype = torch::torch_float64())
    for (t in if (reverse) rev(seq_len(steps)) else seq_len(steps)) {
      h <- torch::torch_tanh(torch::torch_matmul(W, h) + xs[t, ])
      loss <- loss + torch::torch_sum(h)
    }
    loss <- loss + torch::torch_sum(h)
    loss$backward()

    expect_equal(as_array(grads$W), as_array_torch(W$grad), tolerance = 1e-10)
    expect_equal(as.numeric(as_array(grads$h0)), as.numeric(as_array_torch(h0$grad)), tolerance = 1e-10)
    expect_equal(
      array(as_array(grads$xs), c(n, steps)),
      aperm(as_array_torch(xs$grad)),
      tolerance = 1e-10
    )
  }

  it("matches torch on a recurrence", verify_rnn_grad(reverse = FALSE))
  it("matches torch on a recurrence run in reverse", verify_rnn_grad(reverse = TRUE))
})

describe("prim_convolution", {
  # Compares the gradients of `sum(conv(x, kernel) * cotangent)`. A random
  # cotangent pins down where the gradient of each output lands, which the
  # all-ones cotangent of a plain sum would not.
  verify_conv_grad <- function(x_shape, kernel_shape, f_anvl, f_torch) {
    x <- generate_test_data(x_shape, "f64")
    kernel <- generate_test_data(kernel_shape, "f64")
    x_torch <- torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = TRUE)
    kernel_torch <- torch::torch_tensor(kernel, dtype = torch::torch_float64(), requires_grad = TRUE)
    out_torch <- f_torch(x_torch, kernel_torch)
    cotangent <- generate_test_data(out_torch$shape, "f64")
    torch::torch_sum(out_torch * torch::torch_tensor(cotangent, dtype = torch::torch_float64()))$backward()

    f <- function(x, kernel, cotangent) nv_sum(f_anvl(x, kernel) * cotangent)
    grads <- jit(gradient(f, wrt = c("x", "kernel")))(
      nv_array(x, dtype = "f64"),
      nv_array(kernel, dtype = "f64"),
      nv_array(cotangent, dtype = "f64")
    )
    expect_equal(as_array(grads[[1L]]), as_array_torch(x_torch$grad), tolerance = 1e-8)
    expect_equal(as_array(grads[[2L]]), as_array_torch(kernel_torch$grad), tolerance = 1e-8)
  }

  # nv_conv{1,2,3}d's layouts are the full axis reversals of torch's NC(D)HW:
  # `reversed(conv)` takes and returns arrays in them, and runs the torch
  # convolution `conv` in between.
  rev_tensor <- function(x) x$permute(rev(seq_len(x$dim())))
  reversed <- function(conv) {
    function(x, kernel) rev_tensor(conv(rev_tensor(x), rev_tensor(kernel)))
  }

  # A 1-D convolution in nv_conv1d()'s layout.
  conv1d_wcn <- function(x, kernel, padding, window_strides = 1L, x_dilation = 1L, kernel_dilation = 1L, ...) {
    prim_convolution(
      x,
      kernel,
      x_spatial_axes = 1L,
      x_feature_axis = 2L,
      x_batch_axis = 3L,
      kernel_spatial_axes = 1L,
      kernel_input_feature_axis = 2L,
      kernel_output_feature_axis = 3L,
      output_spatial_axes = 1L,
      output_feature_axis = 2L,
      output_batch_axis = 3L,
      window_strides = window_strides,
      padding = padding,
      x_dilation = x_dilation,
      kernel_dilation = kernel_dilation,
      ...
    )
  }

  it("matches nnf_conv1d with stride, padding and dilation", {
    conv <- function(stride, padding, dilation) {
      verify_conv_grad(
        c(10L, 3L, 2L),
        c(3L, 3L, 4L),
        \(x, k) nv_conv1d(x, k, stride = stride, padding = padding, dilation = dilation),
        reversed(\(x, k) torch::nnf_conv1d(x, k, stride = stride, padding = padding, dilation = dilation))
      )
    }
    conv(stride = 1L, padding = 0L, dilation = 1L)
    # the last input element falls outside every window
    conv(stride = 3L, padding = 0L, dilation = 1L)
    conv(stride = 2L, padding = 1L, dilation = 2L)
    # padding wider than the window
    conv(stride = 2L, padding = 3L, dilation = 1L)
  })

  it("matches nnf_conv2d with per-axis stride, padding and dilation", {
    # nv_conv2d() takes them as (W, H), torch as (H, W)
    verify_conv_grad(
      c(6L, 7L, 3L, 2L),
      c(2L, 3L, 3L, 4L),
      \(x, k) nv_conv2d(x, k, stride = c(1L, 2L), padding = c(0L, 1L), dilation = c(2L, 1L)),
      reversed(\(x, k) torch::nnf_conv2d(x, k, stride = c(2L, 1L), padding = c(1L, 0L), dilation = c(1L, 2L)))
    )
  })

  it("matches nnf_conv2d with feature groups", {
    conv <- function(x_shape, kernel_shape, groups) {
      verify_conv_grad(
        x_shape,
        kernel_shape,
        \(x, k) nv_conv2d(x, k, stride = 2L, padding = 1L, groups = groups),
        reversed(\(x, k) torch::nnf_conv2d(x, k, stride = 2L, padding = 1L, groups = groups))
      )
    }
    conv(c(5L, 5L, 4L, 2L), c(3L, 3L, 2L, 6L), groups = 2L)
    # depthwise, with and without a channel multiplier
    conv(c(5L, 5L, 3L, 1L), c(3L, 3L, 1L, 3L), groups = 3L)
    conv(c(5L, 5L, 3L, 1L), c(3L, 3L, 1L, 6L), groups = 3L)
  })

  it("matches nnf_conv3d", {
    verify_conv_grad(
      c(4L, 5L, 4L, 2L, 1L),
      c(2L, 3L, 2L, 2L, 3L),
      \(x, k) nv_conv3d(x, k, stride = 2L, padding = 1L),
      reversed(\(x, k) torch::nnf_conv3d(x, k, stride = 2L, padding = 1L))
    )
  })

  it("matches nnf_pad + nnf_conv1d for asymmetric and negative padding", {
    conv <- function(low, high, stride = 1L, dilation = 1L) {
      verify_conv_grad(
        c(9L, 3L, 2L),
        c(3L, 3L, 4L),
        \(x, k) {
          padding <- matrix(c(low, high), nrow = 1L)
          conv1d_wcn(x, k, padding = padding, window_strides = stride, kernel_dilation = dilation)
        },
        reversed(\(x, k) torch::nnf_conv1d(torch::nnf_pad(x, c(low, high)), k, stride = stride, dilation = dilation))
      )
    }
    conv(2L, 0L)
    conv(-1L, 2L)
    conv(1L, -2L)
    conv(-2L, 3L, stride = 2L, dilation = 2L)
    conv(3L, -1L, stride = 3L)
  })

  it("matches a convolution of the zero-interleaved input for x_dilation", {
    # `x_dilation = d` puts `d - 1` zeros between neighbouring elements of `x`,
    # here an NCW tensor.
    interleave_zeros <- function(x, d) {
      w <- x$shape[3L]
      zeros <- rep(list(torch::torch_zeros_like(x)), d - 1L)
      spread <- torch::torch_stack(c(list(x), zeros), dim = 4L)
      spread$reshape(c(x$shape[1:2], d * w))[,, seq_len(d * (w - 1L) + 1L)]
    }
    conv <- function(x_dilation, stride = 1L, dilation = 1L, groups = 1L) {
      verify_conv_grad(
        c(5L, 4L, 2L),
        c(3L, 4L %/% groups, 6L),
        \(x, k) {
          conv1d_wcn(
            x,
            k,
            padding = matrix(1L, nrow = 1L, ncol = 2L),
            window_strides = stride,
            x_dilation = x_dilation,
            kernel_dilation = dilation,
            feature_group_count = groups
          )
        },
        reversed(\(x, k) {
          torch::nnf_conv1d(
            interleave_zeros(x, x_dilation),
            k,
            stride = stride,
            padding = 1L,
            dilation = dilation,
            groups = groups
          )
        })
      )
    }
    conv(x_dilation = 2L)
    conv(x_dilation = 3L, stride = 2L, dilation = 2L, groups = 2L)
  })

  # `batch_group_count = n` convolves the `i`-th of `n` blocks of the batch
  # with the `i`-th block of output features, and stacks the results along
  # the features. `x` and `kernel` are torch's NC(D)HW tensors.
  batch_grouped_conv <- function(conv, x, kernel, n_groups, ...) {
    xs <- torch::torch_chunk(x, n_groups, dim = 1L)
    kernels <- torch::torch_chunk(kernel, n_groups, dim = 1L)
    torch::torch_cat(Map(\(a, b) conv(a, b, ...), xs, kernels), dim = 2L)
  }

  it("matches per-block convolutions for batch_group_count", {
    verify_conv_grad(
      c(8L, 3L, 4L),
      c(3L, 3L, 6L),
      \(x, k) conv1d_wcn(x, k, padding = matrix(0L, nrow = 1L, ncol = 2L), batch_group_count = 2L),
      reversed(\(x, k) batch_grouped_conv(torch::nnf_conv1d, x, k, 2L))
    )
  })

  # `x` in NWC, `kernel` in WIO and the result in WON layout, compared with a
  # torch convolution of the permuted arrays.
  conv1d_nwc <- function(x, kernel, ...) {
    prim_convolution(
      x,
      kernel,
      x_batch_axis = 1L,
      x_spatial_axes = 2L,
      x_feature_axis = 3L,
      kernel_spatial_axes = 1L,
      kernel_input_feature_axis = 2L,
      kernel_output_feature_axis = 3L,
      output_spatial_axes = 1L,
      output_feature_axis = 2L,
      output_batch_axis = 3L,
      window_strides = 2L,
      padding = matrix(1L, nrow = 1L, ncol = 2L),
      x_dilation = 1L,
      kernel_dilation = 1L,
      ...
    )
  }
  to_ncw <- function(x, kernel) list(x$permute(c(1L, 3L, 2L)), kernel$permute(c(3L, 2L, 1L)))
  from_ncw <- function(out) out$permute(c(3L, 2L, 1L))

  it("follows any axis layout with feature groups", {
    verify_conv_grad(
      c(2L, 9L, 4L),
      c(3L, 2L, 6L),
      \(x, k) conv1d_nwc(x, k, feature_group_count = 2L),
      \(x, k) {
        ncw <- to_ncw(x, k)
        from_ncw(torch::nnf_conv1d(ncw[[1L]], ncw[[2L]], stride = 2L, padding = 1L, groups = 2L))
      }
    )
  })

  it("follows any axis layout with batch groups", {
    verify_conv_grad(
      c(4L, 9L, 3L),
      c(3L, 3L, 6L),
      \(x, k) conv1d_nwc(x, k, batch_group_count = 2L),
      \(x, k) {
        ncw <- to_ncw(x, k)
        from_ncw(batch_grouped_conv(torch::nnf_conv1d, ncw[[1L]], ncw[[2L]], 2L, stride = 2L, padding = 1L))
      }
    )
  })

  # `x` and the result in CHWN, `kernel` in IHWO layout: the feature axes come
  # before the batch axis.
  conv2d_chwn <- function(x, kernel, ...) {
    prim_convolution(
      x,
      kernel,
      x_feature_axis = 1L,
      x_spatial_axes = 2:3,
      x_batch_axis = 4L,
      kernel_input_feature_axis = 1L,
      kernel_spatial_axes = 2:3,
      kernel_output_feature_axis = 4L,
      output_feature_axis = 1L,
      output_spatial_axes = 2:3,
      output_batch_axis = 4L,
      window_strides = c(2L, 1L),
      padding = matrix(1L, nrow = 2L, ncol = 2L),
      x_dilation = c(1L, 1L),
      kernel_dilation = c(1L, 1L),
      ...
    )
  }
  to_nchw <- function(x, kernel) list(x$permute(c(4L, 1L, 2L, 3L)), kernel$permute(c(4L, 1L, 2L, 3L)))
  from_nchw <- function(out) out$permute(c(2L, 3L, 4L, 1L))

  it("follows a layout with the feature axes first, with feature groups", {
    verify_conv_grad(
      c(4L, 5L, 4L, 2L),
      c(2L, 3L, 2L, 6L),
      \(x, k) conv2d_chwn(x, k, feature_group_count = 2L),
      \(x, k) {
        nchw <- to_nchw(x, k)
        from_nchw(torch::nnf_conv2d(nchw[[1L]], nchw[[2L]], stride = c(2L, 1L), padding = 1L, groups = 2L))
      }
    )
  })

  it("follows a layout with the feature axes first, with batch groups", {
    verify_conv_grad(
      c(3L, 5L, 4L, 4L),
      c(3L, 3L, 2L, 6L),
      \(x, k) conv2d_chwn(x, k, batch_group_count = 2L),
      \(x, k) {
        nchw <- to_nchw(x, k)
        from_nchw(batch_grouped_conv(torch::nnf_conv2d, nchw[[1L]], nchw[[2L]], 2L, stride = c(2L, 1L), padding = 1L))
      }
    )
  })
})

describe("prim_scatter", {
  # `x$scatter_reduce(dim = 1, ...)` in torch is a scatter into axis 1 of `x`;
  # for a matrix, every column is a batch of its own.
  scatter_axis1 <- function(x, indices, update, update_fn, unique_indices = FALSE) {
    if (length(shape(x)) == 1L) {
      batching <- integer()
    } else {
      batching <- 2L
    }
    prim_scatter(
      x,
      indices,
      update,
      update_window_axes = integer(),
      inserted_window_axes = 1L,
      x_batching_axes = batching,
      scatter_indices_batching_axes = batching,
      scatter_axes_to_x_axes = 1L,
      index_vector_axis = length(shape(indices)) + 1L,
      unique_indices = unique_indices,
      update_fn = update_fn
    )
  }

  verify_scatter_grad <- function(x, indices, update, update_fn, reduce, unique_indices = FALSE) {
    x_torch <- torch::torch_tensor(x, dtype = torch::torch_float64(), requires_grad = TRUE)
    update_torch <- torch::torch_tensor(update, dtype = torch::torch_float64(), requires_grad = TRUE)
    indices_torch <- torch::torch_tensor(indices, dtype = torch::torch_long())
    out_torch <- x_torch$scatter_reduce(1L, indices_torch, update_torch, reduce = reduce, include_self = TRUE)
    cotangent <- generate_test_data(dim(x) %||% length(x), "f64")
    torch::torch_sum(out_torch * torch::torch_tensor(cotangent, dtype = torch::torch_float64()))$backward()

    f <- function(x, update, indices, cotangent) {
      nv_sum(scatter_axis1(x, indices, update, update_fn, unique_indices) * cotangent)
    }
    grads <- jit(gradient(f, wrt = c("x", "update")))(
      nv_array(x, dtype = "f64"),
      nv_array(update, dtype = "f64"),
      nv_array(indices, dtype = "i64"),
      nv_array(cotangent, dtype = "f64")
    )
    expect_equal(as_array(grads$x), as_array_torch(x_torch$grad), tolerance = 1e-8)
    expect_equal(as_array(grads$update), as_array_torch(update_torch$grad), tolerance = 1e-8)
  }

  x <- generate_test_data(6L, "f64")
  update <- generate_test_data(5L, "f64")
  repeated <- array(c(2L, 5L, 2L, 1L, 2L))
  x_mat <- generate_test_data(c(4L, 3L), "f64")
  update_mat <- generate_test_data(c(5L, 3L), "f64")
  repeated_mat <- matrix(c(1L, 3L, 1L, 4L, 1L, 2L, 2L, 4L, 1L, 2L, 3L, 3L, 3L, 1L, 4L), nrow = 5L)

  it("adds", {
    verify_scatter_grad(x, repeated, update, "add", "sum")
    verify_scatter_grad(x_mat, repeated_mat, update_mat, "add", "sum")
  })

  it("multiplies with unique indices", {
    unique <- array(c(2L, 5L, 1L, 6L, 3L))
    verify_scatter_grad(x, unique, update, "mul", "prod", unique_indices = TRUE)
    unique_mat <- matrix(c(1L, 3L, 4L, 2L, 3L, 1L, 4L, 2L, 2L, 4L, 1L, 3L), nrow = 4L)
    verify_scatter_grad(x_mat, unique_mat, update_mat[1:4, ], "mul", "prod", unique_indices = TRUE)
  })

  it("takes the maximum and minimum", {
    verify_scatter_grad(x, repeated, update, "max", "amax")
    verify_scatter_grad(x, repeated, update, "min", "amin")
    verify_scatter_grad(x_mat, repeated_mat, update_mat, "max", "amax")
    verify_scatter_grad(x_mat, repeated_mat, update_mat, "min", "amin")
  })

  it("splits the gradient of a maximum among ties like torch", {
    verify_scatter_grad(c(1, 5, 2), array(c(2L, 2L, 3L, 1L)), c(5, 5, 3, 0), "max", "amax")
  })
})
