# A primitive tagged "elementwise" gets its pushforward rule from its pullback
# rule (`pushforward_from_pullback()`), which the pullback tests cover, one
# tagged "linear" applies itself to the tangents (`pushforward_linear()`), and
# one tagged "bilinear" applies itself to each tangent in place of its operand
# (`pushforward_bilinear()`), so only each derivation is checked here, on one
# primitive as an example. Every other pushforward rule has an entry in
# `pushforward_cases`.
# `check_pushforward_rule()` runs the same checks on each against references
# that do not use the pushforward rules. torch has no forward mode to compare
# with.

# Samplers for the values a case calls its primitive with, as a
# `function(shape)` returning an R array, or a number for the scalar shape.
unif <- function(lower, upper) {
  function(shape) shaped(runif(prod(shape), lower, upper), shape)
}
ints <- function(lower, upper) {
  function(shape) shaped(sample(lower:upper, prod(shape), replace = TRUE), shape)
}
fixed <- function(values) {
  function(shape) shaped(values, shape)
}
normal <- function() {
  function(shape) shaped(rnorm(prod(shape)), shape)
}
shaped <- function(values, shape) {
  if (length(shape)) array(values, shape) else values
}

# A sampler of a batch of matrices -- the first two axes of the shape form the
# matrix, any trailing ones are batch axes -- each drawn by `draw(rows, cols)`.
matrices <- function(draw) {
  function(shape) {
    each <- lapply(seq_len(prod(shape[-(1:2)])), \(i) draw(shape[[1L]], shape[[2L]]))
    array(unlist(each), shape)
  }
}
symmetric <- function() {
  matrices(\(n, cols) {
    x <- matrix(rnorm(n * n), n)
    x + t(x)
  })
}
positive_definite <- function() {
  matrices(\(n, cols) {
    x <- matrix(rnorm(n * n), n)
    tcrossprod(x) + diag(n)
  })
}
# the triangles of which are well-conditioned
diagonally_dominant <- function() {
  matrices(\(n, cols) matrix(runif(n * n, -1, 1), n) + diag(n + 1L, n))
}

# `x`, an R array or number, as an array of data type `dtype`.
anvl_array <- function(x, dtype) {
  if (is.null(dim(x))) nv_scalar(x, dtype = dtype) else nv_array(x, dtype = dtype)
}

# A call of a primitive: its arguments, as samplers -- a float sampler gives an
# array of the data type under test, a logical one a boolean array, an integer
# one an `i32` array -- the arguments to differentiate with respect to, the
# arguments that are scalars, which the primitive broadcasts to the shape of
# the others, the shapes of the other arguments where they are not `c(2, 3)`,
# samplers of the directions to differentiate in where they are not `normal()`
# -- for an argument whose tangents the primitive restricts, such as to
# symmetric matrices -- static parameters, a function `fn` of the arguments,
# by name, that calls the primitive in place of calling it with them, and
# whether to check forward-over-reverse.
pushforward_case <- function(
  args,
  wrt = names(args),
  scalar = character(),
  shapes = list(),
  directions = list(),
  params = list(),
  fn = NULL,
  hvp = TRUE
) {
  list(
    args = args,
    wrt = wrt,
    scalar = scalar,
    shapes = shapes,
    directions = directions,
    params = params,
    fn = fn,
    hvp = hvp
  )
}

f64 <- function(...) nv_array(c(...), dtype = "f64")

# The results of a primitive as an unnamed list, with one entry per output.
as_outputs <- function(r) {
  if (is.list(r) && !is_arrayish(r)) unname(r) else list(r)
}

# `prim_scatter()` of rows of `update` into the rows of `x`, a 5x3, that
# `indices` gives; an index of 9 is out of bounds.
scatter_rows_case <- function(indices, update_fn, unique_indices = FALSE) {
  pushforward_case(
    list(x = unif(-2, 2), scatter_indices = fixed(indices), update = unif(-2, 2)),
    wrt = c("x", "update"),
    shapes = list(x = c(5L, 3L), scatter_indices = c(length(indices), 1L), update = c(length(indices), 3L)),
    params = list(
      update_window_axes = 2L,
      inserted_window_axes = 1L,
      x_batching_axes = integer(),
      scatter_indices_batching_axes = integer(),
      scatter_axes_to_x_axes = 1L,
      index_vector_axis = 2L,
      unique_indices = unique_indices,
      update_fn = update_fn
    )
  )
}

# The pushforward rules of their own, named `<primitive>[/<variant>]`.
pushforward_cases <- list(
  # at f64 a conversion to f64 is the identity, at f32 one that changes the
  # data type
  convert = pushforward_case(list(x = unif(-2, 2)), params = list(dtype = "f64")),
  # an output that is not a float among those that are
  optimization_barrier = pushforward_case(
    list(x = unif(-2, 2), i = ints(-3L, 3L), y = unif(-2, 2)),
    wrt = c("x", "y"),
    shapes = list(y = 4L),
    fn = function(x, i, y) prim_optimization_barrier(list(x = x, i = i, y = y))
  ),
  which_max = pushforward_case(list(x = unif(-2, 2)), params = list(axis = 1L)),
  which_min = pushforward_case(list(x = unif(-2, 2)), params = list(axis = 2L)),
  bitcast_convert = pushforward_case(list(x = unif(-2, 2)), params = list(dtype = "i64")),
  max = pushforward_case(list(x = unif(-2, 2)), shapes = list(x = c(3L, 4L)), params = list(axes = 2L)),
  "max/keep" = pushforward_case(
    list(x = unif(-2, 2)),
    shapes = list(x = c(3L, 4L)),
    params = list(axes = 1L, drop = FALSE)
  ),
  "max/empty" = pushforward_case(list(x = unif(-2, 2)), shapes = list(x = c(0L, 3L)), params = list(axes = 1L)),
  min = pushforward_case(list(x = unif(-2, 2)), params = list(axes = c(1L, 2L))),
  # the pullback rule computes with prim_cumprod, which has no pushforward rule
  prod = pushforward_case(
    list(x = unif(0.5, 1.5)),
    shapes = list(x = c(3L, 4L)),
    params = list(axes = 1L),
    hvp = FALSE
  ),
  "prod/zero" = pushforward_case(
    list(x = fixed(c(0.5, 0, 1.5, 0.8, 1.2, 0, 0.9, 1.1, 0, 0.7, 1.3, 0.6))),
    shapes = list(x = c(3L, 4L)),
    params = list(axes = 2L),
    hvp = FALSE
  ),
  cummax = pushforward_case(list(x = unif(-2, 2)), shapes = list(x = c(4L, 3L)), params = list(axis = 1L)),
  cummin = pushforward_case(list(x = unif(-2, 2)), shapes = list(x = c(3L, 4L)), params = list(axis = 2L)),
  sort = pushforward_case(list(x = unif(-2, 2)), fn = function(x) prim_sort(list(x), axis = 2L)),
  # the key and its payloads, one of them an integer without a tangent
  "sort/payloads" = pushforward_case(
    list(key = unif(-2, 2), payload = unif(-2, 2), index = ints(1L, 3L)),
    wrt = c("key", "payload"),
    fn = function(key, payload, index) prim_sort(list(key, payload, index), axis = 1L, decreasing = TRUE)
  ),
  top_k = pushforward_case(list(x = unif(-2, 2)), shapes = list(x = c(5L, 3L)), params = list(k = 3L, indices = TRUE)),
  "top_k/values" = pushforward_case(
    list(x = unif(-2, 2)),
    shapes = list(x = c(5L, 3L)),
    params = list(k = 2L, indices = FALSE)
  ),
  scatter = scatter_rows_case(c(4L, 2L), "replace", unique_indices = TRUE),
  "scatter/replace" = scatter_rows_case(c(4L, 2L, 4L, 9L), "replace"),
  "scatter/add" = scatter_rows_case(c(4L, 2L, 4L, 9L), "add"),
  "scatter/sub" = scatter_rows_case(c(4L, 2L, 4L), "sub"),
  "scatter/mul" = scatter_rows_case(c(4L, 2L, 9L), "mul", unique_indices = TRUE),
  "scatter/max" = scatter_rows_case(c(4L, 2L, 4L, 9L), "max"),
  "scatter/min" = scatter_rows_case(c(4L, 2L, 4L), "min"),
  # The pushforward rule of `prim_chol()` takes the factor as a function of the
  # symmetric matrices, as its pullback rule does, so the directions are
  # symmetric.
  chol = pushforward_case(
    list(x = positive_definite()),
    shapes = list(x = c(3L, 3L, 2L)),
    directions = list(x = symmetric()),
    params = list(lower = TRUE)
  ),
  "chol/upper" = pushforward_case(
    list(x = positive_definite()),
    shapes = list(x = c(3L, 3L)),
    directions = list(x = symmetric()),
    params = list(lower = FALSE)
  ),
  triangular_solve = pushforward_case(
    list(a = diagonally_dominant(), b = unif(-2, 2)),
    shapes = list(a = c(3L, 3L, 2L), b = c(3L, 2L, 2L)),
    params = list(left_side = TRUE, lower = TRUE, unit_diagonal = FALSE, transpose_a = FALSE)
  ),
  "triangular_solve/right" = pushforward_case(
    list(a = diagonally_dominant(), b = unif(-2, 2)),
    shapes = list(a = c(3L, 3L), b = c(2L, 3L)),
    params = list(left_side = FALSE, lower = FALSE, unit_diagonal = TRUE, transpose_a = TRUE)
  ),
  "triangular_solve/upper" = pushforward_case(
    list(a = diagonally_dominant(), b = unif(-2, 2)),
    shapes = list(a = c(3L, 3L), b = c(3L, 2L)),
    params = list(left_side = TRUE, lower = FALSE, unit_diagonal = FALSE, transpose_a = TRUE)
  )
)

# Whether the pushforward rule of `prim` is derived from its tags: from its
# pullback rule (`pushforward_from_pullback()`), or as that of a linear
# (`pushforward_linear()`) or a bilinear primitive (`pushforward_bilinear()`).
derived_from_tags <- function(prim) {
  rule <- body(prim[["pushforward"]])
  identical(rule, body(pushforward_from_pullback(prim[["pullback"]]))) ||
    identical(rule, body(pushforward_linear(prim))) ||
    identical(rule, body(pushforward_bilinear(prim)))
}

# `body(args)`, for `args` a named list, as a function with one formal per name.
with_formals <- function(arg_names, body) {
  f <- function() body(mget(arg_names, envir = environment()))
  formals(f) <- stats::setNames(rep(list(quote(expr = )), length(arg_names)), arg_names)
  f
}

# The tangent of `fn` at the arguments `x` along `t`, a list with a direction
# for some of them.
tangent_along <- function(fn, x, t) {
  do.call(do.call(pushforward, c(list(fn), x)), t)
}

# `fn` of the arguments `t` names alone, the others held at `x`.
fixing <- function(fn, x, t) {
  with_formals(names(t), function(a) {
    args <- x
    args[names(a)] <- a
    do.call(fn, args)
  })
}

# Checks the pushforward rule of `prim_<name>` on `case`, at f64, on each of
# its float outputs, against the pullback, which does not use the pushforward
# rules:
#   - the tangent along each argument in `wrt` alone, and along all of them at
#     once: element i of J t is <J^T e_i, t>, with J^T e_i the pullback of the
#     i-th unit cotangent;
#   - forward-over-reverse against reverse-over-reverse, if `case$hvp` is not
#     `FALSE`: the tangent of the gradient of <u, f> along t is its Hessian
#     times t, and as the Hessian is symmetric, so is the pullback of the
#     gradient along t. That needs both rules for whatever the pullback rule
#     computes with;
#   - at f32, that the tangent has the data type of the output.
# An output that is not a float has no derivative, and so no tangent.
check_pushforward_rule <- function(name, case) {
  prim <- primitive_env[[name]]
  shape_of <- function(nm) if (nm %in% case$scalar) integer() else case$shapes[[nm]] %||% c(2L, 3L)
  args <- Map(\(sample, nm) sample(shape_of(nm)), case$args, names(case$args))
  arrays_at <- function(dtype) {
    lapply(args, \(a) {
      anvl_array(
        a,
        dtype = if (is.logical(a)) {
          "bool"
        } else if (is.integer(a)) {
          "i32"
        } else {
          dtype
        }
      )
    })
  }
  directions <- lapply(case$wrt, \(nm) (case$directions[[nm]] %||% normal())(shape_of(nm)))
  names(directions) <- case$wrt

  f <- case$fn %||% with_formals(names(args), \(a) do.call(prim, c(a, case$params)))
  x <- arrays_at("f64")
  t <- lapply(directions, anvl_array, dtype = "f64")
  outs <- trace_fn(f, x)$outputs
  is_float <- vapply(outs, \(o) is_dtype_float(dtype(o)), logical(1L))

  if (!any(is_float)) {
    jit(function(x, t) {
      tangents <- as_outputs(tangent_along(f, x, t))
      expect_true(all(vapply(tangents, is.null, logical(1L))))
      x[[1L]]
    })(x, t)
    return(invisible())
  }

  # `fn` with its float outputs alone, as an unnamed list
  float_outputs <- function(fn) with_formals(names(args), \(a) as_outputs(do.call(fn, a))[is_float])
  g <- float_outputs(f)
  out_shapes <- lapply(outs[is_float], shape)
  as_cotangent <- \(values) Map(\(v, s) anvl_array(shaped(v, s), dtype = "f64"), values, out_shapes)
  zeros <- lapply(out_shapes, \(s) numeric(prod(s)))
  # one unit cotangent per element of each float output
  unit_output <- rep(seq_along(out_shapes), lengths(zeros))
  units <- Map(
    \(k, i) as_cotangent(replace(zeros, k, list(replace(zeros[[k]], i, 1)))),
    unit_output,
    sequence(lengths(zeros))
  )
  u <- as_cotangent(lapply(zeros, \(z) rnorm(length(z))))
  run <- jit(function(x, t, u, units) {
    along <- c(lapply(names(t), \(nm) t[nm]), list(t))
    # the rows of the Jacobian, J^T e_i
    rows <- lapply(units, do.call(pullback, c(list(fixing(g, x, t)), x[names(t)])))
    # element i of J d is <J^T e_i, d>
    reference_along <- function(d) {
      lapply(rows, \(row) Reduce(`+`, Map(\(nm) sum(row[[nm]] * d[[nm]]), names(d))))
    }
    c(
      list(
        tangent = lapply(along, \(d) tangent_along(g, x, d)),
        reference = lapply(along, reference_along)
      ),
      if (case$hvp) {
        loss <- with_formals(names(x), \(a) Reduce(`+`, Map(\(o, w) sum(o * w), do.call(g, a), u)))
        grad <- gradient(loss, wrt = names(t))
        list(
          hvp = tangent_along(grad, x, t),
          hvp_reverse = do.call(pullback, c(list(fixing(grad, x, t)), x[names(t)]))(t)
        )
      }
    )
  })
  res <- run(x, t, u, units)

  labels <- c(paste("along", names(t)), "along all")
  out_dtypes <- lapply(outs[is_float], dtype)
  for (i in seq_along(res$tangent)) {
    for (k in seq_along(out_dtypes)) {
      label <- if (length(out_dtypes) > 1L) sprintf("%s, output %d", labels[[i]], k) else labels[[i]]
      expect_equal(dtype(res$tangent[[i]][[k]]), out_dtypes[[k]], label = label)
      expect_equal(
        as.vector(as_array(res$tangent[[i]][[k]])),
        vapply(res$reference[[i]][unit_output == k], as_array, numeric(1L)),
        tolerance = 1e-10,
        label = label
      )
    }
  }
  for (nm in names(res$hvp)) {
    expect_equal(as_array(res$hvp[[nm]]), as_array(res$hvp_reverse[[nm]]), tolerance = 1e-10, label = paste("hvp", nm))
  }

  x32 <- arrays_at("f32")
  tangent32 <- jit(\(x, t) tangent_along(g, x, t))(x32, lapply(directions, anvl_array, dtype = "f32"))
  outs32 <- trace_fn(g, x32)$outputs
  for (k in seq_along(tangent32)) {
    expect_equal(dtype(tangent32[[k]]), dtype(outs32[[k]]))
    expect_equal(as_array(tangent32[[k]]), as_array(res$tangent[[length(res$tangent)]][[k]]), tolerance = 1e-4)
  }
}

describe("pushforward rules", {
  it("have a case for every primitive with a rule of its own", {
    prims <- mget(ls(primitive_env), envir = primitive_env)
    own <- Filter(\(p) !is.null(p[["pushforward"]]) && !derived_from_tags(p), prims)
    cased <- unique(sub("/.*", "", names(pushforward_cases)))
    expect_setequal(cased, names(own))
  })

  for (name in names(pushforward_cases)) {
    it(sprintf("of prim_%s agree with the pullback", name), {
      withr::local_seed(1L)
      check_pushforward_rule(sub("/.*", "", name), pushforward_cases[[name]])
    })
  }

  it("of prim_scatter differentiate an update_fn given by name, with respect to the update of a multiplying one only with unique indices", {
    scatter <- function(x, update, update_fn) {
      prim_scatter(
        x,
        nv_array(matrix(c(2L, 2L)), dtype = "i32"),
        update,
        update_window_axes = integer(),
        inserted_window_axes = 1L,
        x_batching_axes = integer(),
        scatter_indices_batching_axes = integer(),
        scatter_axes_to_x_axes = 1L,
        index_vector_axis = 2L,
        update_fn = update_fn
      )
    }
    push <- function(update_fn, ...) {
      jit(function(x, update) {
        pushforward(\(x, update) scatter(x, update, update_fn), x, update)(...)
      })(nv_array(c(1, 2, 3), dtype = "f64"), nv_array(c(10, 20), dtype = "f64"))
    }
    expect_error(push(\(old, new) old + new, f64(1, 1, 1)), "not implemented for an `update_fn` that is a function")
    expect_error(push("mul", NULL, f64(1, 1)), "needs `unique_indices = TRUE`")
    # the tangent of `x` alone needs no unique indices: it is multiplied by
    # both updates to its position
    expect_equal(push("mul", f64(1, 1, 1)), f64(1, 200, 1))
  })

  it("of prim_convert give no tangent to an integer result", {
    x <- nv_array(c(1.5, 2.5), dtype = "f64")
    tangent <- "none yet"
    jit(function(x) {
      tangent <<- pushforward(function(x) prim_convert(x, "i32"), x)(x)
      x
    })(x)
    expect_null(tangent)
  })

  it("of prim_chol count a tangent by its symmetric part, as its pullback rule does", {
    withr::local_seed(1L)
    x <- nv_array(positive_definite()(c(3L, 3L)), dtype = "f64")
    dx <- normal()(c(3L, 3L))
    for (lower in c(TRUE, FALSE)) {
      along <- jit(function(x, dx) pushforward(\(x) prim_chol(x, lower = lower), x)(dx))
      expected <- as_array(along(x, nv_array((dx + t(dx)) / 2, dtype = "f64")))
      expect_equal(as_array(along(x, nv_array(dx, dtype = "f64"))), expected)
    }
  })
})

describe("pushforward_from_pullback", {
  it("gives every elementwise primitive a pushforward rule", {
    for (prim in primitives_tagged("elementwise")) {
      expect_false(is.null(prim[["pushforward"]]), label = primitive_def(prim)$name)
    }
  })

  # `mul` with a scalar operand: the tangents of two operands add up, and that
  # of the scalar one is broadcast
  it("derives a pushforward rule that agrees with the pullback, e.g. for prim_mul", {
    withr::local_seed(1L)
    check_pushforward_rule("mul", pushforward_case(list(lhs = unif(-2, 2), rhs = unif(-2, 2)), scalar = "lhs"))
  })
})

describe("pushforward_linear", {
  # two float operands: along either alone, the other one's tangent is zeros
  it("derives a pushforward rule that agrees with the pullback, e.g. for prim_concatenate", {
    withr::local_seed(1L)
    check_pushforward_rule(
      "concatenate",
      pushforward_case(list(x = unif(-2, 2), y = unif(-2, 2)), params = list(axis = 1L))
    )
  })
})

describe("pushforward_bilinear", {
  it("derives a pushforward rule that agrees with the pullback, e.g. for prim_dot_general", {
    withr::local_seed(1L)
    check_pushforward_rule(
      "dot_general",
      pushforward_case(
        list(lhs = unif(-2, 2), rhs = unif(-2, 2)),
        shapes = list(rhs = c(3L, 4L)),
        params = list(contracting_axes = list(2L, 1L), batching_axes = list(integer(), integer()))
      )
    )
  })
})
