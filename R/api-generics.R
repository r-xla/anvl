#' @include api.R
NULL

# Base R's generics on an `AnvlArray` mean what they mean in base R, so every
# method here defers to the `nv_*` function that does the work and is
# documented on its help page. Where the generic's formals are the twin's, the
# method *is* that function rather than a wrapper around it; a wrapper is only
# written where the two signatures differ (`log()`'s `base`, `trunc()`'s `...`,
# the `axis` of the `cum*()` family) or where the method has work of its own. A
# method carries its own documentation only where there is no twin (`dim()` and
# `length()`).
#
# The methods for `GraphBox` -- the traced values inside `jit()` -- are the same
# functions, registered for the second class.

# Arithmetic operators ---------------------------------------------------------

#' @rdname nv_add
#' @template params_e1_e2
#' @export
`+.AnvlArray` <- function(e1, e2) {
  # Base R's unary `+` is the identity.
  if (missing(e2)) e1 else nv_add(e1, e2)
}

#' @export
`+.GraphBox` <- `+.AnvlArray`

#' @rdname nv_sub
#' @template params_e1_e2
#' @export
`-.AnvlArray` <- function(e1, e2) {
  if (missing(e2)) nv_negate(e1) else nv_sub(e1, e2)
}

#' @export
`-.GraphBox` <- `-.AnvlArray`

#' @rdname nv_mul
#' @template params_e1_e2
#' @export
`*.AnvlArray` <- function(e1, e2) {
  nv_mul(e1, e2)
}

#' @export
`*.GraphBox` <- `*.AnvlArray`

#' @rdname nv_div
#' @template params_e1_e2
#' @export
`/.AnvlArray` <- function(e1, e2) {
  nv_div(e1, e2)
}

#' @export
`/.GraphBox` <- `/.AnvlArray`

#' @rdname nv_pow
#' @template params_e1_e2
#' @export
`^.AnvlArray` <- function(e1, e2) {
  nv_pow(e1, e2)
}

#' @export
`^.GraphBox` <- `^.AnvlArray`

#' @rdname nv_mod
#' @template params_e1_e2
#' @export
`%%.AnvlArray` <- function(e1, e2) {
  nv_mod(e1, e2)
}

#' @export
`%%.GraphBox` <- `%%.AnvlArray`

#' @rdname nv_floor_div
#' @template params_e1_e2
#' @export
`%/%.AnvlArray` <- function(e1, e2) {
  nv_floor_div(e1, e2)
}

#' @export
`%/%.GraphBox` <- `%/%.AnvlArray`

#' @rdname nv_matmul
#' @export
`%*%.AnvlArray` <- function(x, y) {
  nv_matmul(x, y)
}

#' @export
`%*%.GraphBox` <- `%*%.AnvlArray`

# Comparison operators ---------------------------------------------------------

#' @rdname nv_eq
#' @template params_e1_e2
#' @export
`==.AnvlArray` <- function(e1, e2) {
  nv_eq(e1, e2)
}

#' @export
`==.GraphBox` <- `==.AnvlArray`

#' @rdname nv_ne
#' @template params_e1_e2
#' @export
`!=.AnvlArray` <- function(e1, e2) {
  nv_ne(e1, e2)
}

#' @export
`!=.GraphBox` <- `!=.AnvlArray`

#' @rdname nv_lt
#' @template params_e1_e2
#' @export
`<.AnvlArray` <- function(e1, e2) {
  nv_lt(e1, e2)
}

#' @export
`<.GraphBox` <- `<.AnvlArray`

#' @rdname nv_le
#' @template params_e1_e2
#' @export
`<=.AnvlArray` <- function(e1, e2) {
  nv_le(e1, e2)
}

#' @export
`<=.GraphBox` <- `<=.AnvlArray`

#' @rdname nv_gt
#' @template params_e1_e2
#' @export
`>.AnvlArray` <- function(e1, e2) {
  nv_gt(e1, e2)
}

#' @export
`>.GraphBox` <- `>.AnvlArray`

#' @rdname nv_ge
#' @template params_e1_e2
#' @export
`>=.AnvlArray` <- function(e1, e2) {
  nv_ge(e1, e2)
}

#' @export
`>=.GraphBox` <- `>=.AnvlArray`

# Logical operators ------------------------------------------------------------

# Base R's `&`, `|` and `!` are logical operators, so anvl's are too: they
# require a boolean operand rather than coercing a numeric one, the same way
# `sqrt()` requires a float array instead of promoting an integer one. On a
# boolean array bitwise and logical coincide, so they delegate to the bitwise
# `nv_and()` / `nv_or()` / `nv_not()`.
# `fn` is the bitwise twin of the operator that rejected its operand. The name
# is pasted in rather than interpolated, because the hint is styled later, in
# the environment of the assertion that raises it.
bitwise_hint <- function(fn) {
  c(
    "Compare it explicitly, e.g. {.code x != 0}, or convert it with {.fn nv_convert}.",
    paste0("{.fn ", fn, "} operates on the bits of an integer array.")
  )
}

#' @rdname nv_and
#' @template params_e1_e2
#' @section The `&` operator:
#' `&` is *logical*, like in base R.
#' Unlike base R it only accepts booleans and does not auto-convert non-booleans by comparing them with 0.
#' @export
`&.AnvlArray` <- function(e1, e2) {
  nv_and(
    assert_boolean_array(e1, hint = bitwise_hint("nv_and")),
    assert_boolean_array(e2, hint = bitwise_hint("nv_and"))
  )
}

#' @export
`&.GraphBox` <- `&.AnvlArray`

#' @rdname nv_or
#' @template params_e1_e2
#' @section The `|` operator:
#' `|` is *logical*, like in base R.
#' Unlike base R it only accepts booleans and does not auto-convert non-booleans by comparing them with 0.
#' @export
`|.AnvlArray` <- function(e1, e2) {
  nv_or(
    assert_boolean_array(e1, hint = bitwise_hint("nv_or")),
    assert_boolean_array(e2, hint = bitwise_hint("nv_or"))
  )
}

#' @export
`|.GraphBox` <- `|.AnvlArray`

#' @rdname nv_not
#' @section The `!` operator:
#' `!` is *logical*, like in base R.
#' Unlike base R it only accepts booleans and does not auto-convert non-booleans by comparing them with 0.
#' @export
`!.AnvlArray` <- function(x) {
  nv_not(assert_boolean_array(x, hint = bitwise_hint("nv_not")))
}

#' @export
`!.GraphBox` <- `!.AnvlArray`

# Math generics ----------------------------------------------------------------

#' @rdname nv_abs
#' @export
abs.AnvlArray <- nv_abs

#' @export
abs.GraphBox <- abs.AnvlArray

#' @rdname nv_sign
#' @export
sign.AnvlArray <- nv_sign

#' @export
sign.GraphBox <- sign.AnvlArray

#' @rdname nv_sqrt
#' @export
sqrt.AnvlArray <- nv_sqrt

#' @export
sqrt.GraphBox <- sqrt.AnvlArray

#' @rdname nv_exp
#' @export
exp.AnvlArray <- nv_exp

#' @export
exp.GraphBox <- exp.AnvlArray

#' @rdname nv_expm1
#' @export
expm1.AnvlArray <- nv_expm1

#' @export
expm1.GraphBox <- expm1.AnvlArray

#' @rdname nv_log
#' @param base (`numeric(1)` | [`arrayish`])\cr
#'   Base of the logarithm; the natural logarithm by default.
#' @export
log.AnvlArray <- function(x, base = exp(1)) {
  if (missing(base)) {
    return(nv_log(x))
  }
  if (is_arrayish(base, convert_ok = FALSE)) {
    return(nv_log(x) / nv_log(base))
  }
  checkmate::assert_number(base, lower = 0)
  nv_log(x) / log(base)
}

#' @export
log.GraphBox <- log.AnvlArray

#' @rdname nv_log2
#' @export
log2.AnvlArray <- nv_log2

#' @export
log2.GraphBox <- log2.AnvlArray

#' @rdname nv_log10
#' @export
log10.AnvlArray <- nv_log10

#' @export
log10.GraphBox <- log10.AnvlArray

#' @rdname nv_log1p
#' @export
log1p.AnvlArray <- nv_log1p

#' @export
log1p.GraphBox <- log1p.AnvlArray

#' @rdname nv_cos
#' @export
cos.AnvlArray <- nv_cos

#' @export
cos.GraphBox <- cos.AnvlArray

#' @rdname nv_sin
#' @export
sin.AnvlArray <- nv_sin

#' @export
sin.GraphBox <- sin.AnvlArray

#' @rdname nv_tan
#' @export
tan.AnvlArray <- nv_tan

#' @export
tan.GraphBox <- tan.AnvlArray

#' @rdname nv_acos
#' @export
acos.AnvlArray <- nv_acos

#' @export
acos.GraphBox <- acos.AnvlArray

#' @rdname nv_asin
#' @export
asin.AnvlArray <- nv_asin

#' @export
asin.GraphBox <- asin.AnvlArray

#' @rdname nv_atan
#' @export
atan.AnvlArray <- nv_atan

#' @export
atan.GraphBox <- atan.AnvlArray

#' @rdname nv_cosh
#' @export
cosh.AnvlArray <- nv_cosh

#' @export
cosh.GraphBox <- cosh.AnvlArray

#' @rdname nv_sinh
#' @export
sinh.AnvlArray <- nv_sinh

#' @export
sinh.GraphBox <- sinh.AnvlArray

#' @rdname nv_tanh
#' @export
tanh.AnvlArray <- nv_tanh

#' @export
tanh.GraphBox <- tanh.AnvlArray

#' @rdname nv_acosh
#' @export
acosh.AnvlArray <- nv_acosh

#' @export
acosh.GraphBox <- acosh.AnvlArray

#' @rdname nv_asinh
#' @export
asinh.AnvlArray <- nv_asinh

#' @export
asinh.GraphBox <- asinh.AnvlArray

#' @rdname nv_atanh
#' @export
atanh.AnvlArray <- nv_atanh

#' @export
atanh.GraphBox <- atanh.AnvlArray

#' @rdname nv_sinpi
#' @method sinpi AnvlArray
#' @export
sinpi.AnvlArray <- nv_sinpi

#' @method sinpi GraphBox
#' @export
sinpi.GraphBox <- sinpi.AnvlArray

#' @rdname nv_cospi
#' @method cospi AnvlArray
#' @export
cospi.AnvlArray <- nv_cospi

#' @method cospi GraphBox
#' @export
cospi.GraphBox <- cospi.AnvlArray

#' @rdname nv_tanpi
#' @method tanpi AnvlArray
#' @export
tanpi.AnvlArray <- nv_tanpi

#' @method tanpi GraphBox
#' @export
tanpi.GraphBox <- tanpi.AnvlArray

#' @rdname nv_lgamma
#' @export
lgamma.AnvlArray <- nv_lgamma

#' @export
lgamma.GraphBox <- lgamma.AnvlArray

#' @rdname nv_digamma
#' @export
digamma.AnvlArray <- nv_digamma

#' @export
digamma.GraphBox <- digamma.AnvlArray

#' @rdname nv_psigamma
#' @section The `trigamma()` generic:
#' `trigamma(x)` is `nv_psigamma(x, 1L)`.
#' @export
trigamma.AnvlArray <- function(x) {
  nv_psigamma(x, 1L)
}

#' @export
trigamma.GraphBox <- trigamma.AnvlArray

#' @rdname nv_gamma
#' @method gamma AnvlArray
#' @export
gamma.AnvlArray <- nv_gamma

#' @method gamma GraphBox
#' @export
gamma.GraphBox <- gamma.AnvlArray

# Rounding ---------------------------------------------------------------------

#' @rdname nv_floor
#' @export
floor.AnvlArray <- nv_floor

#' @export
floor.GraphBox <- floor.AnvlArray

#' @rdname nv_ceiling
#' @export
ceiling.AnvlArray <- nv_ceiling

#' @export
ceiling.GraphBox <- ceiling.AnvlArray

#' @rdname nv_trunc
#' @param ... Not used; must be empty.
#' @export
trunc.AnvlArray <- function(x, ...) {
  rlang::check_dots_empty()
  nv_trunc(x)
}

#' @export
trunc.GraphBox <- trunc.AnvlArray

#' @rdname nv_cumsum
#' @export
cumsum.AnvlArray <- function(x) {
  nv_cumsum(x)
}

#' @export
cumsum.GraphBox <- cumsum.AnvlArray

#' @rdname nv_cumprod
#' @export
cumprod.AnvlArray <- function(x) {
  nv_cumprod(x)
}

#' @export
cumprod.GraphBox <- cumprod.AnvlArray

#' @rdname nv_cummax
#' @export
cummax.AnvlArray <- function(x) {
  nv_cummax(x)
}

#' @export
cummax.GraphBox <- cummax.AnvlArray

#' @rdname nv_cummin
#' @export
cummin.AnvlArray <- function(x) {
  nv_cummin(x)
}

#' @export
cummin.GraphBox <- cummin.AnvlArray

# Summary generics -------------------------------------------------------------

# The shared part of base R's Summary generics: every unnamed argument is data,
# so `sum(x, y)` sums both, and each one is reduced over all its axes before the
# results are combined element-wise. Named arguments are options of the
# underlying reduction, e.g. `axes = 1L` for `nv_sum()`; an unsupported one
# errors there as an unused argument.
#
# `reduce` reduces one array with those options, `r_reduce` reduces a plain R
# value in R -- so that it enters as a literal and does not materialize at a
# data type of its own -- and `combine` joins two reduced arguments.
summary_generic <- function(op, args, reduce, r_reduce, combine) {
  named <- nzchar(names(args) %||% rep("", length(args)))
  data <- args[!named]
  opts <- args[named]
  if (length(data) > 1L && length(opts) > 0L) {
    cli_abort(c(
      "{.fn {op}} cannot combine several data arguments with {.arg {names(opts)[1L]}}.",
      "i" = "Reduce the arrays one at a time, e.g. {.code {op}(x, axes = 1L)}."
    ))
  }
  parts <- lapply(data, function(z) {
    if (is_arrayish(z, convert_ok = FALSE)) reduce(z, opts) else r_reduce(z)
  })
  Reduce(combine, parts)
}

#' @rdname nv_sum
#' @templateVar fn nv_sum
#' @template params_summary_generic
#' @section The `sum()` generic:
#' `sum()` reduces over all axes and, like [base::sum()], takes several data
#' arguments: `sum(x, y)` is the sum of both arrays. `na.rm` becomes `nan_rm`.
#' Beyond base R, named arguments are passed on, so `sum(x, axes = 1L)` reduces
#' a single axis -- but only when `x` is the only data argument.
#' @export
sum.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "sum",
    list(...),
    function(z, opts) do.call(nv_sum, c(list(z), opts, list(nan_rm = na.rm))),
    function(z) sum(z, na.rm = na.rm),
    nv_add
  )
}

#' @export
sum.GraphBox <- sum.AnvlArray

#' @rdname nv_prod
#' @templateVar fn nv_prod
#' @template params_summary_generic
#' @section The `prod()` generic:
#' `prod()` reduces over all axes and, like [base::prod()], takes several data
#' arguments: `prod(x, y)` is the product of both arrays. `na.rm` becomes
#' `nan_rm`. Beyond base R, named arguments are passed on, so
#' `prod(x, axes = 1L)` reduces a single axis -- but only when `x` is the only
#' data argument.
#' @export
prod.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "prod",
    list(...),
    function(z, opts) do.call(nv_prod, c(list(z), opts, list(nan_rm = na.rm))),
    function(z) prod(z, na.rm = na.rm),
    nv_mul
  )
}

#' @export
prod.GraphBox <- prod.AnvlArray

#' @rdname nv_max
#' @templateVar fn nv_max
#' @template params_summary_generic
#' @section The `max()` generic:
#' `max()` reduces over all axes and, like [base::max()], takes several data
#' arguments: `max(x, y)` is the largest element of both arrays. `na.rm`
#' becomes `nan_rm`. Beyond base R, named arguments are passed on, so
#' `max(x, axes = 1L)` reduces a single axis -- but only when `x` is the only
#' data argument.
#' @export
max.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "max",
    list(...),
    function(z, opts) do.call(nv_max, c(list(z), opts, list(nan_rm = na.rm))),
    function(z) max(z, na.rm = na.rm),
    nv_pmax
  )
}

#' @export
max.GraphBox <- max.AnvlArray

#' @rdname nv_min
#' @templateVar fn nv_min
#' @template params_summary_generic
#' @section The `min()` generic:
#' `min()` reduces over all axes and, like [base::min()], takes several data
#' arguments: `min(x, y)` is the smallest element of both arrays. `na.rm`
#' becomes `nan_rm`. Beyond base R, named arguments are passed on, so
#' `min(x, axes = 1L)` reduces a single axis -- but only when `x` is the only
#' data argument.
#' @export
min.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "min",
    list(...),
    function(z, opts) do.call(nv_min, c(list(z), opts, list(nan_rm = na.rm))),
    function(z) min(z, na.rm = na.rm),
    nv_pmin
  )
}

#' @export
min.GraphBox <- min.AnvlArray

#' @rdname nv_range
#' @param ... ([`arrayish`])\cr
#'   Arrays to reduce, plus named arguments for [nv_min()] and
#'   [nv_max()] (e.g. `axes`), which are only accepted when there is a
#'   single array to reduce.
#' @param na.rm (`logical(1)`)\cr
#'   Forwarded to the `nan_rm` argument of [nv_min()] and
#'   [nv_max()].
#' @section The `range()` generic:
#' `range()` reduces over all axes and, like [base::range()], takes several
#' data arguments: `range(x, y)` is the range of both arrays. Beyond base R,
#' named arguments are passed on, so `range(x, axes = 1L)` reduces a single
#' axis -- but only when `x` is the only data argument.
#' @method range AnvlArray
#' @export
range.AnvlArray <- function(..., na.rm = FALSE) {
  # Not `nv_range()`: that reduces a single array, whereas the generic also
  # takes several data arguments and forwards named ones. `min()` and `max()`
  # already handle both through `summary_generic()`, so this combines them the
  # way `nv_range()` combines the two reductions.
  args <- list(...)
  stack_min_max(
    do.call(min.AnvlArray, c(args, list(na.rm = na.rm))),
    do.call(max.AnvlArray, c(args, list(na.rm = na.rm)))
  )
}

#' @method range GraphBox
#' @export
range.GraphBox <- range.AnvlArray

#' @rdname nv_any
#' @param ... ([`arrayish`])\cr
#'   The arrays to reduce, and, when there is only one, further named arguments
#'   of [nv_any()], such as `axes`.
#' @param na.rm (`logical(1)`)\cr
#'   Only used for R values among `...`, which are reduced by base R, as a
#'   boolean array has no missing values.
#' @section The `any()` generic:
#' `any()` reduces over all axes and, like [base::any()], takes several data
#' arguments: `any(x, y)` asks about both arrays. It is *logical*, so -- unlike
#' base R -- a non-boolean argument is an error rather than a comparison
#' against zero. Beyond base R, named arguments are passed on, so
#' `any(x, axes = 1L)` reduces a single axis -- but only when `x` is the only
#' data argument.
#' @export
any.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "any",
    list(...),
    function(z, opts) do.call(nv_any, c(list(assert_boolean_array(z, arg = "...")), opts)),
    function(z) any(assert_boolean_array(z, arg = "..."), na.rm = na.rm),
    nv_or
  )
}

#' @export
any.GraphBox <- any.AnvlArray

#' @rdname nv_all
#' @param ... ([`arrayish`])\cr
#'   The arrays to reduce, and, when there is only one, further named arguments
#'   of [nv_all()], such as `axes`.
#' @param na.rm (`logical(1)`)\cr
#'   Only used for R values among `...`, which are reduced by base R, as a
#'   boolean array has no missing values.
#' @section The `all()` generic:
#' `all()` reduces over all axes and, like [base::all()], takes several data
#' arguments: `all(x, y)` asks about both arrays. It is *logical*, so -- unlike
#' base R -- a non-boolean argument is an error rather than a comparison
#' against zero. Beyond base R, named arguments are passed on, so
#' `all(x, axes = 1L)` reduces a single axis -- but only when `x` is the only
#' data argument.
#' @export
all.AnvlArray <- function(..., na.rm = FALSE) {
  summary_generic(
    "all",
    list(...),
    function(z, opts) do.call(nv_all, c(list(assert_boolean_array(z, arg = "...")), opts)),
    function(z) all(assert_boolean_array(z, arg = "..."), na.rm = na.rm),
    nv_and
  )
}

#' @export
all.GraphBox <- all.AnvlArray

# Other generics ---------------------------------------------------------------

#' @rdname nv_mean
#' @param trim Currently not supported.
#' @param na.rm Forwarded to [nv_mean()]'s `nan_rm` argument.
#' @param ... No additional arguments.
#' @method mean AnvlArray
#' @export
mean.AnvlArray <- function(x, trim = 0, na.rm = FALSE, ..., axes = NULL, drop = TRUE) {
  if (!identical(trim, 0)) {
    cli_abort("{.arg trim} is not supported by {.fn mean} for anvl arrays.")
  }
  nv_mean(x, ..., axes = axes, drop = drop, nan_rm = na.rm)
}

#' @method mean GraphBox
#' @export
mean.GraphBox <- mean.AnvlArray

#' @rdname nv_is_nan
#' @method is.nan AnvlArray
#' @export
is.nan.AnvlArray <- nv_is_nan

#' @method is.nan GraphBox
#' @export
is.nan.GraphBox <- is.nan.AnvlArray

#' @rdname nv_is_infinite
#' @method is.infinite AnvlArray
#' @export
is.infinite.AnvlArray <- nv_is_infinite

#' @method is.infinite GraphBox
#' @export
is.infinite.GraphBox <- is.infinite.AnvlArray

#' @rdname nv_is_finite
#' @method is.finite AnvlArray
#' @export
is.finite.AnvlArray <- nv_is_finite

#' @method is.finite GraphBox
#' @export
is.finite.GraphBox <- is.finite.AnvlArray

#' @rdname nv_aperm
#' @section The `t()` generic:
#' `t()` requires a matrix, whereas [base::t()] also transposes a vector (into
#' a one-row matrix). Like [base::t()], it rejects a higher-rank array; use
#' `aperm()` to reverse its axes.
#' @method t AnvlArray
#' @export
t.AnvlArray <- function(x) {
  nd <- naxes(x)
  if (nd != 2L) {
    cli_abort("{.fn t} requires a 2-D array, but got a {nd}-D array.")
  }
  nv_aperm(x)
}

#' @method t GraphBox
#' @export
t.GraphBox <- t.AnvlArray

#' @rdname nv_aperm
#' @param a ([`arrayish`])\cr
#'   The array whose axes to permute.
#' @param ... No additional arguments.
#' @section The `aperm()` generic:
#' `aperm()` permutes the axes exactly as `nv_aperm()` does; like
#' [base::aperm()], `perm = NULL` reverses them.
#' @method aperm AnvlArray
#' @export
aperm.AnvlArray <- function(a, perm = NULL, ...) {
  rlang::check_dots_empty()
  nv_aperm(a, perm)
}

#' @method aperm GraphBox
#' @export
aperm.GraphBox <- aperm.AnvlArray

#' @rdname nv_rev
#' @section The `rev()` generic:
#' `rev()` reverses along every axis, which puts the elements in the same
#' order as [base::rev()] does (base R flattens the array to a vector first,
#' whereas `rev()` on an anvl array keeps the shape).
#' @method rev AnvlArray
#' @export
rev.AnvlArray <- function(x) {
  nv_rev(x)
}

#' @method rev GraphBox
#' @export
rev.GraphBox <- rev.AnvlArray

#' @rdname nv_head
#' @param ... No additional arguments.
#' @section The `head()` and `tail()` generics:
#' `head()` and `tail()` call `nv_head()` and `nv_tail()`. The `keepnums`
#' argument of `tail()` is accepted but has no effect. In base R it labels the
#' rows and columns of a matrix, and anvl arrays carry no such labels.
#' @method head AnvlArray
#' @export
head.AnvlArray <- function(x, n = 6L, ...) {
  rlang::check_dots_empty()
  nv_head(x, n)
}

#' @method head GraphBox
#' @export
head.GraphBox <- head.AnvlArray

#' @rdname nv_head
#' @param keepnums (`logical(1)`)\cr
#'   Ignored. Accepted so that calls written for [utils::tail()] still work.
#' @method tail AnvlArray
#' @export
tail.AnvlArray <- function(x, n = 6L, keepnums = TRUE, ...) {
  rlang::check_dots_empty()
  nv_tail(x, n)
}

#' @method tail GraphBox
#' @export
tail.GraphBox <- tail.AnvlArray

#' @rdname nv_concatenate
#' @section The `c()` generic:
#' `c()` concatenates scalars and 1-D arrays into a 1-D array, like
#' [base::c()] does for vectors. An array with more than one axis is an error
#' rather than being flattened the way base R does; concatenate those along an
#' explicit `axis`, or [nv_flatten()] them first.
#' @method c AnvlArray
#' @export
c.AnvlArray <- function(...) {
  args <- list(...)
  # `dim()` is the shape for an anvl array and R's own for anything else.
  ranks <- lengths(lapply(args, dim))
  if (any(ranks > 1L)) {
    cli_abort(c(
      "{.fn c} accepts only scalars and 1-D arrays.",
      "x" = "Got an array with {max(ranks)} axes.",
      "i" = "Use {.fn nv_concatenate} with an explicit {.arg axis}."
    ))
  }
  args <- lapply(args, function(x) {
    # A plain R vector has to become a 1-D R array to be arrayish at all.
    if (is.atomic(x) && is.null(dim(x)) && length(x) != 1L) array(x) else x
  })
  do.call(nv_concatenate, c(args, list(axis = 1L)))
}

#' @method c GraphBox
#' @export
c.GraphBox <- c.AnvlArray

#' @rdname nv_median
#' @param na.rm Forwarded to [nv_median()]'s `nan_rm` argument.
#' @param ... No additional arguments.
#' @method median AnvlArray
#' @export
median.AnvlArray <- function(x, na.rm = FALSE, ..., axes = NULL, drop = TRUE, method = "linear") {
  rlang::check_dots_empty()
  nv_median(x, axes = axes, drop = drop, method = method, nan_rm = na.rm)
}

#' @method median GraphBox
#' @export
median.GraphBox <- median.AnvlArray

#' @rdname nv_quantile
#' @param na.rm Forwarded to [nv_quantile()]'s `nan_rm` argument.
#' @param ... No additional arguments.
#' @section The `quantile()` generic:
#' [stats::quantile()] reduces every axis of a multi-axis array, and so does
#' `nv_quantile()` by default, so the two agree. Pass `axes` to reduce a
#' subset instead. The result is unnamed, and `probs` follows
#' `nv_quantile()`'s rules: several probabilities have to be wrapped in
#' `array()`, which the default already is.
#' @method quantile AnvlArray
#' @export
quantile.AnvlArray <- function(
  x,
  probs = array(seq(0, 1, 0.25)),
  na.rm = FALSE,
  ...,
  axes = NULL,
  drop = TRUE,
  method = "linear"
) {
  rlang::check_dots_empty()
  nv_quantile(
    x,
    probs = probs,
    axes = axes,
    drop = drop,
    method = method,
    nan_rm = na.rm
  )
}

#' @method quantile GraphBox
#' @export
quantile.GraphBox <- quantile.AnvlArray

#' @rdname nv_sort
#' @param decreasing (`logical(1)`)\cr If `TRUE`, sort in decreasing order.
#' @param ... Passed on to `nv_sort()`, e.g. `stable`.
#' @method sort AnvlArray
#' @export
sort.AnvlArray <- function(x, decreasing = FALSE, ..., axis = NULL) {
  nv_sort(x, decreasing = decreasing, ..., axis = axis)
}

#' @method sort GraphBox
#' @export
sort.GraphBox <- sort.AnvlArray

#' @rdname nv_subset
#' @method [ AnvlArray
#' @export
`[.AnvlArray` <- function(x, ...) {
  # nargs() sees trailing missing args (e.g. the last `,` in x[1:5, , ])
  # that rlang::enquos() silently drops.
  n_args <- nargs() - 1L
  rank <- naxes(x)
  quos <- rlang::enquos(...)
  if ("drop" %in% names(quos)) {
    cli_abort(c(
      "{.arg drop} is not supported when subsetting an array.",
      "i" = "An axis selected with a scalar index is always dropped; use \
             {.fn nv_unsqueeze} to add it back."
    ))
  }
  if (n_args > rank) {
    abort_too_many_subsets(n_args, shape(x))
  }
  rlang::inject(nv_subset(x, !!!quos))
}

#' @method [ GraphBox
#' @export
`[.GraphBox` <- `[.AnvlArray`

#' @rdname nv_subset_assign
#' @method [<- AnvlArray
#' @export
`[<-.AnvlArray` <- function(x, ..., value) {
  quos <- rlang::enquos(...)
  # The arguments of nv_subset_assign() that can come among the subscripts.
  assign_args <- list(update_fn = "replace", inplace = FALSE)
  passed <- intersect(names(quos), names(assign_args))
  for (nm in passed) {
    assign_args[[nm]] <- rlang::eval_tidy(quos[[nm]])
    quos[[nm]] <- NULL
  }
  n_args <- nargs() - 2L - length(passed)
  rank <- naxes(x)
  if (n_args > rank) {
    abort_too_many_subsets(n_args, shape(x))
  }
  rlang::inject(nv_subset_assign(
    x,
    !!!quos,
    value = value,
    update_fn = assign_args$update_fn,
    inplace = assign_args$inplace
  ))
}

#' @method [<- GraphBox
#' @export
`[<-.GraphBox` <- `[<-.AnvlArray`

# `crossprod()`/`tcrossprod()` only became S3 generic in R 4.4.0 (`%*%` got
# there in 4.3.0), so these methods are what sets the package's minimum R
# version: on 4.3 they register but never dispatch, and `crossprod(x)` on an
# `AnvlArray` errors from base instead.
#' @rdname nv_crossprod
#' @param ... No additional arguments.
#' @method crossprod AnvlArray
#' @export
crossprod.AnvlArray <- function(x, y = NULL, ...) {
  rlang::check_dots_empty()
  nv_crossprod(x, y)
}

#' @method crossprod GraphBox
#' @export
crossprod.GraphBox <- crossprod.AnvlArray

#' @rdname nv_tcrossprod
#' @param ... No additional arguments.
#' @method tcrossprod AnvlArray
#' @export
tcrossprod.AnvlArray <- function(x, y = NULL, ...) {
  rlang::check_dots_empty()
  nv_tcrossprod(x, y)
}

#' @method tcrossprod GraphBox
#' @export
tcrossprod.GraphBox <- tcrossprod.AnvlArray

#' @title Shape of an Array
#' @description
#' The shape of an array, i.e. its axis sizes -- the generic [base::dim()] on an
#' anvl array, and the same thing as [shape()][xlamisc::shape].
#'
#' Unlike base R, it also has a value for an array with a single axis, where
#' `dim()` on an R vector is `NULL`.
#' @param x ([`arrayish`])\cr
#'   Input array.
#' @return (`integer()`)
#' @seealso [length()][length.AnvlArray], [shape()][xlamisc::shape]
#' @examplesIf pjrt::plugins_downloaded()
#' dim(nv_matrix(1:6, nrow = 2))
#' dim(nv_array(1:3))
#' @method dim AnvlArray
#' @export
dim.AnvlArray <- function(x) {
  shape(x)
}

#' @method dim GraphBox
#' @export
dim.GraphBox <- dim.AnvlArray

#' @title Number of Elements
#' @description
#' The number of elements of an array -- the generic [base::length()] on an
#' anvl array, i.e. the product of its axis sizes.
#' @param x ([`arrayish`])\cr
#'   Input array.
#' @return (`integer(1)`)
#' @seealso [dim()][dim.AnvlArray], [nelts()][xlamisc::nelts]
#' @examplesIf pjrt::plugins_downloaded()
#' length(nv_matrix(1:6, nrow = 2))
#' @method length AnvlArray
#' @export
length.AnvlArray <- function(x) {
  prod(shape(x))
}

#' @method length GraphBox
#' @export
length.GraphBox <- length.AnvlArray

#' @rdname nv_bind
#' @param deparse.level Ignored. Kept for compatibility with [base::rbind()]
#'   and [base::cbind()].
#' @method rbind AnvlArray
#' @export
rbind.AnvlArray <- function(..., deparse.level = 1L) {
  nv_rbind(...)
}

#' @method rbind GraphBox
#' @export
rbind.GraphBox <- rbind.AnvlArray

#' @rdname nv_bind
#' @method cbind AnvlArray
#' @export
cbind.AnvlArray <- function(..., deparse.level = 1L) {
  nv_cbind(...)
}

#' @method cbind GraphBox
#' @export
cbind.GraphBox <- cbind.AnvlArray

#' @rdname nv_solve
#' @param ... No additional arguments.
#' @method solve AnvlArray
#' @export
solve.AnvlArray <- function(a, b, ...) {
  if (missing(b)) nv_inv(a, ...) else nv_solve(a, b, ...)
}

#' @method solve GraphBox
#' @export
solve.GraphBox <- solve.AnvlArray

#' @rdname nv_qr
#' @param ... No additional arguments.
#' @method qr AnvlArray
#' @export
qr.AnvlArray <- function(x, ...) {
  nv_qr(x, ...)
}

#' @method qr GraphBox
#' @export
qr.GraphBox <- qr.AnvlArray

#' @rdname nv_chol
#' @param lower (`logical(1)`)\cr If `TRUE`, return the lower-triangular factor.
#' @param ... No additional arguments.
#' @method chol AnvlArray
#' @export
chol.AnvlArray <- function(x, ..., lower = FALSE) {
  nv_chol(x, lower = lower, ...)
}

#' @method chol GraphBox
#' @export
chol.GraphBox <- chol.AnvlArray

#' @rdname nv_determinant
#' @param logarithm (`logical(1)`)\cr If `TRUE` (default), return the log
#'   of the absolute determinant.
#' @param ... No additional arguments.
#' @method determinant AnvlArray
#' @export
determinant.AnvlArray <- function(x, logarithm = TRUE, ...) {
  nv_determinant(x, logarithm = logarithm, ...)
}

#' @method determinant GraphBox
#' @export
determinant.GraphBox <- determinant.AnvlArray
