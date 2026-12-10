# Jacobians

Return a new function that computes the Jacobian of `f`: the derivative
of every element of its value with respect to every element of its
arguments. `f` can return an array or a (nested) list of arrays. The
returned function has the same signature as `f`.

`mode` says how the Jacobian is computed. `"backward"` pulls back a unit
cotangent for every element of the value (see
[`pullback()`](https://r-xla.github.io/anvl/dev/reference/pullback.md)),
and `"forward"` pushes forward a unit tangent for every element of the
arguments in `wrt` (see
[`pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)),
all of them at once with
[`vectorize()`](https://r-xla.github.io/anvl/dev/reference/vectorize.md).
So `"backward"` is the cheaper one for a value with fewer elements than
the arguments, and `"forward"` for one with more.

## Usage

``` r
jacobian(f, wrt = NULL, mode = "backward")
```

## Arguments

- f:

  (`function`)  
  Function to differentiate. It can return any (nested) list of arrays.

- wrt:

  (`character` \| `integer` \| `NULL`)  
  Names or positions of the arguments to differentiate with respect to,
  as for
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md):
  float arrays, or lists of them, passed as arrays with a data type. If
  `NULL` (the default), all arguments, which must all be float arrays in
  that case.

- mode:

  (`character(1)`)  
  `"backward"` (the default) or `"forward"`: how to compute the
  Jacobian, see Description.

## Value

(`function`)  
Has the same formals as `f` and must be called inside
[`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md). It returns
the value of `f` with each of its float arrays `y` replaced by the
derivatives of `y`: a named `list` with an entry per argument of `f` (or
per `wrt` entry), structured like that argument, as
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
returns it. In place of each array `a` of the argument, it holds the
derivative of `y` with respect to `a`, of shape `c(shape(y), shape(a))`
and the data type of `y`: its element at `[i, j]` is the derivative of
`y[i]` with respect to `a[j]`, for `i` and `j` indices into the axes of
`y` and `a`. An array of the value that is not a float has no
derivative, and gets `NULL`.

## See also

the [Automatic
Differentiation](https://r-xla.github.io/anvl/articles/autodiff.html)
article,
[`hessian()`](https://r-xla.github.io/anvl/dev/reference/hessian.md),
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md),
[`pullback()`](https://r-xla.github.io/anvl/dev/reference/pullback.md),
[`pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)

## Examples

``` r
f <- function(x) x^2L
x <- nv_array(c(1, 2, 3))
# 2 * x on the diagonal
jit(jacobian(f))(x)
#> $x
#> AnvlArray
#>  2 0 0
#>  0 4 0
#>  0 0 6
#> [ CPUf32{3,3} ] 
#> 
jit(jacobian(f, mode = "forward"))(x)
#> $x
#> AnvlArray
#>  2 0 0
#>  0 4 0
#>  0 0 6
#> [ CPUf32{3,3} ] 
#> 

# a block for each argument
g <- function(x, y) x * sum(y)
jit(jacobian(g))(x, nv_array(c(1, 2)))
#> $x
#> AnvlArray
#>  3 0 0
#>  0 3 0
#>  0 0 3
#> [ CPUf32{3,3} ] 
#> 
#> $y
#> AnvlArray
#>  1 1
#>  2 2
#>  3 3
#> [ CPUf32{3,2} ] 
#> 

# a value with several parts, each with its derivatives
h <- function(x) list(square = x^2L, total = sum(x))
jit(jacobian(h))(x)
#> $square
#> $square$x
#> AnvlArray
#>  2 0 0
#>  0 4 0
#>  0 0 6
#> [ CPUf32{3,3} ] 
#> 
#> 
#> $total
#> $total$x
#> AnvlArray
#>  1
#>  1
#>  1
#> [ CPUf32{3} ] 
#> 
#> 
```
