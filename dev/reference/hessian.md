# Hessians

Return a new function that computes the Hessian of `f`, a function that
returns a single float scalar: its second derivatives with respect to
every two elements of its arguments. It is the
[`jacobian()`](https://r-xla.github.io/anvl/dev/reference/jacobian.md)
of the
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
of `f`, forward-over-reverse: the gradient in backward mode, and its
Jacobian in forward mode, vectorized over a unit tangent for every
element of the arguments. The returned function has the same signature
as `f`.

## Usage

``` r
hessian(f, wrt = NULL)
```

## Arguments

- f:

  (`function`)  
  Function to differentiate. Must return a single float scalar.

- wrt:

  (`character` \| `integer` \| `NULL`)  
  Names or positions of the arguments to differentiate with respect to,
  as for
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md):
  float arrays, or lists of them, passed as arrays with a data type. If
  `NULL` (the default), all arguments, which must all be float arrays in
  that case.

## Value

(`function`)  
Has the same formals as `f` and must be called inside
[`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md). It returns
a named `list` with an entry per argument of `f` (or per `wrt` entry),
structured like that argument, as
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
returns it, with each array of it replaced by that same `list` again:
the second derivatives of `f` with respect to the arrays `a` and `b` are
at `[[a]][[b]]`, of shape `c(shape(a), shape(b))`.

## See also

the [Automatic
Differentiation](https://r-xla.github.io/anvl/articles/autodiff.html)
article,
[`jacobian()`](https://r-xla.github.io/anvl/dev/reference/jacobian.md),
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)

## Examples

``` r
f <- function(x) sum(x^3L)
x <- nv_array(c(1, 2, 3))
# 6 * x on the diagonal
jit(hessian(f))(x)
#> $x
#> $x$x
#> AnvlArray
#>   6  0  0
#>   0 12  0
#>   0  0 18
#> [ CPUf32{3,3} ] 
#> 
#> 

# the second derivatives with respect to two arguments
g <- function(x, y) sum(x^2L * y)
jit(hessian(g))(x, nv_array(c(4, 5, 6)))
#> $x
#> $x$x
#> AnvlArray
#>   8  0  0
#>   0 10  0
#>   0  0 12
#> [ CPUf32{3,3} ] 
#> 
#> $x$y
#> AnvlArray
#>  2 0 0
#>  0 4 0
#>  0 0 6
#> [ CPUf32{3,3} ] 
#> 
#> 
#> $y
#> $y$x
#> AnvlArray
#>  2 0 0
#>  0 4 0
#>  0 0 6
#> [ CPUf32{3,3} ] 
#> 
#> $y$y
#> AnvlArray
#>  0 0 0
#>  0 0 0
#>  0 0 0
#> [ CPUf32{3,3} ] 
#> 
#> 
```
