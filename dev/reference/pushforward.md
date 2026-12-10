# Pushforwards

Evaluate `.f` at the arguments `...` and return its pushforward: the
function that takes a tangent of the arguments – a direction to move
them in – to the corresponding tangent of the result, by forward-mode
automatic differentiation. That is the Jacobian of `.f` times the
tangent, the Jacobian-vector product.

For \\f: \mathbb{R}^n \to \mathbb{R}^m\\, whose Jacobian \\J_f(x)\\ at
\\x\\ is the \\m \times n\\ matrix of the derivatives \\\partial f_i /
\partial x_j\\, the pushforward at \\x\\ is the linear map \$\$v \mapsto
J_f(x) \\ v\$\$ from a tangent \\v \in \mathbb{R}^n\\ of the arguments
to the tangent of the result. With the \\j\\-th unit vector as \\v\\, it
gives the \\j\\-th column of the Jacobian.

- `pushforward()` returns only the pushforward.

- `value_and_pushforward()` returns both the result of `.f` and its
  pushforward.

`.f` runs once, when `pushforward()` is called. The pushforward can be
called more than once, e.g. with every unit vector to build a Jacobian
column by column.
[`jacobian()`](https://r-xla.github.io/anvl/dev/reference/jacobian.md)
pushes forward all of them at once, with
[`vectorize()`](https://r-xla.github.io/anvl/dev/reference/vectorize.md).

## Usage

``` r
pushforward(.f, ...)

value_and_pushforward(.f, ...)
```

## Arguments

- .f:

  (`function`)  
  Function to differentiate. It can return any (nested) list of arrays.

- ...:

  (any)  
  The arguments to evaluate `.f` at, matched to its formals as in a call
  of `.f`.

## Value

For `pushforward()`, the pushforward (`function`); for
`value_and_pushforward()`, `list(value = , pushforward = )`: the return
value of `.f`, and its pushforward.

The pushforward takes the tangents of the arguments as `.f` takes the
arguments, matched to its formals as in a call of `.f`. Each is
structured like its argument, with an array of the same shape and data
type for each float array of it; an R value takes the data type of its
array. An argument passed through `...` without a name gets its tangent
at the same position. An argument without a tangent is held fixed, and
`NULL` in place of an array – or of a whole part of an argument – stands
for zeros. An array that is not a float, and an R value without a data
type such as `2`, has no tangent: pass `NULL` in its place.

The pushforward returns the tangent of the value of `.f`, structured
like it. An array of the value that is not a float has no tangent, and
gets `NULL` in its place.

Like
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md),
`pushforward()` must be called inside
[`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md). The
pushforward must be called in the same function, or in a function traced
inside it, such as a branch of
[`nv_if()`](https://r-xla.github.io/anvl/dev/reference/nv_if.md).

## See also

the [Automatic
Differentiation](https://r-xla.github.io/anvl/articles/autodiff.html)
article,
[`pullback()`](https://r-xla.github.io/anvl/dev/reference/pullback.md)

## Examples

``` r
f <- function(x, y) sin(x) * y
x <- nv_array(c(0, 1), dtype = "f64")
y <- nv_array(c(2, 3), dtype = "f64")
v <- nv_array(c(1, 1), dtype = "f64")
# the derivative in the direction `v` of `x`: cos(x) * y * v
g <- jit(function(x, y, v) pushforward(f, x, y)(v))
g(x, y, v)
#> AnvlArray
#>  2.0000
#>  1.6209
#> [ CPUf64{2} ] 

# along both arguments, together with the value of `f`
h <- jit(function(x, y, v) {
  out <- value_and_pushforward(f, x, y)
  list(value = out$value, tangent = out$pushforward(v, v))
})
h(x, y, v)
#> $value
#> AnvlArray
#>  0.0000
#>  2.5244
#> [ CPUf64{2} ] 
#> 
#> $tangent
#> AnvlArray
#>  2.0000
#>  2.4624
#> [ CPUf64{2} ] 
#> 

# the product of the Hessian of a function with a vector: the pushforward
# of its gradient
grad <- function(x) gradient(function(x) sum(x * sin(x)))(x)$x
hvp <- jit(function(x, v) pushforward(grad, x)(v))
hvp(x, v)
#> AnvlArray
#>  2.0000
#>  0.2391
#> [ CPUf64{2} ] 
```
