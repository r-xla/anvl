# Pullbacks

Return a new function that evaluates `f` at its arguments and returns
its pullback there: the function that takes a cotangent of the result
and returns the corresponding cotangents of the arguments, by
reverse-mode automatic differentiation. That is the cotangent times the
Jacobian of `f`, the vector-Jacobian product.

For \\f: \mathbb{R}^n \to \mathbb{R}^m\\, whose Jacobian \\J_f(x)\\ at
\\x\\ is the \\m \times n\\ matrix of the derivatives \\\partial f_i /
\partial x_j\\, the pullback at \\x\\ is the linear map \$\$w \mapsto
J_f(x)^\top w\$\$ from a cotangent \\w \in \mathbb{R}^m\\ of the result
to the gradient of the weighted sum \\\sum_i w_i f_i(x)\\: so
`pullback(f)(x)(w)` computes \\J_f(x)^\top w\\. With the \\i\\-th unit
vector as \\w\\, it gives the \\i\\-th row of the Jacobian.
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
is the pullback of a function with a scalar result applied to 1:
`gradient(f)(x)` is `pullback(f)(x)(1)`.

- `pullback()` returns a function that returns only the pullback.

- `value_and_pullback()` returns a function that returns both the result
  of `f` and its pullback.

`f` runs once per call of the function `pullback()` returns. The
pullback can be called more than once, e.g. with every unit vector to
build a Jacobian row by row.
[`jacobian()`](https://r-xla.github.io/anvl/dev/reference/jacobian.md)
pulls back all of them at once, with
[`vectorize()`](https://r-xla.github.io/anvl/dev/reference/vectorize.md).

## Usage

``` r
pullback(f, wrt = NULL)

value_and_pullback(f, wrt = NULL)
```

## Arguments

- f:

  (`function`)  
  Function to differentiate. It can return any (nested) list of arrays.

- wrt:

  (`character` \| `integer` \| `NULL`)  
  Names or positions of the arguments to compute the cotangents of, as
  in
  [`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md):
  at call time, each of them must be a float array with a data type, or
  a list of such. If `NULL` (the default), the cotangent of every float
  array among the arguments is computed, and the other arguments are
  held fixed.

## Value

(`function`)  
Has the same formals as `f` and must be called inside
[`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md): it
evaluates `f` at its arguments. For `pullback()`, it returns the
pullback (`function`); for `value_and_pullback()`,
`list(value = , pullback = )`: the return value of `f`, and its
pullback.

The pullback takes one argument, `cotangent`, structured like the value
of `f`, with an array of the same shape and data type for each float
array of it; an R value takes the data type of its array. `NULL` in
place of an array – or of a whole part of the value – stands for zeros.
An array of the value that is not a float has no cotangent, and gets
`NULL`.

The pullback returns a named `list` with the cotangent of each argument
(or of each argument in `wrt`), structured like that argument, as
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md)
does. An argument `f` takes through its `...` keeps the name it was
passed under: name it in the call to read its cotangent by name. With
`wrt = NULL`, an argument that is not a float array – an integer or
boolean array, an R value such as `3`, a random state – is held fixed,
and gets `NULL` in place of a cotangent, as does each such part of a
list.

The pullback must be called in the function it was made in, or in a
function traced inside it, such as a branch of
[`nv_if()`](https://r-xla.github.io/anvl/dev/reference/nv_if.md).

## See also

the [Automatic
Differentiation](https://r-xla.github.io/anvl/articles/autodiff.html)
article,
[`gradient()`](https://r-xla.github.io/anvl/dev/reference/gradient.md),
[`pushforward()`](https://r-xla.github.io/anvl/dev/reference/pushforward.md)

## Examples

``` r
f <- function(x, y) x * y
x <- nv_array(c(1, 2, 3))
y <- nv_array(c(4, 5, 6))
# cotangent * y and cotangent * x
g <- jit(function(x, y, ct) pullback(f)(x, y)(ct))
g(x, y, nv_array(c(1, 0, 1)))
#> $x
#> AnvlArray
#>  4
#>  0
#>  6
#> [ CPUf32{3} ] 
#> 
#> $y
#> AnvlArray
#>  1
#>  0
#>  3
#> [ CPUf32{3} ] 
#> 

# only the cotangent of `x`, together with the value of `f`
h <- jit(function(x, y, ct) {
  out <- value_and_pullback(f, wrt = "x")(x, y)
  list(value = out$value, x = out$pullback(ct)$x)
})
h(x, y, nv_array(c(1, 0, 1)))
#> $value
#> AnvlArray
#>   4
#>  10
#>  18
#> [ CPUf32{3} ] 
#> 
#> $x
#> AnvlArray
#>  4
#>  0
#>  6
#> [ CPUf32{3} ] 
#> 

# a result with several parts: `NULL` is the cotangent of one that does not
# matter
stats <- function(x) list(total = sum(x), squares = x^2L)
dtotal <- jit(function(x) pullback(stats)(x)(list(total = 1, squares = NULL)))
dtotal(x)
#> $x
#> AnvlArray
#>  1
#>  1
#>  1
#> [ CPUf32{3} ] 
#> 
```
