# First or Last Elements

`nv_head()` keeps the first `n` elements of an array along its first
axis, and `nv_tail()` keeps the last `n`. With one value of `n` per
axis, they shorten the other axes too. You can also use
[`head()`](https://rdrr.io/r/utils/head.html) and
[`tail()`](https://rdrr.io/r/utils/head.html).

## Usage

``` r
nv_head(x, n = 6L)

nv_tail(x, n = 6L)

# S3 method for class 'AnvlArray'
head(x, n = 6L, ...)

# S3 method for class 'AnvlArray'
tail(x, n = 6L, keepnums = TRUE, ...)
```

## Arguments

- x:

  ([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
  One input. Can be any data type. An R value materializes at its
  [default data
  type](https://r-xla.github.io/anvl/dev/reference/default_dtypes.md).

- n:

  ([`integer()`](https://rdrr.io/r/base/integer.html))  
  How many elements to keep along each axis, as in
  [`utils::head()`](https://rdrr.io/r/utils/head.html). The first value
  applies to axis 1, the second to axis 2, and so on. Axes without a
  value, and axes whose value is `NA`, are kept whole. A negative value
  keeps all but that many elements, from the other end. A value larger
  than the size of its axis keeps the whole axis. So `Inf` keeps the
  whole axis too, and `-Inf` keeps none of it.

  The values determine the shape of the result, so they must be known
  when a function is compiled. Under
  [`jit()`](https://r-xla.github.io/anvl/dev/reference/jit.md), pass `n`
  as a static argument.

- ...:

  No additional arguments.

- keepnums:

  (`logical(1)`)  
  Ignored. Accepted so that calls written for
  [`utils::tail()`](https://rdrr.io/r/utils/head.html) still work.

## Value

([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
Has `x`'s data type and the same number of axes. An axis keeps its place
even when only one element remains on it, and it can be left with none.
A scalar has no axis to shorten, so it is returned unchanged.

## The [`head()`](https://rdrr.io/r/utils/head.html) and [`tail()`](https://rdrr.io/r/utils/head.html) generics

[`head()`](https://rdrr.io/r/utils/head.html) and
[`tail()`](https://rdrr.io/r/utils/head.html) call `nv_head()` and
`nv_tail()`. The `keepnums` argument of
[`tail()`](https://rdrr.io/r/utils/head.html) is accepted but has no
effect. In base R it labels the rows and columns of a matrix, and anvl
arrays carry no such labels.

## See also

[`nv_static_slice()`](https://r-xla.github.io/anvl/dev/reference/nv_static_slice.md),
which both functions call, and
[`nv_subset()`](https://r-xla.github.io/anvl/dev/reference/nv_subset.md).

## Examples

``` r
x <- nv_array(1:10)
nv_head(x, 3)
#> AnvlArray
#>  1
#>  2
#>  3
#> [ CPUi32{3} ] 
nv_tail(x, 3)
#> AnvlArray
#>   8
#>   9
#>  10
#> [ CPUi32{3} ] 

# a negative `n` drops elements from the other end
nv_head(x, -8)
#> AnvlArray
#>  1
#>  2
#> [ CPUi32{2} ] 

# one value per axis, with `NA` keeping an axis whole
m <- nv_matrix(1:12, nrow = 3)
nv_head(m, 2)
#> AnvlArray
#>   1  4  7 10
#>   2  5  8 11
#> [ CPUi32{2,4} ] 
nv_tail(m, c(NA, 2))
#> AnvlArray
#>   7 10
#>   8 11
#>   9 12
#> [ CPUi32{3,2} ] 

# under `jit()`, `n` is static
f <- jit(function(x, n) nv_head(x, n), static = "n")
f(x, n = 4)
#> AnvlArray
#>  1
#>  2
#>  3
#>  4
#> [ CPUi32{4} ] 
```
