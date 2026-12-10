# Primitive Dot General

General dot product of two arrays, supporting contraction over arbitrary
axes and batching.

## Usage

``` r
prim_dot_general(
  lhs,
  rhs,
  contracting_axes,
  batching_axes,
  precision = "highest"
)
```

## Arguments

- lhs, rhs:

  ([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
  Two inputs of the same data type whose shapes are constrained by
  `contracting_axes` and `batching_axes` rather than having to match.
  Can be any data type. R values take the other operand's data type when
  it is in their [data type
  category](https://r-xla.github.io/anvl/dev/reference/dtype_categories.md),
  and their [default data
  type](https://r-xla.github.io/anvl/dev/reference/default_dtypes.md)
  when neither operand has one. An R value outside the other operand's
  category is an error, as are two R values of different storage types.

- contracting_axes:

  (`list(integer(), integer())`)  
  A list of two integer vectors specifying which axes of `lhs` and `rhs`
  to contract over. The contracted axes must have matching sizes.

- batching_axes:

  (`list(integer(), integer())`)  
  A list of two integer vectors specifying which axes of `lhs` and `rhs`
  are batch axes. These must have matching sizes.

- precision:

  (`character(1)`)  
  Controls the trade-off between speed and numerical accuracy of the
  operation. One of `"highest"` (default), `"high"` or `"default"`. Only
  the StableHLO backend honors this; it is ignored by the quickr
  backend.

## Value

([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
Has the data type the operands agreed on. The output shape is the
remaining (non-contracted, non-batched) axes of `lhs`, then those of
`rhs`, each in ascending order, and last the batch axes, in the order
`batching_axes` names them.

## Implemented Rules

- `stablehlo`

- `quickr`

- `pullback`

- `pushforward`

- `vectorize`

## StableHLO

Lowers to
[`hlo_dot_general()`](https://r-xla.github.io/stablehlo/reference/hlo_dot_general.html),
specified under
[dot_general](https://openxla.org/stablehlo/spec#dot_general). StableHLO
puts the batch dimensions first in its result; anvl's result has them
last, which is the same array once the lowering reverses every axis.

## See also

[`nv_matmul()`](https://r-xla.github.io/anvl/dev/reference/nv_matmul.md),
`%*%`

## Examples

``` r
# contracting a 2x3 with a 3x2 gives a 2x2 at the operands' data type
x <- nv_matrix(1:6, nrow = 2)
y <- nv_matrix(1:6, nrow = 3)
prim_dot_general(x, y,
  contracting_axes = list(2L, 1L),
  batching_axes = list(integer(0), integer(0))
)
#> AnvlArray
#>  22 49
#>  28 64
#> [ CPUi32{2,2} ] 
# two such products at once: the batch axis trails, in the result as well
x <- nv_array(1:12, shape = c(2, 3, 2))
y <- nv_array(1:12, shape = c(3, 2, 2))
prim_dot_general(x, y,
  contracting_axes = list(2L, 1L),
  batching_axes = list(3L, 3L)
)
#> AnvlArray
#> (1,.,.) =
#>   22 220
#>   49 301
#> 
#> (2,.,.) =
#>   28 244
#>   64 334
#> [ CPUi32{2,2,2} ] 
```
