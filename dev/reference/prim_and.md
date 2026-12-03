# Primitive Bitwise And

Element-wise bitwise AND – a logical AND on a boolean input, and a
bit-by-bit one on an integer.

## Usage

``` r
prim_and(lhs, rhs)
```

## Arguments

- lhs, rhs:

  ([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
  Two inputs of the same data type and shape, except that a scalar is
  broadcast to the shape of the other. Can be any integerish data type.
  R values take the other operand's data type when it is in their [data
  type
  category](https://r-xla.github.io/anvl/dev/reference/dtype_categories.md),
  and their [default data
  type](https://r-xla.github.io/anvl/dev/reference/default_dtypes.md)
  when neither operand has one. An R value outside the other operand's
  category is an error, as are two R values of different storage types.

## Value

([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
Has the inputs' broadcast shape and data type.

## Implemented Rules

- `stablehlo`

- `quickr`

- `pullback`

- `pushforward`

- `vectorize`

## StableHLO

Lowers to
[`hlo_and()`](https://r-xla.github.io/stablehlo/reference/hlo_and.html),
specified under [and](https://openxla.org/stablehlo/spec#and).

## See also

[`nv_and()`](https://r-xla.github.io/anvl/dev/reference/nv_and.md), `&`

## Examples

``` r
# two R values: both take an R integer's default data type
prim_and(12L, 10L)
#> AnvlArray
#>  8
#> [ CPUi32{} ] 

# the R value is built at the array's data type instead
prim_and(12L, nv_scalar(10L, "i64"))
#> AnvlArray
#>  8
#> [ CPUi64{} ] 
```
