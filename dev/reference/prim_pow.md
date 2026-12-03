# Primitive Power

Raises `x` to the power of `y` element-wise.

## Usage

``` r
prim_pow(x, y)
```

## Arguments

- x, y:

  ([`arrayish`](https://r-xla.github.io/anvl/dev/reference/arrayish.md))  
  Two inputs of the same data type and shape, except that a scalar is
  broadcast to the shape of the other. Can be any numeric data type. R
  values take the other operand's data type when it is in their [data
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
[`hlo_power()`](https://r-xla.github.io/stablehlo/reference/hlo_power.html),
specified under [power](https://openxla.org/stablehlo/spec#power).

## See also

[`nv_pow()`](https://r-xla.github.io/anvl/dev/reference/nv_pow.md), `^`

## Examples

``` r
# two R values: both take an R double's default data type
prim_pow(2, 3)
#> AnvlArray
#>  8
#> [ CPUf32{} ] 

# the R value is built at the array's data type instead
prim_pow(2, nv_scalar(3, "f64"))
#> AnvlArray
#>  8
#> [ CPUf64{} ] 
```
