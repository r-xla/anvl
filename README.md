
<!-- README.md is generated from README.Rmd. Please edit that file -->

# anvl <img src="man/figures/logo.png" align="right" width = "120" />

Package website: [release](https://r-xla.github.io/anvl/) \|
[dev](https://r-xla.github.io/anvl/dev/)

<!-- badges: start -->

![R-CMD-check](https://github.com/r-xla/anvl/actions/workflows/R-CMD-check.yaml/badge.svg)
[![CRAN
status](https://www.r-pkg.org/badges/version/anvl)](https://CRAN.R-project.org/package=anvl)
[![codecov](https://codecov.io/gh/r-xla/anvl/branch/main/graph/badge.svg)](https://codecov.io/gh/r-xla/anvl)
[![r-universe](https://r-xla.r-universe.dev/badges/anvl)](https://r-xla.r-universe.dev/anvl)
![CUDA 13.3](https://img.shields.io/badge/CUDA-13.3-green.svg)
<!-- badges: end -->

Accelerated array computing and code transformations for R, allowing you
to run numerical programs at the speed of light. The package supports
just-in-time (JIT) compilation for very fast execution and automatic
differentiation in reverse and forward mode. Programs can run on CPU and
NVIDIA GPU.

## Installation

``` r
install.packages("anvl", repos = c("https://r-xla.r-universe.dev", getOption("repos")))
```

Afterwards, install the additional dependencies:

``` r
anvl::install_anvl()
```

See the [installation
guide](https://r-xla.github.io/anvl/articles/installation.html) for more
details, including prebuilt Docker images.

## Why anvl

{anvl} makes numerical R code run fast on CPUs and GPUs, and computes
gradients of your functions automatically. It aspires to be for R what
JAX is for Python.

There are three core ideas:

- **Compilation.** {anvl} converts R functions into an optimized program
  via XLA – the same compiler that powers JAX and TensorFlow. Due to the
  compilation step, resulting programs can be faster compared to
  implementing them in [{torch}](https://torch.mlverse.org).
- **Function transformation.** Programmatically derive new functions
  from existing ones:
  - *Reverse-mode AD* via
    [`pullback()`](https://r-xla.github.io/anvl/reference/pullback.html),
    [`gradient()`](https://r-xla.github.io/anvl/reference/gradient.html)
    and
    [`jacobian(f, mode = "reverse")`](https://r-xla.github.io/anvl/reference/jacobian.html).
  - *Forward-mode AD* via
    [`pushforward()`](https://r-xla.github.io/anvl/reference/pushforward.html)
    and
    [`jacobian(f, mode = "forward")`](https://r-xla.github.io/anvl/reference/jacobian.html).
  - *Higher-order AD* via
    [`hessian()`](https://r-xla.github.io/anvl/reference/hessian.html).
  - *Vectorized map* via
    [`vectorize()`](https://r-xla.github.io/anvl/reference/vectorize.html).
- **Hardware portability.** The same code runs on CPU or GPU.

Moreover, the package is designed to be extensible. As the package is
written in R, new primitives and transformations can be added without
needing a lower-level language.

## Usage

We define an R function operating on `AnvlArray`s, which is the primary
data type of {anvl}. It can be executed in either *eager* mode (each
operation is performed immediately) or *jit* mode (the whole function is
compiled into a single executable via `jit()`).

``` r
library(anvl)
f <- function(a, b, x) {
  nv_mul(a, x) + b
}

a <- nv_scalar(1)
b <- nv_scalar(2)
x <- nv_scalar(3)

# Eager mode
f(a, b, x)
#> AnvlArray
#>  5
#> [ CPUf32{} ]

# JIT mode
f_jit <- jit(f)
f_jit(a, b, x)
#> AnvlArray
#>  5
#> [ CPUf32{} ]
```

Through function transformation, we can also obtain the gradient of the
above function.

``` r
g_jit <- jit(gradient(f, wrt = c("a", "b")))
g_jit(a, b, x)
#> $a
#> AnvlArray
#>  3
#> [ CPUf32{} ] 
#> 
#> $b
#> AnvlArray
#>  1
#> [ CPUf32{} ]
```

Forward mode computes the derivative in one direction instead:
`pushforward(f)` evaluates `f` at its arguments and returns its
pushforward there, a function that takes a tangent of the arguments to
the tangent of the result. Here, it is the derivative of `f` with
respect to `a`:

``` r
d_jit <- jit(function(a, b, x) pushforward(f, wrt = "a")(a, b, x)(1))
d_jit(a, b, x)
#> AnvlArray
#>  3
#> [ CPUf32{} ]
```

By default, floats use `f32` precision in {anvl} because of its speed
advantage on GPUs. Changing this default to double precision is possible
via the `anvl.default_dtypes` option:

``` r
with_default_dtypes(c(float = "f64"), {
  nv_add(pi, 1)
})
#> AnvlArray
#>  4.1416
#> [ CPUf64{} ]
```

To learn more, see the [get
started](https://r-xla.github.io/anvl/articles/anvl.html) article. If
you want to use {anvl} in your package, see the [depending on
anvl](https://r-xla.github.io/anvl/articles/depending-on-anvl.html)
article.

## Platform Support

| OS      | Architecture | CPU | CUDA |
|:--------|:-------------|:---:|:----:|
| Linux   | x86_64       |  ✓  |  ✓   |
| Linux   | arm64        |  ✓  |  ✓   |
| Windows | x86_64       |  ✓  | WSL2 |
| Windows | arm64        |  ✗  |  ✗   |
| macOS   | x86_64       |  ✓  |  ✗   |
| macOS   | arm64        |  ✓  |  ✗   |

✓ supported  ·  WSL2: via the Windows Subsystem for Linux  ·  ✗ not
supported

## anvl in the Wild

Projects that build on {anvl}:

<table>
<tr>
<td align="center" width="140">
<a href="https://github.com/belian-earth/garry"><img src="man/figures/logo-garry.png" alt="garry logo" height="100" /></a>
</td>
<td>
<a href="https://github.com/belian-earth/garry"><b>garry</b></a> is a
lazy, spatial-aware raster engine that JIT-compiles its numeric kernels
with {anvl}.
</td>
</tr>
<tr>
<td align="center" width="140">
<a href="https://www.apollochoicemodelling.com"><img src="man/figures/logo-apollo.png" alt="Apollo logo" width="110" /></a>
</td>
<td>
<a href="https://www.apollochoicemodelling.com"><b>Apollo</b></a> is a
flexible package for the estimation and application of choice models.
</td>
</tr>
</table>

## Acknowledgments

- This work is supported by [MaRDI](https://www.mardi4nfdi.de).
- The design of this package is inspired by
  [JAX](https://github.com/jax-ml/jax).
- For JIT compilation, we build on the [OpenXLA](https://openxla.org/)
  project.
- Some of the compiler binaries are downloaded from
  [zml](https://github.com/zml/pjrt-artifacts/).
