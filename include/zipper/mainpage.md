# Zipper {#mainpage}

**Zipper** is a C++26 header-only tensor processing library inspired by
[Eigen](https://eigen.tuxfamily.org/) and
[std::mdspan](https://en.cppreference.com/w/cpp/container/mdspan).
It provides lightweight, clean syntax for linear algebra and tensor algebra
using expression templates and CRTP (Curiously Recurring Template Pattern).

## Quick Start

### Creating Vectors and Matrices

Just like Eigen, you can specify types of tensors with the type and dimensions.
These can be compile-time (static) sizes or runtime (dynamic) sizes.

```cpp
#include <zipper/Vector.hpp>
#include <zipper/Matrix.hpp>
#include <zipper/Form.hpp>

using namespace zipper;

// Static-sized types (dimensions known at compile time)
Vector<double, 3> v({1.0, 2.0, 3.0});
Matrix<double, 3, 3> A({{1, 0, 0}, {0, 2, 0}, {0, 0, 3}});
Form<double, 3> f({1.0, 2.0, 3.0});

// Dynamic-sized types (dimensions chosen at runtime)
Vector<double, dynamic_extent> w(100);
Matrix<double, dynamic_extent, dynamic_extent> B(4, 4);
```

Higher order tensors like the `Tensor` class itself can be declared by just
having more template parameters:

```cpp
#include <zipper/Tensor.hpp>

using namespace zipper;

// Static-sized types (dimensions known at compile time)
Tensor<double, 3> T1({1.0, 2.0, 3.0});
Tensor<double, 3, 3> T2({{1, 0, 0}, {0, 2, 0}, {0, 0, 3}});
Tensor<double, 3, 3, 3> T3(
  {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}},
  {{1, 1, 0}, {0, 2, 1}, {4, 0, 3}},
  {{1, 2, 0}, {0, 2, 2}, {5, 0, 3}}
);
```

### Arithmetic

Just like you'd expect from a linear algebra library we can do simple linear
algebraic operations with standard operator overloads:

```cpp
// Coefficient-wise operations
auto sum = v + w;
auto scaled = 2.0 * v;

// Matrix-vector product
Vector<double, 3> y = A * v;

// Dot product
double d = v.dot(w);

// Form-vector contraction (produces scalar)
double s = f * v;   // inner product

// Vector-form product (produces matrix)
Matrix<double, 3, 3> outer = v * f;   // outer product
```

`0`-dimensional tensors (like the result of an inner product are implicitly
castable as scalars.

### Solving Linear Systems

zipper also supports a few higher order tools like linear solvers and views.

```cpp
#include <zipper/utils/solver/conjugate_gradient.hpp>
#include <zipper/utils/decomposition/qr.hpp>
#include <zipper/utils/inverse.hpp>

using namespace zipper::utils;

// Conjugate Gradient (for symmetric positive definite A)
auto result = solver::conjugate_gradient(A, b);
if (result) {
    Vector<double, 3> x = result->x;
    double residual = result->residual_norm;
    int iters = result->iterations;
}

// QR solve (for square or overdetermined systems)
auto qr_result = decomposition::qr_solve(A, b);

// Matrix inverse
auto Ainv = inverse(A);
```

Triangular solves select forward or back substitution from the input's
compile-time structure. `zipper::concepts::Triangular<T>` identifies a lower or
upper triangle. `zipper::triangular_traits_t<T>` exposes `orientation` and
`diagonal` (stored, unit, or zero) alongside `mode`. Plain dense matrices and off-diagonal
views are unclassified by the concept. Strictly triangular inputs return a
singularity error if used as the coefficient matrix of a solve.

For example, one Gauss–Seidel sweep for `A * x = b` uses the strict opposite
triangle to form the right-hand side. A shifted system `A - I` can stay lazy:

```cpp
#include <zipper/Matrix.hpp>
#include <zipper/expression/nullary/Identity.hpp>
#include <zipper/utils/solver/solve.hpp>

using namespace zipper;
using zipper::utils::solver::triangular_solve;

const Matrix<double, 2, 2> A{{4.0, 2.0}, {3.0, 5.0}};
const Vector<double, 2> b{8.0, 9.0}, x_old{1.0, 2.0};
const MatrixBase I = expression::nullary::Identity<double, 2, 2>{};

auto forward = triangular_solve(lower(A), b - strictly_upper(A) * x_old);

auto shifted = A - I;
auto shifted_forward = triangular_solve(
    lower(shifted), b - strictly_upper(shifted) * x_old);

// The generic solve entry point selects triangular_solve for this input.
auto backward = solve(upper(shifted), b - strictly_lower(shifted) * x_old);
```

Each call returns `std::expected<Vector<...>, SolverError>`. Check the result
before using it as the next iterate. The member form `lower(A).solve(rhs)`
uses the same substitution implementation as `zipper::solve`. Substitution
uses the common scalar type of the matrix and right-hand side, promoting an
integral common type to `double`. An exactly zero pivot signals breakdown;
the solver does not estimate numerical rank or conditioning.

The same sweep works with CSR or CSC matrices and their spans. When the input
has compressed traversal, triangular substitution and whole-vector matvec
evaluation traverse stored entries in row order for CSR or column order for
CSC. With dense vectors, each sweep takes O(n + nnz) work without materializing
a dense matrix. Sums, differences, negation and same-type floating-point
scaling preserve this traversal, including `b - omega * (strictly_upper(A) * x_old)`.
A lazy `A - I` keeps compressed traversal: a missing stored
diagonal contributes `-1`, a unit view supplies `1` and a strict view excludes
the diagonal. Individual coefficient queries and matrix expressions without
compressed traversal use the general coefficient-based evaluation path;
their cost depends on the expression and storage layout.

## Architecture

Zipper is built on a layered architecture:

| Layer | Purpose |
| ------- | --------- |
| @ref user_types "User-Facing Types" | `Matrix`, `Vector`, `Form`, `Tensor` -- owning types with semantic operations |
| **ZipperBase / ArrayBase** | CRTP bases providing common interface (assign, arithmetic) |
| @ref expressions "Expression System" | Lazy expression templates evaluated on assignment |
| @ref storage "Storage" | Dense (`StlStorage`) and sparse (`SparseCoordinate`) backends |
| @ref concepts "Concepts" | Compile-time constraints (`concepts::Matrix`, `concepts::Vector`, etc.) |

### Expression Templates

All arithmetic operations build lazy expression trees that are evaluated only
when assigned to an owning type. Expressions are organized as:

- @ref expressions_nullary "Nullary" -- leaf nodes: MDArray, Identity, Unit, Constant
- @ref expressions_unary "Unary" -- single child: Transpose, Slice, TriangularView
- @ref expressions_binary "Binary" -- two children: arithmetic, MatrixProduct
- @ref expressions_reductions "Reductions" -- collapse dimensions: Determinant, Trace

### Zero-Aware Sparsity Protocol

The @ref sparsity "sparsity protocol" enables expressions to declare which
elements are structurally zero. Operations like `MatrixProduct` and
`MatrixVectorProduct` use this information to skip zero contributions,
providing significant speedups for triangular and structured computations.

Participating expressions:

- `TriangularView` -- contiguous ranges from triangular structure
- `Identity` -- single-index ranges (one nonzero per row/column)
- `Unit` -- single-index range (one nonzero element)
- `ZeroAwareOperation` -- propagates ranges through addition/subtraction

## Modules

| Module | Description |
| -------- | ------------- |
| @ref user_types | Matrix, Vector, Form, Array, Tensor |
| @ref expressions | Expression template hierarchy |
| @ref sparsity | Nonzero tracking and zero-aware operations |
| @ref solvers | Iterative solvers (CG, GMRES, BiCGSTAB, Gauss-Seidel, triangular) |
| @ref decompositions | QR decomposition, matrix inverse |
| @ref storage | Dense and sparse storage backends |
| @ref concepts | C++ concept definitions |

## Choosing a Solver

| Problem type | Recommended solver |
| -------------- | -------------------- |
| Triangular system | `triangular_solve` (dense O(n²), CSR/CSC O(n + nnz)) |
| Symmetric positive definite | `conjugate_gradient` |
| Diagonally dominant | `gauss_seidel` |
| General non-symmetric | `gmres` or `bicgstab` |
| Overdetermined (least squares) | `qr_solve` |

## Requirements

- **C++26** compiler (GCC 14+ or recent Clang)
- **Meson** build system (for tests and examples)
- Header-only: just add `include/` to your include path
