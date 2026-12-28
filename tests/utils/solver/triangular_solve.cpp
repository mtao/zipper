// Tests for TriangularView::solve() (forward/back substitution):
// - Lower triangular solve (3x3)
// - Upper triangular solve (3x3)
// - UnitLower and UnitUpper solves
// - StrictlyLower and StrictlyUpper (should fail — singular)
// - Zero pivot detection
// - Dynamic-extent vectors
// - MatrixBase::as_triangular<Mode>().solve(b) convenience API

#include <zipper/utils/solver/solve.hpp>

#include <limits>

#include <zipper/Matrix.hpp>
#include <zipper/CSMatrix.hpp>
#include <zipper/Vector.hpp>
#include <zipper/expression/nullary/Identity.hpp>
#include <zipper/expression/nullary/Unit.hpp>
#include <zipper/expression/unary/TriangularView.hpp>

#include "catch_include.hpp"

using namespace zipper;
using namespace zipper::expression;
using zipper::utils::solver::solve;
using zipper::utils::solver::triangular_solve;

template <typename MatrixType, typename VectorType>
concept HasTriangularSolve =
    requires(const MatrixType &matrix, const VectorType &rhs) {
        matrix.template as_triangular<TriangularMode::Lower>().solve(rhs);
    };

static_assert(!HasTriangularSolve<Matrix<double, 2, 3>, Vector<double, 2>>);
static_assert(!HasTriangularSolve<Matrix<double, 2, 2>, Vector<double, 3>>);

template <typename M, typename B>
concept HasFreeSolve = requires(const M &matrix, const B &rhs) {
    solve(matrix, rhs);
};

using Dense = Matrix<double, 2, 2>;
using Rhs = Vector<double, 2>;
using Lower = decltype(lower(std::declval<const Dense &>()));
using RectangularLower = decltype(lower(std::declval<Matrix<double, 2, 3> &>()));
using OffDiagonal = decltype(std::declval<Dense &>()
                                 .as_triangular<TriangularMode::OffDiagonal>());
static_assert(Triangular<const Lower &>);
static_assert(zipper::concepts::Triangular<Lower>);
static_assert(triangular_traits_t<Lower>::orientation == Triangle::lower);
static_assert(triangular_traits_t<Lower>::diagonal == Diagonal::stored);
struct MissingTraversal { static constexpr int sparse_outer_dim = 0; };
static_assert(!expression::detail::HasSparseSlices<MissingTraversal>);
static_assert(triangular_traits_t<const Lower &>::mode == TriangularMode::Lower);
static_assert(!Triangular<Dense>);
static_assert(!Triangular<OffDiagonal>);
static_assert(!HasFreeSolve<Dense, Rhs>);
static_assert(!HasFreeSolve<OffDiagonal, Rhs>);
static_assert(!HasFreeSolve<RectangularLower, Rhs>);
static_assert(!HasFreeSolve<Lower, Vector<double, 3>>);

TEST_CASE("triangular_solve_retains_temporaries_and_promotes_scalars", "[triangular_solve]") {
    const Matrix<double, 1, 1> a{{1.0}}, tiny{{1.e-20}};
    const auto view = triangular_view<TriangularMode::Lower>(a + a);
    const Vector<int, 1> b{1};
    const auto mixed = view.solve(b);
    REQUIRE(mixed);
    CHECK((*mixed)(0ul) == 0.5);
    const Matrix<int, 1, 1> integer{{2}};
    const auto fractional = lower(integer).solve(b);
    REQUIRE(fractional);
    CHECK((*fractional)(0ul) == 0.5);
    const auto scaled = zipper::solve(lower(tiny), Vector<double, 1>{1.e-20});
    REQUIRE(scaled);
    CHECK((*scaled)(0ul) == 1.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Lower triangular solve (forward substitution)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve lower 3x3", "[triangular_solve][lower]") {
    // L = [2  0  0]    b = [2]     x = [1]
    //     [1  3  0]        [7]         [2]
    //     [4  2  1]        [11]        [3]
    Matrix<double, 3, 3> M{{2.0, 0.0, 0.0},
                           {1.0, 3.0, 0.0},
                           {4.0, 2.0, 1.0}};
    Vector<double, 3> b{2.0, 7.0, 11.0};

    auto L = triangular_view<TriangularMode::Lower>(M);
    auto result = L.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(3.0).epsilon(1e-12));
}

TEST_CASE("triangular_solve lower 2x2", "[triangular_solve][lower]") {
    // L = [4  0]    b = [8]     x = [2]
    //     [3  5]        [16]        [2]
    Matrix<double, 2, 2> M{{4.0, 0.0}, {3.0, 5.0}};
    Vector<double, 2> b{8.0, 16.0};

    auto L = triangular_view<TriangularMode::Lower>(M);
    auto result = L.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Upper triangular solve (back substitution)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve upper 3x3", "[triangular_solve][upper]") {
    // U = [3  1  2]    b = [7]     x = [1]
    //     [0  4  1]        [9]         [2]
    //     [0  0  2]        [2]         [1]
    Matrix<double, 3, 3> M{{3.0, 1.0, 2.0},
                           {0.0, 4.0, 1.0},
                           {0.0, 0.0, 2.0}};
    Vector<double, 3> b{7.0, 9.0, 2.0};

    auto U = triangular_view<TriangularMode::Upper>(M);
    auto result = U.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(1.0).epsilon(1e-12));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Unit diagonal variants
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve unit_lower 3x3",
          "[triangular_solve][unit_lower]") {
    // UnitLower: diagonal forced to 1.
    // L = [1  0  0]    b = [1]    x = [1]
    //     [2  1  0]        [5]        [3]
    //     [3  1  1]        [10]       [4]
    Matrix<double, 3, 3> M{{99.0, 0.0, 0.0},   // diagonal will be overridden to 1
                           {2.0, 99.0, 0.0},
                           {3.0, 1.0, 99.0}};
    Vector<double, 3> b{1.0, 5.0, 10.0};

    auto L = triangular_view<TriangularMode::UnitLower>(M);
    auto result = L.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(3.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(4.0).epsilon(1e-12));
}

TEST_CASE("triangular_solve unit_upper 3x3",
          "[triangular_solve][unit_upper]") {
    // UnitUpper: diagonal forced to 1.
    // U = [1  2  1]    x = [1, 2, 3]
    //     [0  1  3]    b[2] = 1*3 = 3
    //     [0  0  1]    b[1] = 1*2 + 3*3 = 11
    //                  b[0] = 1*1 + 2*2 + 1*3 = 8
    Matrix<double, 3, 3> M{{99.0, 2.0, 1.0},
                           {0.0, 99.0, 3.0},
                           {0.0, 0.0, 99.0}};
    Vector<double, 3> b{8.0, 11.0, 3.0};

    auto U = triangular_view<TriangularMode::UnitUpper>(M);
    auto result = U.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(3.0).epsilon(1e-12));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Strictly triangular (should fail — zero diagonal)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve strictly_lower fails",
          "[triangular_solve][strictly_lower]") {
    Matrix<double, 3, 3> M{{1.0, 0.0, 0.0},
                           {2.0, 3.0, 0.0},
                           {4.0, 5.0, 6.0}};
    Vector<double, 3> b{1.0, 2.0, 3.0};

    auto SL = triangular_view<TriangularMode::StrictlyLower>(M);
    auto result = SL.solve(b);

    REQUIRE(!result.has_value());
    CHECK(result.error().kind == utils::solver::SolverError::Kind::breakdown);
}

TEST_CASE("triangular_solve strictly_upper fails",
          "[triangular_solve][strictly_upper]") {
    Matrix<double, 3, 3> M{{1.0, 2.0, 3.0},
                           {0.0, 4.0, 5.0},
                           {0.0, 0.0, 6.0}};
    Vector<double, 3> b{1.0, 2.0, 3.0};

    auto SU = triangular_view<TriangularMode::StrictlyUpper>(M);
    auto result = SU.solve(b);

    REQUIRE(!result.has_value());
    CHECK(result.error().kind == utils::solver::SolverError::Kind::breakdown);

    const auto free_result = solve(strictly_upper(M), b);
    REQUIRE_FALSE(free_result);
    CHECK(free_result.error().kind == result.error().kind);
    CHECK(free_result.error().message == result.error().message);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Zero pivot detection
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve zero pivot", "[triangular_solve][breakdown]") {
    // Lower with zero on diagonal at position (1,1).
    Matrix<double, 3, 3> M{{2.0, 0.0, 0.0},
                           {1.0, 0.0, 0.0},  // zero pivot!
                           {4.0, 2.0, 1.0}};
    Vector<double, 3> b{2.0, 1.0, 7.0};

    auto L = triangular_view<TriangularMode::Lower>(M);
    auto result = L.solve(b);

    REQUIRE(!result.has_value());
    CHECK(result.error().kind == utils::solver::SolverError::Kind::breakdown);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1x1 system (edge case)
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve 1x1", "[triangular_solve][edge]") {
    Matrix<double, 1, 1> M{{5.0}};
    Vector<double, 1> b{10.0};

    auto L = triangular_view<TriangularMode::Lower>(M);
    auto result = L.solve(b);
    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(2.0).epsilon(1e-12));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Larger system (4x4) to verify correctness
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve upper 4x4", "[triangular_solve][upper]") {
    // U = [1  2  3  4]    x = [1, 1, 1, 1]
    //     [0  2  1  1]    b[3] = 5*1 = 5
    //     [0  0  3  2]    b[2] = 3*1 + 2*1 = 5
    //     [0  0  0  5]    b[1] = 2*1 + 1*1 + 1*1 = 4
    //                     b[0] = 1*1 + 2*1 + 3*1 + 4*1 = 10
    Matrix<double, 4, 4> M{
        {1.0, 2.0, 3.0, 4.0},
        {0.0, 2.0, 1.0, 1.0},
        {0.0, 0.0, 3.0, 2.0},
        {0.0, 0.0, 0.0, 5.0}};
    Vector<double, 4> b{10.0, 4.0, 5.0, 5.0};

    auto U = triangular_view<TriangularMode::Upper>(M);
    auto result = U.solve(b);

    REQUIRE(result.has_value());
    for (index_type i = 0; i < 4; ++i) {
        CHECK((*result)(i) == Catch::Approx(1.0).epsilon(1e-12));
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Verify solve with non-trivial solution
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("triangular_solve lower non-trivial solution",
          "[triangular_solve][lower]") {
    // L = [1   0   0  ]    x = [2, -1, 3]
    //     [-2  4   0  ]    b[0] = 1*2 = 2
    //     [1  -1   2  ]    b[1] = -2*2 + 4*(-1) = -8
    //                      b[2] = 1*2 + (-1)*(-1) + 2*3 = 9
    Matrix<double, 3, 3> M{{1.0, 0.0, 0.0},
                           {-2.0, 4.0, 0.0},
                           {1.0, -1.0, 2.0}};
    Vector<double, 3> b{2.0, -8.0, 9.0};

    auto L = triangular_view<TriangularMode::Lower>(M);
    auto result = L.solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(-1.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(3.0).epsilon(1e-12));
}

// ═══════════════════════════════════════════════════════════════════════════════
// MatrixBase::as_triangular<Mode>().solve(b) convenience API
// ═══════════════════════════════════════════════════════════════════════════════

TEST_CASE("as_triangular lower solve", "[triangular_solve][as_triangular]") {
    Matrix<double, 3, 3> M{{2.0, 0.0, 0.0},
                           {1.0, 3.0, 0.0},
                           {4.0, 2.0, 1.0}};
    Vector<double, 3> b{2.0, 7.0, 11.0};

    auto result = M.as_triangular<TriangularMode::Lower>().solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(3.0).epsilon(1e-12));
}

TEST_CASE("as_triangular upper solve", "[triangular_solve][as_triangular]") {
    Matrix<double, 3, 3> M{{3.0, 1.0, 2.0},
                           {0.0, 4.0, 1.0},
                           {0.0, 0.0, 2.0}};
    Vector<double, 3> b{7.0, 9.0, 2.0};

    auto result = M.as_triangular<TriangularMode::Upper>().solve(b);

    REQUIRE(result.has_value());
    CHECK((*result)(0ul) == Catch::Approx(1.0).epsilon(1e-12));
    CHECK((*result)(1ul) == Catch::Approx(2.0).epsilon(1e-12));
    CHECK((*result)(2ul) == Catch::Approx(1.0).epsilon(1e-12));
}

TEST_CASE("triangular_solve_rejects_dynamic_nonsquare_matrix",
          "[triangular_solve][contracts]") {
    MatrixXX<double> matrix(2, 3);
    VectorX<double> rhs{1.0, 2.0};

    const auto result =
        triangular_solve(lower(matrix), rhs);

    REQUIRE_FALSE(result);
    CHECK(result.error().kind == utils::solver::SolverError::Kind::invalid_input);
}

TEST_CASE("triangular_solve_rejects_dynamic_rhs_mismatch",
          "[triangular_solve][contracts]") {
    MatrixXX<double> matrix{{1.0, 0.0}, {2.0, 1.0}};
    VectorX<double> rhs{1.0, 2.0, 3.0};

    const auto result =
        solve(lower(matrix), rhs);

    REQUIRE_FALSE(result);
    CHECK(result.error().kind == utils::solver::SolverError::Kind::invalid_input);
}

TEST_CASE("triangular_solve_transpose_without_expression_member_solve",
          "[triangular_solve]") {
    const Dense matrix{{99.0, 2.0}, {3.0, 99.0}};
    const auto transposed = matrix.as_triangular<TriangularMode::UnitLower>().transpose();
    using Transpose = decltype(transposed);
    static_assert(triangular_traits_t<Transpose>::mode == TriangularMode::UnitUpper);
    static_assert(!zipper::concepts::DirectSolver<Transpose::expression_type>);

    const Rhs rhs{8.0, 2.0};
    const auto result = solve(transposed.expression(), rhs);
    REQUIRE(result);
    CHECK((*result)(0ul) == 2.0);
    CHECK((*result)(1ul) == 2.0);

    const auto member_result = transposed.solve(rhs);
    REQUIRE(member_result);
    CHECK((*member_result)(0ul) == (*result)(0ul));
    CHECK((*member_result)(1ul) == (*result)(1ul));
}

TEST_CASE("triangular_solve_gauss_seidel_sweeps", "[triangular_solve]") {
    const Dense A{{4.0, 2.0}, {3.0, 5.0}};
    const Rhs b{8.0, 9.0};
    const Rhs x_old{1.0, 2.0};
    const MatrixBase I = nullary::Identity<double, 2, 2>{};

    const auto forward = triangular_solve(lower(A), b - strictly_upper(A) * x_old);
    REQUIRE(forward);
    CHECK((*forward)(0ul) == Catch::Approx(1.0));
    CHECK((*forward)(1ul) == Catch::Approx(1.2));

    const auto shifted = A - I;
    static_assert(!Triangular<decltype(shifted)>);
    const auto shifted_forward = triangular_solve(
        lower(shifted), b - strictly_upper(shifted) * x_old);
    REQUIRE(shifted_forward);
    CHECK((*shifted_forward)(0ul) == Catch::Approx(4.0 / 3.0));
    CHECK((*shifted_forward)(1ul) == Catch::Approx(5.0 / 4.0));

    const auto backward = solve(upper(A - I), b - strictly_lower(A - I) * x_old);
    REQUIRE(backward);
    CHECK((*backward)(0ul) == Catch::Approx(5.0 / 3.0));
    CHECK((*backward)(1ul) == Catch::Approx(1.5));
}

template <typename Child>
struct CountingCompressed;

template <typename Child>
struct zipper::expression::detail::ExpressionTraits<CountingCompressed<Child>>
    : zipper::expression::detail::ExpressionTraits<Child> {};

template <typename Child>
struct CountingCompressed : zipper::expression::ExpressionBase<CountingCompressed<Child>> {
    static constexpr auto sparse_outer_dim = Child::sparse_outer_dim;

    explicit CountingCompressed(const Child &child) : child(child) {}

    auto extents() const { return child.extents(); }
    auto extent(index_type i) const { return child.extent(i); }
    auto coeff(index_type row, index_type col) const -> double {
        ++probes;
        return child.coeff(row, col);
    }

    template <rank_type D>
    auto index_set(index_type outer) const {
        ++support_queries;
        return child.template index_set<D>(outer);
    }

    void visit_sparse_slice(index_type outer, auto &&visit) const {
        child.visit_sparse_slice(outer, [&](index_type inner, const auto &value) {
            ++visits;
            visit(inner, value);
        });
    }

    const Child &child;
    mutable index_type probes = 0;
    mutable index_type visits = 0;
    mutable index_type support_queries = 0;
};

TEMPLATE_TEST_CASE("sparse_triangular_shift_and_diagonal_support", "[triangular_solve][sparse]",
                   storage::layout_right, storage::layout_left) {
    const Matrix<double, 3, 3> dense{{4.0, 1.0, 0.0}, {2.0, 0.0, 3.0},
                                     {0.0, 4.0, 5.0}};
    const CSMatrix<double, 3, 3, TestType> sparse(dense);
    const MatrixBase I = nullary::Identity<double, 3, 3>{};
    const Vector<double, 3> b{8.0, 9.0, 10.0}, old{1.0, 2.0, 3.0};
    const auto shifted = sparse.as_const_span() - I;
    const auto dense_shifted = dense - I;

    const auto forward = solve(lower(shifted), b - strictly_upper(shifted) * old);
    const auto backward = solve(upper(shifted), b - strictly_lower(shifted) * old);
    const auto dense_backward = solve(upper(dense_shifted),
                                      b - strictly_lower(dense_shifted) * old);
    REQUIRE(forward);
    REQUIRE(backward);
    REQUIRE(dense_backward);
    // These differ from Jacobi: rows 1 and 2 use the just-updated values.
    CHECK((*forward)(0ul) == Catch::Approx(2.0));
    CHECK((*forward)(1ul) == Catch::Approx(4.0));
    CHECK((*forward)(2ul) == Catch::Approx(-1.5));
    CHECK((*backward - *dense_backward).norm() == Catch::Approx(0.0).margin(1e-12));

    const auto unshifted = lower(sparse);
    const auto shifted_lower = lower(shifted);
    const auto strict = strictly_lower(shifted);
    const auto unit = sparse.template as_triangular<TriangularMode::UnitLower>();
    CHECK_FALSE(unshifted.expression().template index_set<1>(1).contains(1));
    CHECK(shifted_lower.expression().template index_set<1>(1).contains(1));
    CHECK(unit.expression().template index_set<1>(1).contains(1));
    CHECK_FALSE(strict.expression().template index_set<1>(1).contains(1));
    CHECK_FALSE(strict.expression().template index_set<1>(2).contains(0));
    const auto singular = triangular_solve(unshifted, b);
    REQUIRE_FALSE(singular);
    CHECK(singular.error().kind == utils::solver::SolverError::Kind::breakdown);

    const auto unit_result = triangular_solve(unit, b);
    const auto dense_unit = triangular_solve(
        dense.as_triangular<TriangularMode::UnitLower>(), b);
    REQUIRE(unit_result);
    REQUIRE(dense_unit);
    CHECK((*unit_result == *dense_unit));
}

TEMPLATE_TEST_CASE("sparse_triangular_sweep_visits_stored_entries", "[triangular_solve][sparse]",
                   storage::layout_right, storage::layout_left) {
    constexpr index_type n = 256;
    COOMatrix<double, dynamic_extent, dynamic_extent> coo(n, n);
    for (index_type i = 0; i < n; ++i) {
        coo.emplace(i, i) = 4.0;
        if (i + 1 < n) {
            coo.emplace(i, i + 1) = -1.0;
            coo.emplace(i + 1, i) = -1.0;
        }
    }
    coo.compress();
    const CSMatrix<double, dynamic_extent, dynamic_extent, TestType> compressed(coo);
    const CountingCompressed counted(compressed.expression());
    const MatrixBase<const decltype(counted) &> A(counted);
    const MatrixBase I = nullary::Identity<double, dynamic_extent, dynamic_extent>(n, n);
    const auto shifted = A - I;
    VectorX<double> b(n), old(n);
    b.fill(2.0);
    old.fill(1.0);

    const auto product = strictly_upper(shifted) * old;
    const auto check_sweep = [&](const auto &rhs) {
        const auto result = triangular_solve(lower(shifted), rhs);
        REQUIRE(result);
        CHECK((*result)(0ul) == Catch::Approx(1.0));
        CHECK((*result)(1ul) == Catch::Approx(4.0 / 3.0));
        CHECK(counted.visits == 2 * (3 * n - 2));
        CHECK(counted.support_queries == 0);
        CHECK(counted.probes <= n);
    };
    SECTION("direct") { check_sweep(b - product); }
    SECTION("scaled") { check_sweep(b - 1.0 * product); }
    SECTION("negated") { check_sweep(b + (-product)); }
    SECTION("nested") { check_sweep(0.5 * (b - product) * 2.0); }
}

TEMPLATE_TEST_CASE("sparse_triangular_aliased_accumulation", "[triangular_solve][sparse]",
                   storage::layout_right, storage::layout_left) {
    const Matrix<double, 2, 2> dense{{2.0, 0.0}, {3.0, 4.0}};
    const CSMatrix<double, 2, 2, TestType> sparse(dense);
    Vector<double, 2> x{1.0, 2.0};
    x = x - 0.5 * (lower(sparse) * x);
    CHECK(x(0ul) == 0.0);
    CHECK(x(1ul) == -3.5);
    x += lower(sparse) * x;
    CHECK(x(1ul) == -17.5);
}

TEMPLATE_TEST_CASE("sparse_triangular_matvec_respects_rhs_support", "[triangular_solve][sparse]",
                   storage::layout_right, storage::layout_left) {
    const double inf = std::numeric_limits<double>::infinity();
    const Matrix<double, 3, 3> dense{{4.0, 2.0, inf}, {0.0, 4.0, 0.0}, {0.0, 0.0, 4.0}};
    const CSMatrix<double, 3, 3, TestType> sparse(dense);
    const VectorBase rhs = nullary::Unit<double, 3, index_type>{1ul};
    const Vector<float, 3> result(strictly_upper(sparse) * rhs);
    CHECK(result(0ul) == 2.0f);
    CHECK(result(1ul) == 0.0f);
    CHECK(result(2ul) == 0.0f);
}
