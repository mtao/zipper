// Tests for TriangularView::solve() (forward/back substitution):
// - Lower triangular solve (3x3)
// - Upper triangular solve (3x3)
// - UnitLower and UnitUpper solves
// - StrictlyLower and StrictlyUpper (should fail — singular)
// - Zero pivot detection
// - Dynamic-extent vectors
// - MatrixBase::as_triangular<Mode>().solve(b) convenience API

#include <zipper/utils/solver/solve.hpp>

#include <zipper/Matrix.hpp>
#include <zipper/Vector.hpp>
#include <zipper/expression/nullary/Identity.hpp>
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
static_assert(triangular_traits_t<const Lower &>::mode == TriangularMode::Lower);
static_assert(!Triangular<Dense>);
static_assert(!Triangular<OffDiagonal>);
static_assert(!HasFreeSolve<Dense, Rhs>);
static_assert(!HasFreeSolve<OffDiagonal, Rhs>);
static_assert(!HasFreeSolve<RectangularLower, Rhs>);
static_assert(!HasFreeSolve<Lower, Vector<double, 3>>);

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
