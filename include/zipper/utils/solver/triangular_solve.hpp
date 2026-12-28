#pragma once

/// @file triangular_solve.hpp
/// @brief Trait-driven triangular substitution for expressions and wrappers.

#include <concepts>
#include <complex>
#include <expected>
#include <utility>

#include <zipper/concepts/Vector.hpp>
#include <zipper/triangular_traits.hpp>
#include <zipper/utils/decomposition/detail/shape_concepts.hpp>
#include <zipper/utils/decomposition/detail/shape_validation.hpp>
#include <zipper/utils/solver/detail/triangular_substitute.hpp>

namespace zipper::utils::solver {

namespace detail {
template <typename MatrixType, typename B>
using common_scalar_t = std::common_type_t<
    decltype(std::declval<const MatrixType &>()(index_type{}, index_type{})),
    typename B::value_type>;

// Even an all-integral system can have a fractional solution.
template <typename MatrixType, typename B>
using solve_scalar_t = std::conditional_t<std::integral<common_scalar_t<MatrixType, B>>,
    double, common_scalar_t<MatrixType, B>>;

template <typename T>
inline constexpr bool is_solver_scalar_v = std::floating_point<T>;
template <std::floating_point T>
inline constexpr bool is_solver_scalar_v<std::complex<T>> = true;

template <typename MatrixType, typename B>
using solution_t = zipper::Vector<solve_scalar_t<MatrixType, B>,
                                  B::extents_type::static_extent(0)>;
} // namespace detail

/// Solve T*x=b using its triangular_traits mode, without requiring T::solve.
/// Zero-diagonal triangles and zero pivots return a breakdown error.
/// The matrix type supplies extents_type, extent(axis), and read access via
/// operator()(row, col). Entries outside the selected triangle are ignored.
template <zipper::Triangular MatrixType, zipper::concepts::Vector BDerived>
    requires requires(const MatrixType &matrix, index_type i) {
        requires (MatrixType::extents_type::rank() == 2);
        { matrix.extent(i) } -> std::convertible_to<index_type>;
        requires detail::is_solver_scalar_v<detail::solve_scalar_t<MatrixType, BDerived>>;
    } && decomposition::detail::StaticallySquare<MatrixType> &&
         decomposition::detail::StaticallyCompatibleRhs<MatrixType, BDerived>
auto triangular_solve(const MatrixType &matrix, const BDerived &b)
    -> std::expected<detail::solution_t<MatrixType, BDerived>, SolverError> {
    using ResultVec = detail::solution_t<MatrixType, BDerived>;
    using Result = std::expected<ResultVec, SolverError>;
    if (auto valid = decomposition::detail::validate_square(
            matrix, "Triangular solve");
        !valid) {
        return Result{std::unexpected(std::move(valid.error()))};
    }
    if (auto valid = decomposition::detail::validate_rhs(
            matrix.extent(0), b, "Triangular solve");
        !valid) {
        return Result{std::unexpected(std::move(valid.error()))};
    }

    ResultVec x(b);
    auto status = [&] {
        if constexpr (zipper::concepts::Matrix<MatrixType> && requires {
            requires expression::detail::HasSparseSlices<typename MatrixType::expression_type>;
            requires zipper::Triangular<typename MatrixType::expression_type>;
            requires (zipper::triangular_traits_t<typename MatrixType::expression_type>::mode ==
                      zipper::triangular_traits_t<MatrixType>::mode);
        }) {
            return detail::triangular_substitute_inplace(matrix.expression(), x);
        } else {
            return detail::triangular_substitute_inplace(matrix, x);
        }
    }();
    if (!status) {
        return Result{std::unexpected(std::move(status.error()))};
    }
    return Result{std::move(x)};
}

/// Select substitution for known triangular systems. Additional structural
/// overloads can be supplied by the solver umbrella header.
template <zipper::concepts::Triangular MatrixType, zipper::concepts::Vector BDerived>
auto solve(const MatrixType &matrix, const BDerived &b)
    -> decltype(zipper::utils::solver::triangular_solve(matrix, b)) {
    return zipper::utils::solver::triangular_solve(matrix, b);
}

} // namespace zipper::utils::solver

namespace zipper {
using utils::solver::solve;
}

// The vector type is dependent above. Complete it after declaring the solve
// so that matrix and expression members can delegate when the headers recurse.
#include <zipper/Vector.hpp>
