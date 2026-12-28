#pragma once

/// @file triangular_solve.hpp
/// @brief Trait-driven triangular substitution for expressions and wrappers.

#include <concepts>
#include <expected>
#include <utility>

#include <zipper/concepts/Vector.hpp>
#include <zipper/triangular_traits.hpp>
#include <zipper/utils/decomposition/detail/shape_concepts.hpp>
#include <zipper/utils/decomposition/detail/shape_validation.hpp>
#include <zipper/utils/solver/detail/triangular_substitute.hpp>

namespace zipper::utils::solver {

/// Solve T*x=b using its triangular_traits mode, without requiring T::solve.
/// Zero-diagonal triangles and zero pivots return a breakdown error.
/// The matrix type supplies extents_type, extent(axis), and read access via
/// operator()(row, col). Entries outside the selected triangle are ignored.
template <zipper::Triangular MatrixType, zipper::concepts::Vector BDerived>
    requires requires(const MatrixType &matrix, index_type i) {
        requires (MatrixType::extents_type::rank() == 2);
        { matrix.extent(i) } -> std::convertible_to<index_type>;
        { matrix(i, i) } -> std::convertible_to<typename BDerived::value_type>;
    } && decomposition::detail::StaticallySquare<MatrixType> &&
         decomposition::detail::StaticallyCompatibleRhs<MatrixType, BDerived>
auto triangular_solve(const MatrixType &matrix, const BDerived &b)
    -> std::expected<zipper::Vector<typename BDerived::value_type,
                                    BDerived::extents_type::static_extent(0)>,
                     SolverError> {
    using ResultVec = zipper::Vector<typename BDerived::value_type,
                                     BDerived::extents_type::static_extent(0)>;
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
    if (auto status = detail::triangular_substitute_inplace(matrix, x); !status) {
        return Result{std::unexpected(std::move(status.error()))};
    }
    return Result{std::move(x)};
}

} // namespace zipper::utils::solver

// The vector type is dependent above. Complete it after declaring the solve
// so that matrix and expression members can delegate when the headers recurse.
#include <zipper/Vector.hpp>
