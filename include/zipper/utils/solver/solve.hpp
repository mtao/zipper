#pragma once

/// @file solve.hpp
/// @brief Select a linear solver from the known structure of the input.

#include <zipper/utils/solver/triangular_solve.hpp>

namespace zipper::utils::solver {

/// Solve a triangular system by substitution. Other matrix types do not yet
/// have an automatic solver selection.
template <zipper::Triangular MatrixType, zipper::concepts::Vector BDerived>
auto solve(const MatrixType &matrix, const BDerived &b)
    -> decltype(zipper::utils::solver::triangular_solve(matrix, b)) {
    return zipper::utils::solver::triangular_solve(matrix, b);
}

} // namespace zipper::utils::solver
