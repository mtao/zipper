#pragma once

#include <cmath>
#include <expected>
#include <limits>
#include <string>

#include <zipper/concepts/Vector.hpp>
#include <zipper/triangular_traits.hpp>
#include <zipper/utils/solver/error.hpp>

namespace zipper::utils::solver::detail {

/// Forward substitution for a lower triangle; back substitution for an upper
/// triangle. In either direction, x starts as the right-hand side.
template <zipper::Triangular MatrixType, typename T, zipper::index_type Dim>
auto triangular_substitute_inplace(const MatrixType &matrix,
                                   zipper::Vector<T, Dim> &x)
    -> std::expected<void, SolverError> {
    using expression::has_flag;
    using expression::TriangularMode;
    constexpr auto mode = zipper::triangular_traits_t<MatrixType>::mode;
    constexpr bool lower = has_flag(mode, TriangularMode::Lower);

    if constexpr (has_flag(mode, TriangularMode::ZeroDiag)) {
        return std::unexpected(SolverError{
            .kind = SolverError::Kind::breakdown,
            .message = lower ? "Triangular solve: strictly lower-triangular "
                               "matrix has zero diagonal (singular)"
                             : "Triangular solve: strictly upper-triangular "
                               "matrix has zero diagonal (singular)"});
    } else {
        const auto n = matrix.extent(0);
        for (zipper::index_type step = 0; step < n; ++step) {
            const auto i = lower ? step : n - 1 - step;
            const auto begin = lower ? 0 : i + 1;
            const auto end = lower ? i : n;
            T sum = x(i);
            for (auto j = begin; j < end; ++j) {
                sum -= matrix(i, j) * x(j);
            }
            if constexpr (has_flag(mode, TriangularMode::UnitDiag)) {
                x(i) = sum;
            } else {
                T diag = matrix(i, i);
                if (std::abs(diag) <= std::numeric_limits<T>::epsilon()) {
                    return std::unexpected(SolverError{
                        .kind = SolverError::Kind::breakdown,
                        .message = "Triangular solve: zero pivot at diagonal index " +
                                   std::to_string(i)});
                }
                x(i) = sum / diag;
            }
        }
        return {};
    }
}

} // namespace zipper::utils::solver::detail
