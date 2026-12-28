#pragma once

#include <expected>
#include <string>

#include <zipper/concepts/Vector.hpp>
#include <zipper/expression/detail/SparseSlice.hpp>
#include <zipper/triangular_traits.hpp>
#include <zipper/utils/solver/error.hpp>

namespace zipper::utils::solver::detail {

/// Forward substitution for a lower triangle; back substitution for an upper
/// triangle. In either direction, x starts as the right-hand side.
template <zipper::Triangular MatrixType, typename T, zipper::index_type Dim>
auto triangular_substitute_inplace(const MatrixType &matrix,
                                   zipper::Vector<T, Dim> &x)
    -> std::expected<void, SolverError> {
    using traits = zipper::triangular_traits_t<MatrixType>;
    constexpr bool lower = traits::orientation == Triangle::lower;
    constexpr bool unit = traits::diagonal == Diagonal::unit;
    constexpr auto sparse_axis = expression::detail::HasSparseSlices<MatrixType>
        ? expression::detail::sparse_outer_dim_v<MatrixType> : dynamic_extent;

    if constexpr (traits::diagonal == Diagonal::zero) {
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
            T sum = x(i);
            T diag{};
            if constexpr (sparse_axis == 0) {
                matrix.visit_sparse_slice(i, [&](index_type j, const auto &value) {
                    if (lower ? j < i : j > i) {
                        sum -= static_cast<T>(value) * x(j);
                    } else if constexpr (!unit) {
                        if (j == i) { diag = value; }
                    }
                });
            } else if constexpr (sparse_axis != 1) {
                const auto begin = lower ? 0 : i + 1;
                const auto end = lower ? i : n;
                for (auto j = begin; j < end; ++j) {
                    sum -= static_cast<T>(matrix(i, j)) * x(j);
                }
            }
            if constexpr (unit) {
                x(i) = sum;
            } else {
                if constexpr (sparse_axis != 0) {
                    // CSC: one aligned diagonal lookup in the current column.
                    diag = matrix(i, i);
                }
                if (diag == T{}) {
                    return std::unexpected(SolverError{
                        .kind = SolverError::Kind::breakdown,
                        .message = "Triangular solve: zero pivot at diagonal index " +
                                   std::to_string(i)});
                }
                x(i) = sum / diag;
            }
            if constexpr (sparse_axis == 1) {
                // CSC scatters the solved component to the unsolved rows.
                const T solved = x(i);
                matrix.visit_sparse_slice(i, [&](index_type row, const auto &value) {
                    if (lower ? row > i : row < i) {
                        x(row) -= static_cast<T>(value) * solved;
                    }
                });
            }
        }
        return {};
    }
}

} // namespace zipper::utils::solver::detail
