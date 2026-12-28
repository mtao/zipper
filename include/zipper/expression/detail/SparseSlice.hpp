#pragma once

#include <type_traits>

#include <zipper/types.hpp>

namespace zipper::expression::detail {

/// Expressions with a compressed traversal expose the outer axis and a
/// visit_sparse_slice(outer, visitor) method. Each visit reports an inner
/// index and its value once, in ascending inner-index order. Traversal
/// follows the compressed storage axis.
template <typename E>
inline constexpr auto sparse_outer_dim_v = [] {
    if constexpr (requires { std::remove_cvref_t<E>::sparse_outer_dim; }) {
        return std::remove_cvref_t<E>::sparse_outer_dim;
    } else {
        return dynamic_extent;
    }
}();

template <typename E>
concept HasSparseSlices = sparse_outer_dim_v<E> < 2 &&
    requires(const std::remove_cvref_t<E> &expr, index_type outer) {
        expr.visit_sparse_slice(outer, [](index_type, const auto &) {});
    };

} // namespace zipper::expression::detail
