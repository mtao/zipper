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

/// Merge a compressed slice with its implicit entries in index order. A
/// runtime zero needs only one comparison per slice, no gap enumeration.
template <HasSparseSlices Child, typename T>
void visit_filled_slice(const Child &child, index_type outer, const T &fallback,
                        auto &&stored, auto &&visit) {
    if (fallback == T{}) {
        child.visit_sparse_slice(outer, stored);
        return;
    }
    index_type next = 0;
    const auto fill_until = [&](index_type end) {
        while (next < end) { visit(next++, fallback); }
    };
    child.visit_sparse_slice(outer, [&](index_type inner, const auto &value) {
        fill_until(inner);
        stored(inner, value);
        next = inner + 1;
    });
    fill_until(child.extent(1 - sparse_outer_dim_v<Child>));
}

/// A pointwise transform can reuse the child's ordered traversal even when
/// some stored coefficients become zero. No coefficient lookups are needed.
template <typename Child, typename Traits>
struct TransformSparseSlices {
    static constexpr bool can_visit = Traits::preserves_zero || Traits::runtime_bound;
    static constexpr auto sparse_outer_dim =
        can_visit ? sparse_outer_dim_v<Child> : dynamic_extent;

    void visit_sparse_slice(this const auto &self, index_type outer, auto &&visit)
        requires(can_visit && HasSparseSlices<Child>)
    {
        const auto transform = [&](index_type inner, const auto &value) {
            visit(inner, self.get_value(value));
        };
        if constexpr (Traits::preserves_zero) {
            self.expression().visit_sparse_slice(outer, transform);
        } else {
            using T = typename std::remove_cvref_t<Child>::value_type;
            visit_filled_slice(self.expression(), outer, self.get_value(T{}),
                               transform, visit);
        }
    }
};

} // namespace zipper::expression::detail
