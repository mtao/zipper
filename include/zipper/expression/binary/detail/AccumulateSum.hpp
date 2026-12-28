#pragma once

#include "zipper/expression/unary/detail/AccumulateForwarding.hpp"
#include "zipper/static_scalar.hpp"
#include "zipper/utils/extents/for_each_index.hpp"

namespace zipper::expression::nullary {
template <typename ElementType, typename Extents, typename LayoutPolicy>
class MDArray;
}

namespace zipper::expression::binary::detail {

template <typename A, typename B, typename Op>
using sum_strategy_t = std::conditional_t<
    (unary::detail::is_op_v<Op, std::plus> || unary::detail::is_op_v<Op, std::minus>) &&
    (expression::detail::HasAccumulateStrategy<A> ||
     expression::detail::HasAccumulateStrategy<B>),
    expression::detail::AccumulateAssignStrategy, expression::detail::DefaultAssignStrategy>;

// A product used as an input to another product must be evaluated once.
template <typename Child>
decltype(auto) prepare_operand(const Child &child) {
    using traits = expression::detail::ExpressionTraits<Child>;
    using buffer_type = nullary::MDArray<std::remove_cv_t<typename traits::value_type>,
        typename traits::extents_type, zipper::default_layout_policy>;
    if constexpr (expression::detail::HasCustomAssignStrategy<traits> &&
                  requires(buffer_type &buffer) { child.assign_to(buffer); }) {
        buffer_type buffer(zipper::uninitialized, child.extents());
        child.assign_to(buffer);
        return buffer;
    } else {
        return (child);
    }
}

// AssignHelper establishes independence before entering this path. Static
// beta=0 must never read an uninitialized destination.
template <typename T, typename Alpha, typename Beta>
void combine(auto &dest, const auto &value, Alpha alpha, Beta beta) {
    const T term = static_cast<T>(alpha) * static_cast<T>(value);
    if constexpr (zipper::concepts::StaticScalarOf<Beta, 0>) {
        dest = term;
    } else {
        dest = static_cast<T>(beta) * dest + term;
    }
}

template <typename T, typename Child, typename To, typename Alpha, typename Beta>
void accumulate_term(const Child &child, To &to, Alpha alpha, Beta beta) {
    if constexpr (std::same_as<T, typename Child::value_type> &&
                  requires { child.accumulate_to(to, alpha, beta); }) {
        child.accumulate_to(to, alpha, beta);
    } else {
        auto &&operand = prepare_operand(child);
        using layout = typename expression::detail::ExpressionTraits<To>::preferred_layout;
        zipper::utils::extents::for_each_index<layout>(to.extents(), [&](auto... i) {
            combine<T>(to(i...), operand(i...), alpha, beta);
        });
    }
}

// Evaluate sums directly into the destination, independent of rank. Preserve
// the expression's conversion boundary for narrower destination scalars.
template <typename Op, typename From, typename To, typename Alpha, typename Beta>
void accumulate_sum(const From &from, To &to, Alpha alpha, Beta beta) {
    using T = std::remove_cv_t<typename From::value_type>;
    if constexpr (std::same_as<T, typename To::value_type>) {
        accumulate_term<T>(from.lhs(), to, alpha, beta);
        if constexpr (unary::detail::is_op_v<Op, std::minus>) {
            accumulate_term<T>(from.rhs(), to, -static_cast<T>(alpha), zipper::cw<1>);
        } else {
            accumulate_term<T>(from.rhs(), to, alpha, zipper::cw<1>);
        }
    } else {
        auto buffer = prepare_operand(from);
        accumulate_term<T>(buffer, to, alpha, beta);
    }
}

} // namespace zipper::expression::binary::detail
