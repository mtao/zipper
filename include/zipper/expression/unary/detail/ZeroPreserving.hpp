#if !defined(ZIPPER_EXPRESSION_UNARY_ZEROPRESERVING_HPP)
#define ZIPPER_EXPRESSION_UNARY_ZEROPRESERVING_HPP

#include <concepts>
#include <functional>
#include <type_traits>

/// @file ZeroPreserving.hpp
/// @brief Traits and concepts for marking unary/scalar ops that preserve zeros.
///
/// An operation Op is "zero-preserving" if Op(0) == 0.  When this holds, a
/// coefficient-wise expression can propagate the sparsity pattern (index set)
/// of its child unchanged.
///
/// Usage for new math functor headers:
///   1. Define your functor in zipper::expression::unary::detail.
///   2. Include this header.
///   3. Specialize is_zero_preserving_unary_op for your functor:
///        template <typename T>
///        struct zipper::expression::detail::is_zero_preserving_unary_op<
///            unary::detail::my_func<T>> : std::true_type {};

namespace zipper::expression::detail {

// ─────────────────────────────────────────────────────────────────────────────
/// @brief Trait to mark unary functors that preserve zero: Op(0) == 0.
///
/// Specialize `is_zero_preserving_unary_op<Op>` for types where this holds.
// ─────────────────────────────────────────────────────────────────────────────
template <typename Op>
struct is_zero_preserving_unary_op : std::false_type {};

// std::negate preserves zero: -0 == 0
template <typename T>
struct is_zero_preserving_unary_op<std::negate<T>> : std::true_type {};

template <typename Op>
concept ZeroPreservingUnaryOp = is_zero_preserving_unary_op<Op>::value;

/// Probe the same const lvalues as get_value. As with other lazy operations,
/// the callback must be pure and agree at compile time and runtime.
template <typename Op, typename Input, typename Output>
consteval auto maps_zero_to_zero(const Op &op, const Input &zero) -> bool {
    return op(zero) == Output{};
}

template <typename Op, typename Input, typename Output>
concept PreservesUnaryZero = ZeroPreservingUnaryOp<Op> ||
    (std::is_empty_v<Op> && std::is_arithmetic_v<Input> &&
     std::is_arithmetic_v<Output> && requires {
         requires std::same_as<std::bool_constant<
             maps_zero_to_zero<Op, Input, Output>(Op{}, Input{})>, std::true_type>;
     });

// ─────────────────────────────────────────────────────────────────────────────
/// @brief Trait to mark binary scalar functors that preserve zero when
///        applied with a fixed scalar: Op(0, s) == 0 or Op(s, 0) == 0.
///
/// The template parameters are:
///   - Op: the binary functor type
///   - ScalarOnRight: true if the scalar is the second argument
// ─────────────────────────────────────────────────────────────────────────────
template <typename Op, bool ScalarOnRight>
struct is_zero_preserving_scalar_op : std::false_type {};

// multiplies: 0 * s == 0, s * 0 == 0
template <typename T, bool ScalarOnRight>
struct is_zero_preserving_scalar_op<std::multiplies<T>, ScalarOnRight>
  : std::true_type {};

// divides: 0 / s == 0 (scalar on right only)
template <typename T>
struct is_zero_preserving_scalar_op<std::divides<T>, /*ScalarOnRight=*/true>
  : std::true_type {};

template <typename Op, bool ScalarOnRight>
concept ZeroPreservingScalarOp =
    is_zero_preserving_scalar_op<Op, ScalarOnRight>::value;

} // namespace zipper::expression::detail
#endif
