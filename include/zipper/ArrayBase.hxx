#if !defined(ZIPPER_ARRAYBASE_HXX)
#define ZIPPER_ARRAYBASE_HXX

#include "ArrayBase.hpp"
#include <algorithm>
#include "expression/nullary/MDSpan.hpp"
#include "expression/unary/detail/operation_implementations.hpp"
#include "zipper/detail/declare_operations.hpp"
#include "zipper/expression/binary/ArithmeticExpressions.hpp"
#include "zipper/expression/binary/ZeroAwareOperation.hpp"
#include "zipper/expression/unary/ScalarArithmetic.hpp"
#include "zipper/static_scalar.hpp"

namespace zipper {

UNARY_DECLARATION(ArrayBase, LogicalNot, operator!)
UNARY_DECLARATION(ArrayBase, BitNot, operator~)
UNARY_DECLARATION(ArrayBase, Negate, operator-)

SCALAR_BINARY_DECLARATION(ArrayBase, Plus, operator+)
SCALAR_BINARY_DECLARATION(ArrayBase, Minus, operator-)
SCALAR_BINARY_DECLARATION(ArrayBase, Multiplies, operator*)
SCALAR_BINARY_DECLARATION(ArrayBase, Divides, operator/)
SCALAR_BINARY_DECLARATION(ArrayBase, Modulus, operator%)
SCALAR_BINARY_DECLARATION(ArrayBase, EqualsTo, operator==)
SCALAR_BINARY_DECLARATION(ArrayBase, NotEqualsTo, operator!=)
SCALAR_BINARY_DECLARATION(ArrayBase, Greater, operator>)
SCALAR_BINARY_DECLARATION(ArrayBase, Less, operator<)
SCALAR_BINARY_DECLARATION(ArrayBase, GreaterEqual, operator>=)
SCALAR_BINARY_DECLARATION(ArrayBase, LessEqual, operator<=)
// GCC notes that these operators don't allow short circuiting, but that's ok
// for our expressions
SCALAR_BINARY_DECLARATION(ArrayBase, BitAnd, operator&)
SCALAR_BINARY_DECLARATION(ArrayBase, BitOr, operator|)
SCALAR_BINARY_DECLARATION(ArrayBase, BitXor, operator^)
SCALAR_BINARY_DECLARATION(ArrayBase, ThreeWayCompare, operator<=>)

ZERO_AWARE_BINARY_DECLARATION(ArrayBase, Plus, operator+)
ZERO_AWARE_BINARY_DECLARATION(ArrayBase, Minus, operator-)
BINARY_DECLARATION(ArrayBase, Multiplies, operator*)
BINARY_DECLARATION(ArrayBase, Divides, operator/)
BINARY_DECLARATION(ArrayBase, Modulus, operator%)
BINARY_DECLARATION(ArrayBase, EqualsTo, operator==)
BINARY_DECLARATION(ArrayBase, NotEqualsTo, operator!=)
BINARY_DECLARATION(ArrayBase, Greater, operator>)
BINARY_DECLARATION(ArrayBase, Less, operator<)
BINARY_DECLARATION(ArrayBase, GreaterEqual, operator>=)
BINARY_DECLARATION(ArrayBase, LessEqual, operator<=)

// GCC notes that these operators don't allow short circuiting, but that's ok
// for our expressions
BINARY_DECLARATION(ArrayBase, BitAnd, operator&)
BINARY_DECLARATION(ArrayBase, BitOr, operator|)
BINARY_DECLARATION(ArrayBase, BitXor, operator^)

BINARY_DECLARATION(ArrayBase, Min, min)
BINARY_DECLARATION(ArrayBase, Max, max)
SCALAR_BINARY_DECLARATION(ArrayBase, Min, min)
SCALAR_BINARY_DECLARATION(ArrayBase, Max, max)

/// Compile-time bounds keep the expression sparse when zero maps to zero
/// after promotion. Preserve operand order for ties and unordered values.
template <concepts::StaticScalar Bound, concepts::Array Expr>
auto max(Bound, Expr &&a) {
    return std::forward<Expr>(a).unary_expr([](const auto &value) {
        using T = std::common_type_t<typename Bound::value_type, decltype(value)>;
        return std::max<T>(Bound::value, value);
    });
}

template <concepts::Array Expr, concepts::StaticScalar Bound>
auto max(Expr &&a, Bound) {
    return std::forward<Expr>(a).unary_expr([](const auto &value) {
        using T = std::common_type_t<decltype(value), typename Bound::value_type>;
        return std::max<T>(value, Bound::value);
    });
}

template <concepts::StaticScalar Bound, concepts::Array Expr>
auto min(Bound, Expr &&a) {
    return std::forward<Expr>(a).unary_expr([](const auto &value) {
        using T = std::common_type_t<typename Bound::value_type, decltype(value)>;
        return std::min<T>(Bound::value, value);
    });
}

template <concepts::Array Expr, concepts::StaticScalar Bound>
auto min(Expr &&a, Bound) {
    return std::forward<Expr>(a).unary_expr([](const auto &value) {
        using T = std::common_type_t<decltype(value), typename Bound::value_type>;
        return std::min<T>(value, Bound::value);
    });
}

/// Element-wise clamp of `a` to [low, high]; each bound is an array or a
/// scalar.
template <concepts::Array ExprType, typename Low, typename High>
    requires (concepts::ArrayOrScalar<Low> || concepts::StaticScalar<Low>)
          && (concepts::ArrayOrScalar<High> || concepts::StaticScalar<High>)
auto clamp(ExprType &&a, Low &&low, High &&high) {
    return min(max(std::forward<ExprType>(a), std::forward<Low>(low)),
               std::forward<High>(high));
}

// Element-wise three-way comparison: produces an array of ordering values
// (std::partial_ordering for floating-point, std::strong_ordering for
// integers).
BINARY_DECLARATION(ArrayBase, ThreeWayCompare, operator<=>)

} // namespace zipper

#endif
