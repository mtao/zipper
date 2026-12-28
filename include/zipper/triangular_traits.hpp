#pragma once

#include <type_traits>

#include <zipper/concepts/Matrix.hpp>
#include <zipper/expression/TriangularMode.hpp>

namespace zipper {

/// Specialize for structurally triangular types with a static `mode` member.
/// Unclassified types deliberately have no mode.
template <typename T>
struct triangular_traits {};

/// Matrix wrappers retain the structure of their underlying expression.
template <concepts::Matrix T>
struct triangular_traits<T>
    : triangular_traits<std::remove_cvref_t<typename T::expression_type>> {};

namespace concepts {
/// A single lower or upper triangle, including a possibly zero diagonal.
template <typename T>
concept Triangular = requires {
    requires expression::is_single_triangle<triangular_traits<std::remove_cvref_t<T>>::mode>();
};
} // namespace concepts

using concepts::Triangular;

enum class Triangle { lower, upper };
enum class Diagonal { stored, unit, zero };

namespace detail {
template <typename T>
struct TriangularProperties : triangular_traits<T> {};

template <concepts::Triangular T>
struct TriangularProperties<T> : triangular_traits<T> {
    using enum expression::TriangularMode;
    static constexpr auto mode = triangular_traits<T>::mode;
    static constexpr auto orientation = expression::has_flag(mode, Lower)
        ? Triangle::lower : Triangle::upper;
    static constexpr auto diagonal = expression::has_flag(mode, UnitDiag)
        ? Diagonal::unit : expression::has_flag(mode, ZeroDiag)
        ? Diagonal::zero : Diagonal::stored;
    static constexpr auto transposed_mode =
        (orientation == Triangle::lower ? Upper : Lower) | (mode & (UnitDiag | ZeroDiag));
};
} // namespace detail

template <typename T>
using triangular_traits_t = detail::TriangularProperties<std::remove_cvref_t<T>>;

} // namespace zipper
