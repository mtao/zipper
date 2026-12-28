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

template <typename T>
using triangular_traits_t = triangular_traits<std::remove_cvref_t<T>>;

/// A single lower or upper triangle, including a possibly zero diagonal.
template <typename T>
concept Triangular = requires {
    requires expression::is_single_triangle<triangular_traits_t<T>::mode>();
};

} // namespace zipper
