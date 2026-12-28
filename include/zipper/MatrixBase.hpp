#if !defined(ZIPPER_MATRIXBASE_HPP)
#define ZIPPER_MATRIXBASE_HPP

#include "ZipperBase.hpp"
#include "detail/as_conversion.hpp"
#include "concepts/Index.hpp"
#include "concepts/IndexSlice.hpp"
#include "concepts/Matrix.hpp"
#include "concepts/Vector.hpp"
#include "concepts/detail/IsZipperBase.hpp"
#include "concepts/stl.hpp"
#include "zipper/types.hpp"
//
#include "concepts/DirectSolver.hpp"
#include "expression/nullary/StlMDArray.hpp"
#include "expression/nullary/MDSpan.hpp"
#include "expression/reductions/Trace.hpp"
#include "expression/unary/TriangularView.hpp"
#include "utils/decomposition/detail/shape_concepts.hpp"
#include "zipper/expression/unary/detail/PartialReductionDispatcher.hpp"
#include "zipper/detail/constexpr_arithmetic.hpp"
#include "zipper/detail/extents/get_extent.hpp"

namespace zipper {
template<concepts::Expression Expr>
class ArrayBase;
template<typename ValueType, index_type Rows, index_type Cols, bool RowMajor = true>
class Matrix;
template <typename ValueType, index_type Rows, index_type Cols,
          typename LayoutPolicy>
class CSMatrix;

template<concepts::Expression Expr>
    requires(concepts::QualifiedRankedExpression<Expr, 2>)
class MatrixBase : public ZipperBase<MatrixBase, Expr> {
  public:
    MatrixBase() = default;

    using Base = ZipperBase<MatrixBase, Expr>;
    using expression_type = typename Base::expression_type;
    using expression_traits = typename Base::expression_traits;
    using value_type = typename expression_traits::value_type;
    using extents_type = typename expression_traits::extents_type;
    using extents_traits = detail::ExtentsTraits<extents_type>;

    using Base::Base;
    // using Base::operator=;
    using Base::cast;
    using Base::extent;
    using Base::extents;
    using Base::expression;
    using Base::swizzle;

    template <typename Source>
        requires(detail::AdaptedAssignmentFor<Source, Expr> && !Base::is_const)
    auto operator=(Source &&source) -> MatrixBase & {
        Base::operator=(std::forward<Source>(source));
        return *this;
    }

    template<typename... Args>
        requires(!(concepts::Matrix<Args> && ...))
    MatrixBase(Args &&...args)
      : Base(std::in_place, std::forward<Args>(args)...) {}

  auto eval() const {
    using pref = typename expression_traits::preferred_layout;
    constexpr auto R = extents_type::static_extent(0);
    constexpr auto C = extents_type::static_extent(1);
    if constexpr (detail::is_sparse_layout_preference_v<pref>) {
      return CSMatrix<std::remove_const_t<value_type>, R, C,
                      typename pref::layout_policy>(*this);
    } else if constexpr (detail::is_dense_layout_preference_v<pref>) {
      constexpr bool RowMajor =
          std::is_same_v<typename pref::layout_policy, storage::layout_right>;
      return Matrix<std::remove_const_t<value_type>, R, C, RowMajor>(*this);
    } else {
      return Matrix(*this);
    }
  }

    template<concepts::Matrix Other>
    MatrixBase(const Other &other) : MatrixBase(other.expression()) {}

    auto operator=(concepts::Matrix auto const &v) -> MatrixBase &
        requires(expression::concepts::WritableExpression<expression_type> && !Base::is_const)
    {
        return operator=(v.expression());
    }

    template<concepts::Expression Other>
    auto operator=(const Other &other) -> MatrixBase &
        requires(expression::concepts::WritableExpression<expression_type> && !Base::is_const)
    {
        Base::operator=(other);
        return *this;
    }

    void resize(index_type rows, index_type cols)
        requires(!Base::is_const)
    {
        constexpr static bool dynamic_row = extents_traits::is_dynamic_extent(0);
        constexpr static bool dynamic_col = extents_traits::is_dynamic_extent(1);
        if constexpr (dynamic_row && dynamic_col) {
            expression().resize(extents_type{ rows, cols });
        } else if constexpr (dynamic_row) {
            expression().resize(extents_type{ rows });
        } else if constexpr (dynamic_col) {
            expression().resize(extents_type{ cols });
        }
    }
    void resize(index_type size)
        requires(extents_traits::rank_dynamic == 1 && !Base::is_const)
    {
        expression().resize(extents_type{ size });
    }

    /// Resize without initializing newly added elements. See
    /// zipper::uninitialized_t.
    void resize(uninitialized_t, index_type rows, index_type cols)
        requires(!Base::is_const && requires(expression_type &e) {
            e.resize(uninitialized_t{}, extents_type{});
        })
    {
        constexpr static bool dynamic_row = extents_traits::is_dynamic_extent(0);
        constexpr static bool dynamic_col = extents_traits::is_dynamic_extent(1);
        if constexpr (dynamic_row && dynamic_col) {
            expression().resize(uninitialized_t{}, extents_type{ rows, cols });
        } else if constexpr (dynamic_row) {
            expression().resize(uninitialized_t{}, extents_type{ rows });
        } else if constexpr (dynamic_col) {
            expression().resize(uninitialized_t{}, extents_type{ cols });
        }
    }
    void resize(uninitialized_t, index_type size)
        requires(extents_traits::rank_dynamic == 1 && !Base::is_const &&
                 requires(expression_type &e) {
                     e.resize(uninitialized_t{}, extents_type{ size });
                 })
    {
        expression().resize(uninitialized_t{}, extents_type{ size });
    }


    auto trace() const -> value_type {
        return expression::reductions::Trace(expression())();
    }

    template<typename... Args, typename Self>
    auto operator()(this Self &&self, Args &&...idxs) -> decltype(auto) {
        if constexpr (concepts::IndexPack<std::decay_t<Args>...>) {
            if constexpr (std::is_const_v<std::remove_reference_t<Self>> || Base::is_const || !expression::concepts::WritableExpression<expression_type>) {
                return std::as_const(self).expression()(
                  Base::filter_args_for_zipperbase(std::forward<Args>(idxs))...);
            } else {
                return self.expression()(
                  Base::filter_args_for_zipperbase(std::forward<Args>(idxs))...);
            }
        } else {
            using child_t = detail::member_child_storage_t<Self, Expr>;
            using R = expression::unary::Slice<child_t,
                                               detail::slice_type_for_t<std::decay_t<Args>>...>;
            if constexpr (R::extents_type::rank() == 1) {
                return VectorBase<R>(std::in_place, std::forward<Self>(self).expression(), Base::filter_args_for_zipperbase(std::forward<Args>(idxs))...);
            } else if constexpr (R::extents_type::rank() == 2) {
                return MatrixBase<R>(std::in_place, std::forward<Self>(self).expression(), Base::filter_args_for_zipperbase(std::forward<Args>(idxs))...);
            }
        }
    }

  public:
    [[nodiscard]] constexpr auto rows() const -> index_type { return extent(0); }
    [[nodiscard]] constexpr auto cols() const -> index_type { return extent(1); }

    template<typename Slice, typename Self>
    auto row(this Self &&self) { return std::forward<Self>(self).template slice<Slice, full_extent_t>(); }
    template<typename Slice, typename Self>
    auto col(this Self &&self) { return std::forward<Self>(self).template slice<full_extent_t, Slice>(); }

    template<typename Slice, typename Self>
    auto row(this Self &&self, Slice &&s) {
        return std::forward<Self>(self).template slice<Slice, full_extent_t>(std::forward<Slice>(s), full_extent_t{});
    }
    template<typename Slice, typename Self>
    auto col(this Self &&self, Slice &&s) {
        return std::forward<Self>(self).template slice<full_extent_t, Slice>(full_extent_t{}, std::forward<Slice>(s));
    }
    template<typename... Slices, typename Self>
    auto slice(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        using V = expression::unary::Slice<child_t, std::decay_t<Slices>...>;
        if constexpr (V::extents_type::rank() == 2) {
            return MatrixBase<V>(std::in_place, std::forward<Self>(self).expression(), Slices{}...);
        } else {
            static_assert(V::extents_type::rank() == 1);
            return VectorBase<V>(std::in_place, std::forward<Self>(self).expression(), Slices{}...);
        }
    }

    template<typename... Slices, typename Self>
    auto slice(this Self &&self, Slices &&...slices) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        using V = expression::unary::Slice<child_t,
                                           detail::slice_type_for_t<std::decay_t<Slices>>...>;
        if constexpr (V::extents_type::rank() == 2) {
            return MatrixBase<V>(std::in_place, std::forward<Self>(self).expression(), Base::filter_args_for_zipperbase(std::forward<Slices>(slices))...);
        } else {
            static_assert(V::extents_type::rank() == 1);
            return VectorBase<V>(std::in_place, std::forward<Self>(self).expression(), Base::filter_args_for_zipperbase(std::forward<Slices>(slices))...);
        }
    }

    template<rank_type... ranks, typename Self>
    auto swizzle(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        using V = expression::unary::Swizzle<child_t, ranks...>;
        return MatrixBase<V>(std::in_place, std::forward<Self>(self).expression());
    }
    template<typename Self>
    auto transpose(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        using V = expression::unary::Swizzle<child_t, 1, 0>;
        return MatrixBase<V>(std::in_place, std::forward<Self>(self).expression());
    }

    /// @brief Returns a read-only triangular view of this matrix.
    ///
    /// @tparam Mode  Compile-time TriangularMode flag (e.g. Lower, Upper,
    ///               UnitLower, UnitUpper, StrictlyLower, StrictlyUpper).
    /// @return A MatrixBase wrapping a TriangularView expression.
    template<expression::TriangularMode Mode, typename Self>
    auto as_triangular(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        using ViewType = expression::unary::TriangularView<Mode, child_t>;
        return MatrixBase<ViewType>(std::in_place, std::forward<Self>(self).expression());
    }

    /// @brief Solve A * x = b using known triangular structure or the
    ///        underlying expression's `.solve()` method.
    template<concepts::Vector BDerived>
        requires((Triangular<expression_type> ||
                  concepts::DirectSolver<expression_type>) &&
                 utils::decomposition::detail::StaticallySquare<MatrixBase> &&
                 utils::decomposition::detail::StaticallyCompatibleRhs<
                     MatrixBase, BDerived>)
    auto solve(const BDerived &b) const {
        if constexpr (Triangular<expression_type>) {
            return utils::solver::triangular_solve(expression(), b);
        } else {
            return expression().solve(b);
        }
    }

    template<concepts::IndexSlice Slice, typename Self>
    auto row_slice(this Self &&self, const Slice &s = {}) {
        return std::forward<Self>(self).slice(s, full_extent_t{});
    }
    template<concepts::IndexSlice Slice, typename Self>
    auto col_slice(this Self &&self, const Slice &s = {}) {
        return std::forward<Self>(self).slice(full_extent_t{}, s);
    }

    // meh names for alignment with eigen
    template<concepts::Index Index, typename Self>
    auto topRows(this Self &&self, const Index &s) {
        return std::forward<Self>(self).row_slice(zipper::slice({}, s));
    }
    template<concepts::Index Index, typename Self>
    auto leftCols(this Self &&self, const Index &s) {
        return std::forward<Self>(self).col_slice(zipper::slice({}, s));
    }

    template<concepts::Index Index, typename Self>
    auto bottomRows(this Self &&self, const Index &s) {
        auto end = detail::extents::get_extent<0>(self.extents());
        detail::ConstexprArithmetic size(s);
        return std::forward<Self>(self).row_slice(zipper::slice((end - size).value(), s));
    }
    template<concepts::Index Index, typename Self>
    auto rightCols(this Self &&self, const Index &s) {
        auto end = detail::extents::get_extent<1>(self.extents());
        detail::ConstexprArithmetic size(s);
        return std::forward<Self>(self).col_slice(zipper::slice((end - size).value(), s));
    }
    template<index_type Size, typename Self>
    auto topRows(this Self &&self) {
        return std::forward<Self>(self).row_slice(zipper::slice({}, static_index_t<Size>{}));
    }
    template<index_type Size, typename Self>
    auto leftCols(this Self &&self) {
        return std::forward<Self>(self).col_slice(zipper::slice({}, static_index_t<Size>{}));
    }

    template<index_type Size, typename Self>
    auto bottomRows(this Self &&self) {
        detail::ConstexprArithmetic size(static_index_t<Size>{});
        auto t = detail::extents::get_extent<0>(self.extents()) - size;
        return std::forward<Self>(self).row_slice(zipper::slice(t.value(), size.value()));
    }
    template<index_type Size, typename Self>
    auto rightCols(this Self &&self) {
        detail::ConstexprArithmetic size(static_index_t<Size>{});
        auto t = detail::extents::get_extent<1>(self.extents()) - size;
        return std::forward<Self>(self).col_slice(zipper::slice(t.value(), size.value()));
    }

    template<typename Self>
    auto rowwise(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        // we're reducing the first cols
        return expression::unary::detail::PartialReductionDispatcher<child_t, 1>(
          std::forward<Self>(self).expression());
    }
    template<typename Self>
    auto colwise(this Self &&self) {
        using child_t = detail::member_child_storage_t<Self, Expr>;
        // we're reducing the first rows
        return expression::unary::detail::PartialReductionDispatcher<child_t, 0>(
          std::forward<Self>(self).expression());
    }
};

ZIPPER_DEFINE_AS(matrix, MatrixBase, 2)

template<typename T>
using MatrixXX = Matrix<T, dynamic_extent, dynamic_extent>;
template<typename T, index_type R>
using MatrixRX = Matrix<T, R, dynamic_extent>;
template<typename T, index_type C>
using MatrixXC = Matrix<T, dynamic_extent, C>;

template<concepts::Expression Expr>
MatrixBase(Expr &&) -> MatrixBase<Expr>;
template<concepts::Expression Expr>
MatrixBase(const Expr &) -> MatrixBase<Expr>;

template <typename T, typename Extents, typename Layout, typename Accessor>
MatrixBase(zipper::mdspan<T, Extents, Layout, Accessor>) -> MatrixBase<
    expression::nullary::MDSpan<T, Extents, Layout, Accessor>>;

// STL deduction guides: rvalue → owning StlMDArray, lvalue → borrowing StlMDArray
template<concepts::StlStorageOfRank<2> S>
MatrixBase(S &&) -> MatrixBase<expression::nullary::StlMDArray<std::decay_t<S>>>;
template<concepts::StlStorageOfRank<2> S>
MatrixBase(S &) -> MatrixBase<expression::nullary::StlMDArray<S &>>;

namespace concepts::detail {
    template<typename T>
    struct IsMatrix<MatrixBase<T>> : std::true_type {};
    template<typename T>
    struct IsZipperBase<MatrixBase<T>> : std::true_type {};
}// namespace concepts::detail

/// View a matrix expression as lower triangular, including the diagonal.
template <concepts::Matrix M>
auto lower(M &&matrix) {
    return std::forward<M>(matrix)
        .template as_triangular<expression::TriangularMode::Lower>();
}

/// View a matrix expression as upper triangular, including the diagonal.
template <concepts::Matrix M>
auto upper(M &&matrix) {
    return std::forward<M>(matrix)
        .template as_triangular<expression::TriangularMode::Upper>();
}

/// View the entries beneath the diagonal, with all other entries zero.
template <concepts::Matrix M>
auto strictly_lower(M &&matrix) {
    return std::forward<M>(matrix)
        .template as_triangular<expression::TriangularMode::StrictlyLower>();
}

/// View the entries above the diagonal, with all other entries zero.
template <concepts::Matrix M>
auto strictly_upper(M &&matrix) {
    return std::forward<M>(matrix)
        .template as_triangular<expression::TriangularMode::StrictlyUpper>();
}

}// namespace zipper
#endif
