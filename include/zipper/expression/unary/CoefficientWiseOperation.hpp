#if !defined(ZIPPER_EXPRESSION_UNARY_COEFFICIENTWISE_OPERATION_HPP)
#define ZIPPER_EXPRESSION_UNARY_COEFFICIENTWISE_OPERATION_HPP

#include "UnaryExpressionBase.hpp"
#include "concepts/ScalarOperation.hpp"
#include "detail/AccumulateForwarding.hpp"
#include "detail/ZeroPreserving.hpp"
#include "zipper/static_scalar.hpp"
#include "zipper/expression/detail/ExpressionTraits.hpp"
#include "zipper/expression/detail/IndexSet.hpp"
#include "zipper/expression/detail/SparseSlice.hpp"

namespace zipper::expression {
namespace unary {
    template <zipper::concepts::QualifiedExpression Child, typename Op>
        requires concepts::ScalarOperation<
            typename detail::DefaultUnaryExpressionDetail<Child>::base_value_type,
            Op>
    class CoefficientWiseOperation;

} // namespace unary
template <zipper::concepts::QualifiedExpression Child, typename Op>
struct expression::detail::ExpressionTraits<
    unary::CoefficientWiseOperation<Child, Op>>
  : public zipper::expression::unary::detail::DefaultUnaryExpressionTraits<
        Child,
        zipper::detail::AccessFeatures::const_value()> {
    using child_traits = ExpressionTraits<std::decay_t<Child>>;
    using value_type = std::decay_t<decltype(std::declval<const Op &>()(
        std::declval<const typename child_traits::value_type &>()))>;

    static constexpr bool runtime_bound = false;
    static constexpr bool preserves_zero =
        (child_traits::has_index_set || HasSparseSlices<Child>)
        && PreservesUnaryZero<Op, typename child_traits::value_type, value_type>;
    static constexpr bool has_index_set =
        child_traits::has_index_set && preserves_zero;

    /// `-X` of an accumulable X accumulates too (alpha negated).
    constexpr static bool is_negation =
        unary::detail::is_op_v<Op, std::negate>;
    using assign_strategy =
        unary::detail::forwarded_assign_strategy_t<Child, is_negation>;
};

// represents a coefficient-wise transformation of an underlyng expression
namespace unary {

    template <zipper::concepts::QualifiedExpression Child, typename Operation>
        requires concepts::ScalarOperation<
            typename detail::DefaultUnaryExpressionDetail<Child>::base_value_type,
            Operation>
    class CoefficientWiseOperation
      : public UnaryExpressionBase<CoefficientWiseOperation<Child, Operation>,
                                   Child>,
        public expression::detail::TransformSparseSlices<
            Child, expression::detail::ExpressionTraits<
                       CoefficientWiseOperation<Child, Operation>>> {
      public:
        using self_type = CoefficientWiseOperation<Child, Operation>;
        using Base = UnaryExpressionBase<self_type, Child>;
        using traits = zipper::expression::detail::ExpressionTraits<self_type>;

        using extents_type = traits::extents_type;
        using value_type = traits::value_type;

        using Base::expression;
        using Base::extent;

        template <typename U>
            requires std::constructible_from<typename Base::storage_type, U &&>
                && std::constructible_from<Operation, const Operation &>
        CoefficientWiseOperation(U &&v, Operation const &op)
          : Base(std::forward<U>(v)), m_op(op) {}

        template <typename U>
            requires std::default_initializable<Operation>
                && std::constructible_from<self_type, U &&, const Operation &>
        CoefficientWiseOperation(U &&v)
          : CoefficientWiseOperation(std::forward<U>(v), Operation{}) {}

        using child_value_type = traits::base_value_type;

        auto get_value(const child_value_type &value) const -> value_type {
            return value_type(m_op(value));
        }

        /// Recursively deep-copy child so the result owns all data.
        auto make_owned() const {
            auto owned_child = expression().make_owned();
            return CoefficientWiseOperation<const decltype(owned_child),
                                            Operation>(std::move(owned_child),
                                                       m_op);
        }

        // ── Index set forwarding ────────────────────────────────────────────
        // Zero-preserving ops (e.g. negate) don't change the sparsity pattern.

        template <rank_type D, typename... Args>
            requires(traits::has_index_set)
        auto index_set(Args &&...args) const {
            return expression().template index_set<D>(
                std::forward<Args>(args)...);
        }

        /// @deprecated Use index_set instead.
        template <rank_type D, typename... Args>
            requires(traits::has_index_set)
        auto nonzero_range(Args &&...args) const {
            return index_set<D>(std::forward<Args>(args)...);
        }

        auto col_range_for_row(index_type row) const
            requires(traits::has_index_set && extents_type::rank() == 2)
        {
            return expression().col_range_for_row(row);
        }

        auto row_range_for_col(index_type col) const
            requires(traits::has_index_set && extents_type::rank() == 2)
        {
            return expression().row_range_for_col(col);
        }

        auto nonzero_segment() const
            requires(traits::has_index_set && extents_type::rank() == 1)
        {
            return expression().nonzero_segment();
        }

        // ── Accumulate protocol forwarding (negation only) ──────────────────

        template <typename To, typename Alpha, typename Beta, typename... Opts>
            requires(traits::is_negation
                     && requires(const std::remove_cvref_t<Child> &e,
                                 To &to,
                                 Beta beta) {
                            e.accumulate_to(to, value_type{}, beta);
                        })
        void accumulate_to(To &to,
                           Alpha alpha,
                           Beta beta,
                           const Opts &...opts) const {
            expression().accumulate_to(
                to,
                zipper::scalar_product<value_type>(
                    alpha, zipper::cw<-1>),
                beta,
                opts...);
        }

        template <typename To>
            requires requires(const CoefficientWiseOperation &self, To &to) {
                self.accumulate_to(
                    to, zipper::cw<1>, zipper::cw<0>);
            }
        void assign_to(To &to) const {
            accumulate_to(to, zipper::cw<1>, zipper::cw<0>);
        }

      private:
        [[no_unique_address]] Operation m_op;
    };

    template <typename Op, zipper::concepts::Expression B>
    CoefficientWiseOperation(const B &a, const Op &)
        -> CoefficientWiseOperation<const B &, Op>;
} // namespace unary
} // namespace zipper::expression
#endif
