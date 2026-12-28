#pragma once

#include "UnaryExpressionBase.hpp"
#include "zipper/expression/detail/SparseSlice.hpp"

namespace zipper::expression {
namespace unary {
    template <typename Child>
    class SparseDefault;
}

// Stored indices are no longer a bound on mathematical support. In particular,
// neither a sparse product nor sparse materialization may skip missing entries.
template <typename Child>
struct detail::ExpressionTraits<unary::SparseDefault<Child>>
  : unary::detail::DefaultUnaryExpressionTraits<
        Child, zipper::detail::AccessFeatures::const_value()> {
    using value_type = std::remove_cv_t<typename std::decay_t<Child>::value_type>;
    using preferred_layout = zipper::detail::NoLayoutPreference;
    static constexpr bool is_value_based = false;
    static constexpr bool has_index_set = false;
};

namespace unary {
    template <typename Child>
    class SparseDefault : public UnaryExpressionBase<SparseDefault<Child>, Child> {
        using Base = UnaryExpressionBase<SparseDefault<Child>, Child>;

      public:
        using typename Base::value_type;

        template <typename Source>
        SparseDefault(Source &&source, value_type fallback)
          : Base(std::forward<Source>(source)), m_default(std::move(fallback)) {}

        auto default_value(this auto &self) -> auto & { return self.m_default; }

        static constexpr auto sparse_outer_dim =
            expression::detail::sparse_outer_dim_v<Child>;

        void visit_sparse_slice(index_type outer, auto &&visit) const
            requires(expression::detail::HasSparseSlices<Child>
                     && std::equality_comparable<value_type>)
        {
            expression::detail::visit_filled_slice(
                this->expression(), outer, m_default, visit, visit);
        }

        template <typename... Indices>
        auto coeff(Indices... indices) const -> value_type {
            return this->expression().coeff_or(m_default, indices...);
        }

      private:
        value_type m_default;
    };
} // namespace unary
} // namespace zipper::expression
