"""Reference (CPU, numpy + mpmath) implementation of the shared-pole rational
infinite-tail rule and of the exact STO transforms it consumes.

Everything here is test/reference code: it is what the C++ production rule
(ft_eri/tail_rule.hpp) and the exact same-centre evaluator
(ft_eri/tail_samples.hpp) are checked against, and it generates the analytic
anchors (1s self and mixed tails) of the end-to-end tests. Nothing in this
package is used by the production program.
"""
