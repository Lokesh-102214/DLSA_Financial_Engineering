"""Phase 5 evaluation, alpha regressions, significance testing, and India realism variants."""

from eval.phase5 import (
    AlphaRegressionResult,
    BootstrapDiffResult,
    IndiaCostBreakdown,
    apply_capacity_cap,
    apply_fno_short_restriction,
    block_bootstrap_sharpe_diff,
    compute_factor_alpha,
    compute_india_cost_bps,
    compute_performance_summary,
    compute_rolling_sharpe,
    compute_subperiod_metrics,
    compute_vol_regime_metrics,
    evaluate_india_variants,
    evaluate_liquidity_buckets,
    evaluate_long_only_leg,
)

__all__ = [
    "AlphaRegressionResult",
    "BootstrapDiffResult",
    "IndiaCostBreakdown",
    "apply_capacity_cap",
    "apply_fno_short_restriction",
    "block_bootstrap_sharpe_diff",
    "compute_factor_alpha",
    "compute_india_cost_bps",
    "compute_performance_summary",
    "compute_rolling_sharpe",
    "compute_subperiod_metrics",
    "compute_vol_regime_metrics",
    "evaluate_india_variants",
    "evaluate_liquidity_buckets",
    "evaluate_long_only_leg",
]
