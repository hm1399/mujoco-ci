"""Regression gate evaluation logic, threshold comparison, and exit codes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from mujoco_ci.config import METRIC_KEYS, GateConfig, MetricRule
from mujoco_ci.metrics import AggregateMetrics, EpisodeMetrics

EXIT_PASS = 0
EXIT_GATE_FAIL = 1
EXIT_ERROR = 2


@dataclass(frozen=True)
class GateCheck:
    """Evaluation result for a single metric or divergence guard."""

    metric: str
    baseline: float | None
    candidate: float
    delta: float | None
    passed: bool
    rule_summary: str
    reason: str
    enforced: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    """Overall gate outcome across all configured metrics and seeds."""

    passed: bool
    exit_code: int
    checks: tuple[GateCheck, ...]
    failed_seeds: tuple[int, ...]
    diverged_seeds: tuple[int, ...]
    regressed_seeds: tuple[int, ...] = ()
    unsuccessful_seeds: tuple[int, ...] = ()


def format_rule_summary(metric: str, rule: MetricRule) -> str:
    """Render concise human-readable threshold summary for PR tables."""
    parts: list[str] = []
    is_pct = metric in {"success_rate", "attitude_instability_rate"}

    def _fmt(val: float) -> str:
        if is_pct:
            return f"{val * 100:.1f}%"
        if metric == "max_penetration_m":
            return f"{1000 * val:.2f} mm"
        return f"{val:.2f}"

    if rule.min_abs is not None:
        parts.append(f">= {_fmt(rule.min_abs)}")
    if rule.max_abs is not None:
        parts.append(f"<= {_fmt(rule.max_abs)}")
    if rule.max_drop is not None:
        parts.append(f"drop <= {_fmt(rule.max_drop)}")
    if rule.max_delta is not None:
        parts.append(f"delta <= {_fmt(rule.max_delta)}")
    if rule.max_ratio is not None:
        parts.append(f"ratio <= {rule.max_ratio:.2f}x")
    return ", ".join(parts) if parts else "monitor"


def _evaluate_metric_rule(
    metric: str,
    rule: MetricRule,
    cand: float,
    base: float | None,
) -> GateCheck:
    delta = (cand - base) if base is not None else None
    reasons: list[str] = []
    higher_is_better = metric == "success_rate"

    if higher_is_better:
        if rule.min_abs is not None and cand < rule.min_abs - 1e-12:
            reasons.append(f"candidate {cand:.4f} < min_abs {rule.min_abs:.4f}")
        if base is not None and rule.max_drop is not None:
            drop = base - cand
            if drop > rule.max_drop + 1e-12:
                reasons.append(f"drop {drop:.4f} > max_drop {rule.max_drop:.4f}")
    else:
        if rule.max_abs is not None and cand > rule.max_abs + 1e-12:
            reasons.append(f"candidate {cand:.4f} > max_abs {rule.max_abs:.4f}")
        if base is not None:
            if rule.max_delta is not None and delta is not None:
                if delta > rule.max_delta + 1e-12:
                    reasons.append(f"delta +{delta:.4f} > max_delta {rule.max_delta:.4f}")
            if rule.max_ratio is not None:
                if base > 0.0:
                    limit = base * rule.max_ratio
                    if cand > limit + 1e-12:
                        reasons.append(
                            f"candidate {cand:.4f} > baseline*max_ratio {limit:.4f} "
                            f"({cand / base:.2f}x > {rule.max_ratio:.2f}x)"
                        )
                elif cand > 0.0 and rule.max_delta is None and rule.max_abs is None:
                    # Baseline is 0 with no delta/abs fallback: do not false-fail tiny FP noise
                    if cand > 1e-9:
                        reasons.append(
                            f"candidate {cand:.4f} > 0 while baseline is 0 "
                            f"(max_ratio={rule.max_ratio})"
                        )

    passed = len(reasons) == 0
    return GateCheck(
        metric=metric,
        baseline=base,
        candidate=cand,
        delta=delta,
        passed=passed,
        rule_summary=format_rule_summary(metric, rule),
        reason="; ".join(reasons) if reasons else "ok",
        enforced=(
            rule.min_abs is not None
            or rule.max_abs is not None
            or (base is not None and not rule.is_empty())
        ),
    )


def _cost(ep: EpisodeMetrics, metric: str) -> float:
    if metric == "success_rate":
        return float(not ep.success)
    if metric == "attitude_instability_rate":
        return float(ep.attitude_unstable)
    if metric in ep.custom:
        return ep.custom[metric]
    return float(getattr(ep, metric))


def _ranked_seeds(episodes, base_by_seed, rules, checks):
    """Prioritize divergence, then failing metric peaks and largest paired increases."""
    ranked = dict.fromkeys(ep.seed for ep in episodes if ep.diverged)
    candidates = []
    for chk in checks:
        key = chk.metric
        if chk.passed or key == "diverged_count":
            continue

        def score(ep, metric=key):
            value = _cost(ep, metric)
            previous = base_by_seed.get(ep.seed)
            change = value - _cost(previous, metric) if previous else value
            return value, change

        implicated = []
        for ep in episodes:
            value, change = score(ep)
            if key in {"success_rate", "attitude_instability_rate"}:
                affected = value > 0
            else:
                base = value - change if ep.seed in base_by_seed else None
                affected = not _evaluate_metric_rule(key, rules[key], value, base).passed
            if affected:
                implicated.append(ep)
        if not implicated:
            implicated = episodes
        if implicated:
            # Include the absolute peak even when only a relative rule is set.
            peak = max(episodes, key=score)
            if (
                peak in implicated
                or key in ("max_penetration_m", "peak_joint_force_n", "peak_joint_torque_nm")
                or key in peak.custom
            ):
                ranked.setdefault(peak.seed, None)
            paired = max(implicated, key=lambda e, score=score: score(e)[::-1])
            if score(paired)[1] > 0:
                ranked.setdefault(paired.seed, None)
            candidates.extend(sorted(implicated, key=score, reverse=True))
    for ep in candidates:
        ranked.setdefault(ep.seed, None)
    for ep in episodes:
        if not ep.success:
            ranked.setdefault(ep.seed, None)
    return tuple(ranked)


def evaluate_gate(
    gate_config: GateConfig,
    candidate_agg: AggregateMetrics,
    candidate_episodes: list[EpisodeMetrics],
    baseline_agg: AggregateMetrics | None = None,
    baseline_episodes: list[EpisodeMetrics] | None = None,
) -> GateResult:
    """Evaluate built-in and custom metrics + divergence guard and identify failed seeds."""
    checks: list[GateCheck] = []
    all_passed = True

    for metric_name in (*METRIC_KEYS, *candidate_agg.custom):
        rule = gate_config.rules.get(metric_name, MetricRule())
        cand_val = candidate_agg.get_metric(metric_name)
        base_val = baseline_agg.get_metric(metric_name) if baseline_agg is not None else None
        check = _evaluate_metric_rule(metric_name, rule, cand_val, base_val)
        checks.append(check)
        if not check.passed:
            all_passed = False

    diverged_seeds = tuple(ep.seed for ep in candidate_episodes if ep.diverged)
    if candidate_agg.diverged_count > 0 or diverged_seeds:
        all_passed = False
        checks.append(
            GateCheck(
                metric="diverged_count",
                baseline=float(baseline_agg.diverged_count) if baseline_agg is not None else None,
                candidate=float(candidate_agg.diverged_count),
                delta=(
                    float(candidate_agg.diverged_count - baseline_agg.diverged_count)
                    if baseline_agg is not None
                    else None
                ),
                passed=False,
                rule_summary="== 0 (unconditional)",
                reason=f"physics divergence on seed(s): {list(diverged_seeds)}",
            )
        )

    base_by_seed: dict[int, EpisodeMetrics] = (
        {ep.seed: ep for ep in baseline_episodes} if baseline_episodes else {}
    )

    regressed = tuple(
        ep.seed
        for ep in candidate_episodes
        if ep.seed in base_by_seed and base_by_seed[ep.seed].success and not ep.success
    )
    failed = (
        ()
        if all_passed
        else _ranked_seeds(candidate_episodes, base_by_seed, gate_config.rules, checks)
    )
    return GateResult(
        passed=all_passed,
        exit_code=EXIT_PASS if all_passed else EXIT_GATE_FAIL,
        checks=tuple(checks),
        failed_seeds=failed,
        diverged_seeds=diverged_seeds,
        regressed_seeds=regressed,
        unsuccessful_seeds=tuple(ep.seed for ep in candidate_episodes if not ep.success),
    )
