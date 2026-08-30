"""Transparent, non-punitive support rules."""

from __future__ import annotations

from app.schemas import Factor, Intervention, normalize_feature_name


RULES = (
    (
        ("tuitionfeesuptodate", "debtor"),
        "Offer financial-support guidance",
        "Share bursary, payment-plan, and financial-advice contacts; participation should be voluntary.",
    ),
    (
        ("scholarshipholder",),
        "Review funding options",
        "Check whether the student is eligible for scholarships or emergency support.",
    ),
    (
        ("curricularunits", "approved", "grade"),
        "Arrange an academic check-in",
        "Offer tutoring, study-planning, or office-hours support for the relevant modules.",
    ),
    (
        ("evaluations", "enrolled"),
        "Review study workload",
        "Invite the student to discuss module load, deadlines, and available learning support.",
    ),
    (
        ("attendance",),
        "Offer an attendance check-in",
        "Ask about practical barriers and share flexible academic support options.",
    ),
    (
        ("applicationorder", "course"),
        "Confirm programme fit",
        "Offer a voluntary conversation with an academic adviser about goals and programme choices.",
    ),
)


def _rule_for(feature: str) -> tuple[str, str] | None:
    normalized = normalize_feature_name(feature)
    for keywords, title, action in RULES:
        if any(keyword in normalized for keyword in keywords):
            return title, action
    return None


def recommend(risk_factors: list[Factor], limit: int = 3) -> list[Intervention]:
    """Suggest support only where a declared or curated actionable rule exists."""
    results: list[Intervention] = []
    seen: set[str] = set()
    for factor in risk_factors:
        rule = _rule_for(factor.feature)
        if rule is None:
            continue
        title, action = rule
        if title in seen:
            continue
        seen.add(title)
        results.append(
            Intervention(
                title=title,
                action=action,
                reason=f"{factor.label} was an actionable local risk factor in this assessment.",
                feature=factor.feature,
            )
        )
        if len(results) >= limit:
            break
    return results
