"""Structured SKU specification comparator & weighted preference ranker."""

from app.mcp_server.schemas import ProductSpec, UserPreference

WEIGHT_PROFILES = {
    "balanced": {"price": 0.25, "anc": 0.25, "battery": 0.25, "weight": 0.25},
    "anc": {"price": 0.15, "anc": 0.50, "battery": 0.20, "weight": 0.15},
    "battery": {"price": 0.15, "anc": 0.20, "battery": 0.50, "weight": 0.15},
    "lightweight": {"price": 0.15, "anc": 0.15, "battery": 0.20, "weight": 0.50},
    "value": {"price": 0.50, "anc": 0.20, "battery": 0.15, "weight": 0.15},
}


def _norm_higher_better(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0
    return (val - lo) / (hi - lo)


def _norm_lower_better(val: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0
    return (hi - val) / (hi - lo)


def compare_products(
    products: list[ProductSpec],
    preference: UserPreference | None = None,
    audit_user_id: str = "anonymous",
) -> dict:
    if len(products) < 2:
        raise ValueError("至少需要 2 款商品才能进行规格对比")

    pref = preference or UserPreference()
    weights = WEIGHT_PROFILES[pref.priority]

    prices = [float(p.price) for p in products]
    ancs = [p.anc_db for p in products]
    bats = [p.battery_hours for p in products]
    wts = [p.weight_grams for p in products]

    ranked = []
    for p in products:
        warnings = []
        disqualified = False
        if pref.max_budget is not None and p.price > pref.max_budget:
            warnings.append(f"超出预算 {float(p.price - pref.max_budget):.2f} 元")
            disqualified = True
        if p.form_factor in pref.excluded_form_factors:
            warnings.append(f"命中排除佩戴形态：{p.form_factor}")
            disqualified = True

        score = (
            weights["price"] * _norm_lower_better(float(p.price), min(prices), max(prices))
            + weights["anc"] * _norm_higher_better(p.anc_db, min(ancs), max(ancs))
            + weights["battery"] * _norm_higher_better(p.battery_hours, min(bats), max(bats))
            + weights["weight"] * _norm_lower_better(p.weight_grams, min(wts), max(wts))
        )
        ranked.append({
            "sku_id": p.sku_id,
            "name": p.name,
            "price": f"{p.price:.2f}",
            "anc_db": p.anc_db,
            "battery_hours": p.battery_hours,
            "weight_grams": p.weight_grams,
            "form_factor": p.form_factor,
            "waterproof_rating": p.waterproof_rating,
            "constraint_warnings": warnings,
            "eligible": not disqualified,
            "weighted_score": round(score * 100, 1),
        })

    # Eligible items always rank ahead of constraint-violating items
    ranked.sort(key=lambda x: (x["eligible"], x["weighted_score"]), reverse=True)

    return {
        "priority_profile": pref.priority,
        "recommended_sku": ranked[0]["sku_id"] if ranked[0]["eligible"] else None,
        "comparison_matrix": ranked,
        "key_diffs": {
            "price_spread": f"{max(prices) - min(prices):.2f} 元",
            "anc_leader": max(products, key=lambda x: x.anc_db).name,
            "battery_leader": max(products, key=lambda x: x.battery_hours).name,
            "lightest": min(products, key=lambda x: x.weight_grams).name,
        },
        "audit_user_id": audit_user_id,
    }
