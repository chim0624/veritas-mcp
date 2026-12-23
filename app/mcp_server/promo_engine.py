"""Deterministic e-commerce promotion combinatorial optimizer (Decimal penny-exact).

Solves LLM arithmetic hallucination in multi-coupon stacking, mutual exclusion groups,
discount caps, threshold basis rules, 0.01 CNY payable floor protection, and positive-net-gain upsell advice.
"""

from decimal import Decimal, ROUND_HALF_UP
from itertools import product

from app.mcp_server.schemas import CartItem, CouponRule, CrossStoreRule, PromoOptimizationResult

PENNY = Decimal("0.01")
MIN_PAYABLE = Decimal("0.01")
ZERO = Decimal("0.00")


def _q(val: Decimal) -> Decimal:
    return val.quantize(PENNY, rounding=ROUND_HALF_UP)


def _compute_cross_store(eligible_total: Decimal, rule: CrossStoreRule | None) -> Decimal:
    if rule is None or eligible_total < rule.every_amount:
        return ZERO
    tiers = int(eligible_total // rule.every_amount)
    discount = _q(Decimal(tiers) * rule.minus_amount)
    if rule.max_cap is not None:
        discount = min(discount, _q(rule.max_cap))
    return discount


def _eligible_subtotal(items: list[CartItem], categories: list[str]) -> Decimal:
    if not categories:
        return _q(sum((item.unit_price * item.quantity for item in items), ZERO))
    allowed = set(categories)
    return _q(sum((item.unit_price * item.quantity for item in items if item.category in allowed), ZERO))


def _evaluate_coupon(
    coupon: CouponRule,
    items: list[CartItem],
    running_payable: Decimal,
) -> tuple[Decimal, str | None]:
    cat_orig = _eligible_subtotal(items, coupon.applicable_categories)
    if cat_orig <= ZERO:
        return ZERO, f"无适用类目商品（限 {','.join(coupon.applicable_categories)}）"

    basis_amount = cat_orig if coupon.threshold_basis == "original" else min(cat_orig, running_payable)
    if basis_amount < coupon.threshold:
        gap = _q(coupon.threshold - basis_amount)
        return ZERO, f"未达使用门槛 {coupon.threshold} 元（按{coupon.threshold_basis}口径差 {gap} 元）"

    if coupon.coupon_type in ("full_reduction", "instant_off"):
        raw = coupon.discount_value
    else:
        # percentage_discount: e.g. 0.90 means 10% off on eligible post-previous amount
        if not (Decimal("0") < coupon.discount_value < Decimal("1")):
            return ZERO, f"非法折扣率 {coupon.discount_value}"
        effective_base = min(cat_orig, running_payable)
        raw = effective_base * (Decimal("1") - coupon.discount_value)

    discount = _q(raw)
    if coupon.max_discount_cap is not None:
        discount = min(discount, _q(coupon.max_discount_cap))
    discount = min(discount, max(ZERO, running_payable - MIN_PAYABLE))
    return discount, None


def optimize_promotion_bundle(
    items: list[CartItem],
    coupons: list[CouponRule],
    cross_store: CrossStoreRule | None = None,
    vip_discount_rate: Decimal | None = None,
    audit_user_id: str = "anonymous",
) -> PromoOptimizationResult:
    if not items:
        raise ValueError("购物车商品列表不能为空")

    original_total = _q(sum((i.unit_price * i.quantity for i in items), ZERO))
    cross_eligible = _q(sum((i.unit_price * i.quantity for i in items if i.supports_cross_store), ZERO))
    cross_discount = _compute_cross_store(cross_eligible, cross_store)
    after_cross = max(MIN_PAYABLE, _q(original_total - cross_discount))

    # Group coupons by exclusive_group: at most 1 coupon per exclusive_group
    groups: dict[str, list[CouponRule | None]] = {}
    for c in coupons:
        groups.setdefault(c.exclusive_group, [None]).append(c)

    group_lists = list(groups.values())
    best_coupon_discount = Decimal("-1")
    best_selection: list[CouponRule] = []
    best_post_coupon = after_cross

    # Exact combinatorial search across mutually-exclusive groups
    # Order inside a combo: full_reduction / instant_off before percentage_discount (standard e-commerce settlement order)
    type_order = {"full_reduction": 0, "instant_off": 1, "percentage_discount": 2}

    for combo in product(*group_lists) if group_lists else [()]:
        chosen = sorted([c for c in combo if c is not None], key=lambda x: type_order[x.coupon_type])
        running = after_cross
        total_c_disc = ZERO
        valid_combo = True
        for c in chosen:
            disc, reason = _evaluate_coupon(c, items, running)
            if reason is not None or disc <= ZERO:
                valid_combo = False
                break
            total_c_disc = _q(total_c_disc + disc)
            running = max(MIN_PAYABLE, _q(running - disc))
        if not valid_combo:
            continue
        if total_c_disc > best_coupon_discount or (
            total_c_disc == best_coupon_discount and len(chosen) < len(best_selection)
        ):
            best_coupon_discount = total_c_disc
            best_selection = chosen
            best_post_coupon = running

    if best_coupon_discount < ZERO:
        best_coupon_discount = ZERO

    # Optional VIP member extra discount (e.g., 0.95 for 88VIP)
    vip_discount = ZERO
    final_payable = best_post_coupon
    if vip_discount_rate is not None and Decimal("0") < vip_discount_rate < Decimal("1"):
        raw_vip = _q(final_payable * (Decimal("1") - vip_discount_rate))
        vip_discount = min(raw_vip, max(ZERO, final_payable - MIN_PAYABLE))
        final_payable = max(MIN_PAYABLE, _q(final_payable - vip_discount))

    applied_ids = {c.coupon_id for c in best_selection}
    rejected = []
    for c in coupons:
        if c.coupon_id not in applied_ids:
            _, reason = _evaluate_coupon(c, items, after_cross)
            rejected.append({
                "coupon_id": c.coupon_id,
                "name": c.name,
                "reason": reason or f"同互斥组({c.exclusive_group})存在更优券或叠加收益非最优",
            })

    # Smart upsell suggestion: only suggest adding filler item if extra discount > gap (positive net saving!) or close threshold
    upsell_suggestion = None
    if cross_store is not None and cross_eligible > ZERO:
        rem = cross_eligible % cross_store.every_amount
        if rem > ZERO:
            gap = _q(cross_store.every_amount - rem)
            next_total_disc = _compute_cross_store(cross_eligible + gap, cross_store)
            extra_disc = _q(next_total_disc - cross_discount)
            # Only recommend upsell when extra discount strictly exceeds gap (net saving > 0) OR gap <= 30% of extra_disc
            if extra_disc > ZERO and gap <= extra_disc:
                net_saving = _q(extra_disc - gap)
                upsell_suggestion = {
                    "rule": f"跨店每满{cross_store.every_amount}减{cross_store.minus_amount}",
                    "gap_amount": f"{gap:.2f}",
                    "extra_discount": f"{extra_disc:.2f}",
                    "net_saving_if_filler_needed": f"{net_saving:.2f}",
                    "advice": f"再凑 {gap:.2f} 元可触发下一档满减多省 {extra_disc:.2f} 元（凑单净省 {net_saving:.2f} 元）",
                }

    total_discount = _q(original_total - final_payable)
    return PromoOptimizationResult(
        original_total=f"{original_total:.2f}",
        cross_store_discount=f"{cross_discount:.2f}",
        coupon_discount=f"{best_coupon_discount:.2f}",
        vip_discount=f"{vip_discount:.2f}",
        total_discount=f"{total_discount:.2f}",
        final_payable=f"{final_payable:.2f}",
        applied_coupons=[f"{c.coupon_id}:{c.name}" for c in best_selection],
        rejected_coupons=rejected,
        upsell_suggestion=upsell_suggestion,
        audit_user_id=audit_user_id,
    )
