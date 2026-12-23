from decimal import Decimal
import pytest

from app.mcp_server.promo_engine import optimize_promotion_bundle
from app.mcp_server.schemas import CartItem, CouponRule, CrossStoreRule


def test_decimal_penny_exact_stacking_and_mutual_exclusion():
    """Verify exact Decimal math, mutual exclusion group selection, VIP 95折, and positive-net-gain upsell."""
    items = [
        CartItem(sku_id="SKU-1", title="耳机A", category="audio", unit_price="145.00", quantity=2),
    ]
    coupons = [
        # Same exclusive group "shop": 30 off vs 10% off (29.00) -> solver must pick C1 (30.00)
        CouponRule(
            coupon_id="C1",
            name="店铺满250减30",
            coupon_type="full_reduction",
            threshold="250",
            discount_value="30",
            exclusive_group="shop",
        ),
        CouponRule(
            coupon_id="C2",
            name="店铺9折券",
            coupon_type="percentage_discount",
            threshold="200",
            discount_value="0.90",
            exclusive_group="shop",
        ),
    ]
    cross = CrossStoreRule(every_amount="300", minus_amount="50")
    res = optimize_promotion_bundle(
        items=items,
        coupons=coupons,
        cross_store=cross,
        vip_discount_rate=Decimal("0.95"),
        audit_user_id="u_10086",
    )
    # Original: 290.00, cross_store: 0 (short by 10.00), coupon: 30.00 -> 260.00, 88VIP 95折: 13.00 -> 247.00
    assert res.original_total == "290.00"
    assert res.cross_store_discount == "0.00"
    assert res.coupon_discount == "30.00"
    assert res.vip_discount == "13.00"
    assert res.final_payable == "247.00"
    assert res.applied_coupons == ["C1:店铺满250减30"]
    assert res.audit_user_id == "u_10086"
    # Gap is 10.00, extra discount is 50.00 -> net saving 40.00 -> upsell MUST be suggested
    assert res.upsell_suggestion is not None
    assert res.upsell_suggestion["gap_amount"] == "10.00"
    assert res.upsell_suggestion["net_saving_if_filler_needed"] == "40.00"


def test_payable_floor_protection_never_negative():
    """Large instant-off coupon must NEVER produce <= 0 payable; floor is strictly 0.01 CNY."""
    items = [CartItem(sku_id="SKU-2", title="数据线", category="acc", unit_price="19.90", quantity=1)]
    coupons = [
        CouponRule(
            coupon_id="C_BIG",
            name="无门槛立减50",
            coupon_type="instant_off",
            threshold="0",
            discount_value="50",
            exclusive_group="platform",
        )
    ]
    res = optimize_promotion_bundle(items=items, coupons=coupons)
    assert res.final_payable == "0.01"
    assert res.coupon_discount == "19.89"


def test_upsell_rejected_when_gap_exceeds_extra_discount():
    """If user needs to add 200 CNY just to save 50 CNY, solver must NOT recommend wasteful upsell."""
    items = [CartItem(sku_id="SKU-3", title="充电头", category="acc", unit_price="100.00", quantity=1)]
    cross = CrossStoreRule(every_amount="300", minus_amount="50")
    res = optimize_promotion_bundle(items=items, coupons=[], cross_store=cross)
    assert res.upsell_suggestion is None


def test_discount_cap_and_category_isolation():
    """Percentage coupon with cap and category filter must respect both bounds."""
    items = [
        CartItem(sku_id="SKU-A", title="耳机", category="audio", unit_price="500.00", quantity=1),
        CartItem(sku_id="SKU-B", title="手机", category="phone", unit_price="3000.00", quantity=1),
    ]
    coupons = [
        CouponRule(
            coupon_id="C_AUDIO",
            name="音频8折封顶60",
            coupon_type="percentage_discount",
            threshold="300",
            discount_value="0.80",
            max_discount_cap="60",
            applicable_categories=["audio"],
            exclusive_group="category",
        )
    ]
    res = optimize_promotion_bundle(items=items, coupons=coupons)
    # 20% of 500 = 100, capped at 60.00
    assert res.coupon_discount == "60.00"
    assert res.final_payable == "3440.00"
