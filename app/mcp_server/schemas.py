from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CartItem(BaseModel):
    sku_id: str = Field(..., description="SKU 唯一编号")
    title: str = Field(..., description="商品名称")
    category: str = Field(..., description="类目，如 audio / phone / appliance")
    unit_price: Decimal = Field(..., gt=0, description="单价（元，精确到分）")
    quantity: int = Field(1, ge=1, le=99, description="购买数量")
    supports_cross_store: bool = Field(True, description="是否参与跨店满减")

    @field_validator("unit_price", mode="before")
    @classmethod
    def coerce_decimal(cls, v):
        return Decimal(str(v))


class CouponRule(BaseModel):
    coupon_id: str = Field(..., description="优惠券 ID")
    name: str = Field(..., description="优惠券名称")
    coupon_type: Literal["full_reduction", "percentage_discount", "instant_off"] = Field(
        ..., description="类型：full_reduction 满减 / percentage_discount 折扣 / instant_off 立减"
    )
    threshold: Decimal = Field(Decimal("0"), ge=0, description="使用门槛金额（元）")
    discount_value: Decimal = Field(..., gt=0, description="满减/立减为金额（元），折扣为折扣率如 0.90 表示 9 折")
    max_discount_cap: Decimal | None = Field(None, gt=0, description="折扣封顶金额（元），可选")
    applicable_categories: list[str] = Field(default_factory=list, description="适用类目，空表示全品类通用")
    exclusive_group: str = Field("default", description="互斥组：同互斥组内最多选 1 张，不同组可叠加")
    threshold_basis: Literal["original", "post_previous"] = Field(
        "original", description="门槛计算口径：original 按商品原价 / post_previous 按折后价"
    )

    @field_validator("threshold", "discount_value", "max_discount_cap", mode="before")
    @classmethod
    def coerce_decimal(cls, v):
        if v is None:
            return None
        return Decimal(str(v))


class CrossStoreRule(BaseModel):
    every_amount: Decimal = Field(Decimal("300"), gt=0, description="每满金额（如 300）")
    minus_amount: Decimal = Field(Decimal("50"), gt=0, description="每满立减金额（如 50）")
    max_cap: Decimal | None = Field(None, gt=0, description="跨店满减封顶金额（None 表示上不封顶）")

    @field_validator("every_amount", "minus_amount", "max_cap", mode="before")
    @classmethod
    def coerce_decimal(cls, v):
        if v is None:
            return None
        return Decimal(str(v))


class PromoOptimizationResult(BaseModel):
    original_total: str
    cross_store_discount: str
    coupon_discount: str
    vip_discount: str
    total_discount: str
    final_payable: str
    applied_coupons: list[str]
    rejected_coupons: list[dict[str, str]]
    upsell_suggestion: dict[str, str] | None = None
    audit_user_id: str = "anonymous"


class ProductSpec(BaseModel):
    sku_id: str
    name: str
    price: Decimal = Field(..., gt=0)
    battery_hours: float = Field(..., ge=0)
    weight_grams: float = Field(..., gt=0)
    anc_db: float = Field(0.0, ge=0, description="主动降噪深度 dB")
    waterproof_rating: str = Field("IPX4")
    form_factor: Literal["in_ear", "semi_in_ear", "over_ear"] = "in_ear"
    highlights: list[str] = Field(default_factory=list)

    @field_validator("price", mode="before")
    @classmethod
    def coerce_decimal(cls, v):
        return Decimal(str(v))


class UserPreference(BaseModel):
    max_budget: Decimal | None = Field(None, gt=0)
    excluded_form_factors: list[str] = Field(default_factory=list)
    priority: Literal["balanced", "anc", "battery", "lightweight", "value"] = "balanced"

    @field_validator("max_budget", mode="before")
    @classmethod
    def coerce_decimal(cls, v):
        if v is None:
            return None
        return Decimal(str(v))
