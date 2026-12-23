"""MCP Streamable HTTP server (/mcp) built with FastAPI and MCP Python SDK.

Contracts:
1. Stateless Streamable HTTP (`stateless_http=True`, `json_response=True`) for horizontal scaling.
2. Explicit `ToolAnnotations(readOnlyHint=...)` on every registered tool.
3. Identity isolation: `user_id` is omitted from model-visible tool arguments and read from
   request `_meta["x-agent/userId"]` propagated by the Java MCP client proxy.
"""

from decimal import Decimal
import json

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

from app.mcp_server.promo_engine import optimize_promotion_bundle
from app.mcp_server.schemas import CartItem, CouponRule, CrossStoreRule, ProductSpec, UserPreference
from app.mcp_server.spec_comparator import compare_products
from app.telemetry import traced_span

USER_ID_META_KEY = "x-agent/userId"

mcp_server = MCPServer(name="shop-agent-python-tools")


def _extract_meta_user_id(ctx: Context | None) -> str:
    """Read trusted userId strictly from MCP _meta (never from LLM tool args)."""
    if ctx is None:
        return "anonymous"
    try:
        meta = ctx.request_context.meta
        if meta is None:
            return "anonymous"
        if isinstance(meta, dict):
            val = meta.get(USER_ID_META_KEY)
        else:
            extra = getattr(meta, "model_extra", None) or {}
            val = extra.get(USER_ID_META_KEY) or getattr(meta, USER_ID_META_KEY, None)
        return str(val).strip() if val else "anonymous"
    except Exception:
        return "anonymous"


@mcp_server.tool(
    name="calculate_optimal_promo_bundle",
    description=(
        "确定性电商促销最优叠加与凑单求解器（精确到分）。根据购物车商品、跨店满减规则、可用优惠券（含互斥组/门槛口径/封顶）"
        "与会员折扣，精确计算最优用券组合、最终实付金额与正收益凑单建议，消除大模型算价幻觉。"
    ),
    annotations=ToolAnnotations(
        title="促销最优叠加与凑单计算器",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def calculate_optimal_promo_bundle(
    items: list[CartItem],
    coupons: list[CouponRule] | None = None,
    cross_store: CrossStoreRule | None = None,
    vip_discount_rate: str | None = None,
    ctx: Context | None = None,
) -> str:
    user_id = _extract_meta_user_id(ctx)
    with traced_span(
        "mcp.tool.calculate_optimal_promo_bundle",
        {"mcp.tool.name": "calculate_optimal_promo_bundle", "user.id": user_id, "items.count": len(items)},
    ) as span:
        vip_dec = Decimal(vip_discount_rate) if vip_discount_rate else None
        result = optimize_promotion_bundle(
            items=items,
            coupons=coupons or [],
            cross_store=cross_store,
            vip_discount_rate=vip_dec,
            audit_user_id=user_id,
        )
        span.set_attribute("promo.final_payable", result.final_payable)
        span.set_attribute("promo.total_discount", result.total_discount)
        return json.dumps(result.model_dump(), ensure_ascii=False)


@mcp_server.tool(
    name="compare_product_specs",
    description=(
        "电商商品多维规格对比与偏好评分工具。输入 2 款以上商品 SKU 规格及用户硬约束（预算上限、排除佩戴形态、偏好侧重），"
        "输出结构化差异矩阵、硬约束告警与加权推荐结果。"
    ),
    annotations=ToolAnnotations(
        title="商品多维规格对比器",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def compare_product_specs(
    products: list[ProductSpec],
    preference: UserPreference | None = None,
    ctx: Context | None = None,
) -> str:
    user_id = _extract_meta_user_id(ctx)
    with traced_span(
        "mcp.tool.compare_product_specs",
        {"mcp.tool.name": "compare_product_specs", "user.id": user_id, "products.count": len(products)},
    ) as span:
        result = compare_products(products=products, preference=preference, audit_user_id=user_id)
        span.set_attribute("compare.recommended_sku", result["recommended_sku"] or "none")
        return json.dumps(result, ensure_ascii=False)
