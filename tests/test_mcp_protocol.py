"""MCP Streamable HTTP protocol tests (annotations + _meta userId propagation)."""

import json
import pytest
from mcp.types import ToolAnnotations

from app.mcp_server.server import USER_ID_META_KEY, calculate_optimal_promo_bundle, mcp_server
from app.mcp_server.schemas import CartItem


@pytest.mark.asyncio
async def test_fastmcp_registers_tools_with_readonly_annotations():
    tools = await mcp_server.list_tools()
    by_name = {t.name: t for t in tools}
    assert "calculate_optimal_promo_bundle" in by_name
    assert "compare_product_specs" in by_name
    for name in ("calculate_optimal_promo_bundle", "compare_product_specs"):
        ann = by_name[name].annotations
        assert isinstance(ann, ToolAnnotations)
        assert ann.read_only_hint is True
        assert ann.model_dump(by_alias=True)["readOnlyHint"] is True
        # Ensure user_id is NEVER exposed in LLM-visible inputSchema
        props = by_name[name].input_schema.get("properties", {})
        assert "user_id" not in props
        assert "userId" not in props


def test_meta_identity_extraction_via_mock_context():
    class FakeMeta:
        model_extra = {USER_ID_META_KEY: "u_10086"}

    class FakeReqCtx:
        meta = FakeMeta()

    class FakeCtx:
        request_context = FakeReqCtx()

    raw = calculate_optimal_promo_bundle(
        items=[CartItem(sku_id="SKU-1", title="耳机", category="audio", unit_price="100.00", quantity=1)],
        ctx=FakeCtx(),
    )
    data = json.loads(raw)
    assert data["audit_user_id"] == "u_10086"
    assert data["final_payable"] == "100.00"
