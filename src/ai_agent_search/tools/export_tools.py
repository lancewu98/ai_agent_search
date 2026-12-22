import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from langchain_core.tools import tool
from langgraph.types import interrupt

from ai_agent_search.config import settings
from ai_agent_search.core.models import SearchDocument
from ai_agent_search.tools.order_tools import query_orders


def _resolve_export_dir(destination: str) -> Path:
    """将用户目录解析到允许的导出根目录内，阻止目录穿越和越界写入。"""
    # 导出是项目唯一的“写文件”能力，必须严格限制在 EXPORT_ROOT 内。
    root = Path(settings.export.root_dir).resolve()
    value = destination.strip()
    if not value:
        target = root
    else:
        raw_path = Path(value)
        target = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError(f"导出目录必须位于允许的导出根目录内：{root}")
    # 目录不存在时自动创建，方便用户直接指定 reports/2026 这类路径。
    target.mkdir(parents=True, exist_ok=True)
    return target


def _write_csv(path: Path, documents: list[SearchDocument]) -> None:
    fieldnames = [
        "doc_id",
        "name",
        "encoding",
        "object_type",
        "description",
        "enterprise",
        "material",
        "score",
        "source",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for document in documents:
            writer.writerow(
                {
                    "doc_id": document.doc_id,
                    "name": document.name,
                    "encoding": document.encoding,
                    "object_type": document.object_type.value,
                    "description": document.description,
                    "enterprise": document.metadata.get("enterprise", ""),
                    "material": document.metadata.get("material", ""),
                    "score": document.score,
                    "source": document.source,
                }
            )


def _write_json(path: Path, documents: list[SearchDocument]) -> None:
    payload = [document.model_dump(mode="json") for document in documents]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@tool
async def export_orders(
    query: str,
    object_type: Literal["purchase_order", "supply_order"] | None = None,
    enterprise: str | None = None,
    file_format: Literal["csv", "json"] = "csv",
    destination: str = "",
    top_k: int = 20,
) -> str:
    """
    在用户确认后把查询到的订单导出为 CSV 或 JSON 文件。

    该工具只生成导出文件，不修改业务订单数据。调用后会暂停并询问用户是否导出，
    以及导出到导出根目录下的哪个子目录；用户拒绝时不会写入任何文件。
    """
    # 写文件前先暂停：人类可以拒绝导出，也可以覆盖/补充目标目录。
    confirmation = interrupt(
        {
            "tool_name": "export_orders",
            "arguments": {
                "query": query,
                "object_type": object_type,
                "enterprise": enterprise,
                "file_format": file_format,
                "destination": destination,
                "top_k": top_k,
            },
            "message": "是否导出本次查询结果？可指定导出根目录下的子目录，例如 reports/2026；拒绝则不会生成文件。",
        }
    )

    # resume 时传入 {"confirmed": bool, "destination": str}，interrupt 会返回该字典。
    confirmed = (
        confirmation.get("confirmed", False)
        if isinstance(confirmation, dict)
        else bool(confirmation)
    )
    if isinstance(confirmation, dict) and confirmation.get("destination"):
        destination = str(confirmation["destination"])

    if not confirmed:
        # 拒绝时不产生任何文件，保证只读语义。
        return json.dumps(
            {
                "status": "cancelled",
                "message": "用户取消导出，未生成文件。",
            },
            ensure_ascii=False,
        )

    try:
        export_dir = _resolve_export_dir(destination)
    except ValueError as exc:
        return json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False)

    limit = max(1, min(top_k, settings.export.max_rows))
    documents, matched_total = await query_orders(
        query=query,
        object_type=object_type,
        enterprise=enterprise,
        top_k=limit,
    )
    if not documents:
        return json.dumps(
            {
                "status": "empty",
                "message": "没有可导出的订单，未生成文件。",
            },
            ensure_ascii=False,
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    file_path = export_dir / f"orders_{timestamp}_{uuid4().hex[:6]}.{file_format}"
    if file_format == "csv":
        _write_csv(file_path, documents)
    else:
        _write_json(file_path, documents)

    return json.dumps(
        {
            "status": "exported",
            "path": str(file_path),
            "count": len(documents),
            "matched_total": matched_total,
            "message": f"已导出 {len(documents)} 条订单到 {file_path}",
        },
        ensure_ascii=False,
    )


EXPORT_TOOLS = [export_orders]
