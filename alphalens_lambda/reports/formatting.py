import html
import json
import re
from typing import Any

from alphalens_lambda.reports.schemas import ReportSection


def build_sections_text(sections: list[ReportSection]) -> str:
    output = "The user requested the following report sections:\n\n"
    for section in sorted(sections, key=lambda item: item.order):
        output += f"Section: {section.title}\n"
        output += f"Description: {section.description}\n"
        if section.user_notes and section.user_notes.strip():
            output += f"User Notes: {section.user_notes}\n"
        output += "\n"
    return output.strip()


def json_to_readable_string(value: Any, indent: int = 0) -> str:
    lines: list[str] = []
    prefix = "  " * indent
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key}:")
                nested = json_to_readable_string(item, indent + 1)
                if nested:
                    lines.append(nested)
            else:
                lines.append(f"{prefix}{key}: {item}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                rendered = json_to_readable_string(item, indent + 1).splitlines()
                if rendered:
                    lines.append(f"{prefix}- {rendered[0].lstrip()}")
                    lines.extend(rendered[1:])
            else:
                lines.append(f"{prefix}- {item}")
    else:
        lines.append(f"{prefix}{value}")
    return "\n".join(lines)


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def extract_report_envelope(raw: str | dict[str, Any]) -> dict[str, Any]:
    parsed = raw if isinstance(raw, dict) else extract_json_object(raw)
    if parsed:
        nested = parsed.get("message", {}).get("content", {})
        content = nested.get("content")
        citations = nested.get("citations", [])
        if isinstance(content, str) and content.strip():
            return {
                "message": {
                    "content": {
                        "content": content.strip(),
                        "citations": citations if isinstance(citations, list) else [],
                    }
                }
            }
        direct = parsed.get("content")
        if isinstance(direct, str) and direct.strip():
            return {
                "message": {
                    "content": {
                        "content": direct.strip(),
                        "citations": parsed.get("citations", []),
                    }
                }
            }
    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=True)
    return {"message": {"content": {"content": text.strip(), "citations": []}}}


def normalize_html(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start_marker = "<html><body>"
    end_marker = "</body></html>"
    start = cleaned.find(start_marker)
    end = cleaned.rfind(end_marker)
    if start == -1 or end == -1:
        raise ValueError("HTML builder did not return the required standalone HTML envelope")
    normalized = cleaned[start : end + len(end_marker)]
    if not normalized.startswith(start_marker) or not normalized.endswith(end_marker):
        raise ValueError("Invalid HTML email envelope")
    return normalized


def _inline_md(text: str) -> str:
    """Escape HTML then convert inline markdown (bold) to tags."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", escaped)
    return escaped


_H2_STYLE = (
    "margin:20px 0 8px;font-size:17px;color:#1a1a1a;"
    "border-bottom:1px solid #e5e5e5;padding-bottom:4px"
)
_H3_STYLE = "margin:14px 0 6px;font-size:15px;color:#333"
_P_STYLE = "margin:0 0 12px;line-height:1.5;color:#222"
_UL_STYLE = "margin:0 0 14px;padding-left:22px"
_LI_STYLE = "margin:0 0 6px;line-height:1.5;color:#222"
_BODY_STYLE = (
    "font-family:Arial,Helvetica,sans-serif;color:#222;max-width:680px;"
    "margin:0 auto;padding:8px"
)


def render_markdown_html(report_text: str) -> str:
    """Deterministically render a markdown-ish report into a Gmail-ready HTML body.

    Handles ``#``/``##``/``###`` and fully-bold lines as headings, ``-``/``*``
    bullets as ``<ul>/<li>``, and inline ``**bold**``/``*italic*``. No LLM call.
    """
    parts: list[str] = []
    list_buffer: list[str] = []

    def flush_list() -> None:
        if list_buffer:
            items = "".join(
                f'<li style="{_LI_STYLE}">{item}</li>' for item in list_buffer
            )
            parts.append(f'<ul style="{_UL_STYLE}">{items}</ul>')
            list_buffer.clear()

    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_list()
            continue
        bullet = re.match(r"^[-*]\s+(.+)$", line)
        hash_h = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        bold_h = re.match(r"^\*\*(.+?)\*\*:?\s*$", line)
        if bullet:
            list_buffer.append(_inline_md(bullet.group(1)))
        elif hash_h:
            flush_list()
            tag, style = (
                ("h2", _H2_STYLE) if len(hash_h.group(1)) <= 2 else ("h3", _H3_STYLE)
            )
            parts.append(f'<{tag} style="{style}">{_inline_md(hash_h.group(2))}</{tag}>')
        elif bold_h:
            flush_list()
            parts.append(f'<h2 style="{_H2_STYLE}">{_inline_md(bold_h.group(1))}</h2>')
        else:
            flush_list()
            parts.append(f'<p style="{_P_STYLE}">{_inline_md(line)}</p>')
    flush_list()
    return f'<html><body style="{_BODY_STYLE}">{"".join(parts)}</body></html>'


def fallback_html(report_text: str) -> str:
    return render_markdown_html(report_text)


def short_error(error: Exception, limit: int = 240) -> str:
    message = str(error).strip() or error.__class__.__name__
    return message[:limit]
