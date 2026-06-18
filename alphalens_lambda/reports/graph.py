from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from alphalens_lambda.commentary_guardrails import (
    _sanitize_text,
    build_market_data_snapshot,
)
from alphalens_lambda.reports.config import get_report_settings
from alphalens_lambda.reports.formatting import (
    build_sections_text as format_sections_text,
    json_to_readable_string,
)
from alphalens_lambda.reports.schemas import ReportRequest, ReportSection
from alphalens_lambda.reports.services import (
    CerebrasReportService,
    GmailReportService,
    ReportDataService,
)


class ReportState(TypedDict, total=False):
    raw_request: dict[str, Any]
    body: dict[str, Any]
    request: ReportRequest
    question: str
    sections: list[ReportSection]
    email: str | None
    job_id: str | None
    instrument: str
    timeframe: str
    custom_notes: str
    sections_text: str
    news_context: dict[str, Any]
    readable_news: str
    market_context: dict[str, Any]
    base_report: dict[str, Any]
    enriched_report_text: str
    message: dict[str, Any]
    email_html: str
    gmail_status: str
    response: dict[str, Any]


def normalize_request(state: ReportState) -> dict[str, Any]:
    raw_request = state.get("raw_request")
    if not isinstance(raw_request, dict):
        raise ValueError("Request body must be a JSON object")
    body = raw_request.get("body") if isinstance(raw_request.get("body"), dict) else raw_request
    request = ReportRequest.model_validate(body)
    if "reports" not in request.type.lower():
        raise ValueError("Unsupported request type")
    return {
        "body": body,
        "request": request,
        "question": request.question,
        "sections": request.sections,
        "email": request.email,
        "job_id": str(request.job_id) if request.job_id else None,
        "instrument": request.instrument or "Multi-Asset",
        "timeframe": request.timeframe or "1D",
        "custom_notes": request.custom_notes or "",
    }


def build_sections_text(state: ReportState) -> dict[str, str]:
    return {"sections_text": format_sections_text(state.get("sections", []))}


async def fetch_finnhub_news(state: ReportState) -> dict[str, Any]:
    news = await ReportDataService(get_report_settings()).fetch_news()
    return {"news_context": news, "readable_news": json_to_readable_string(news)}


async def fetch_market_context(state: ReportState) -> dict[str, Any]:
    context = await ReportDataService(get_report_settings()).fetch_market_context(
        state["instrument"], state["timeframe"]
    )
    return {"market_context": context}


async def generate_base_report(state: ReportState) -> dict[str, Any]:
    svc = CerebrasReportService(get_report_settings())
    svc._job_id = state.get("job_id")  # for best-effort usage accounting
    report = await svc.generate_base_report(
        question=state["question"],
        sections_text=state["sections_text"],
        news_context=state["news_context"],
        instrument=state["instrument"],
        timeframe=state["timeframe"],
        custom_notes=state["custom_notes"],
    )
    return {"base_report": report}


def _sanitize_report_numbers(text: str, state: ReportState) -> str:
    """Strip any price mention not backed by the verified Twelve Data snapshot.

    Same fact-registry engine the macro commentary path uses. Deterministic, no
    LLM call. Falls back to the original text on any error or if sanitisation
    would blank the report.
    """
    try:
        market_context = state.get("market_context") or {}
        snapshot = build_market_data_snapshot(
            market_context.get("market_data"),
            question=state.get("question"),
            explicit_instrument=state.get("instrument"),
        )
        facts = [fact for fact in snapshot.get("facts", []) if isinstance(fact, dict)]
        instrument = str(state.get("instrument") or "").strip()
        aliases = {instrument.lower()} if instrument else set()
        cleaned, _removed = _sanitize_text(
            text, fact_registry=facts, instrument_aliases=aliases
        )
        return cleaned or text
    except Exception:
        return text


async def enrich_report(state: ReportState) -> dict[str, str]:
    base_text = state["base_report"]["message"]["content"]["content"]
    svc = CerebrasReportService(get_report_settings())
    svc._job_id = state.get("job_id")  # for best-effort usage accounting
    enriched = await svc.enrich_report(base_text, state["market_context"])
    enriched = _sanitize_report_numbers(enriched, state)
    return {"enriched_report_text": enriched}


def normalize_report_envelope(state: ReportState) -> dict[str, Any]:
    citations = state["base_report"].get("message", {}).get("content", {}).get(
        "citations", []
    )
    return {
        "message": {
            "content": {
                "content": state["enriched_report_text"],
                "citations": citations if isinstance(citations, list) else [],
            }
        }
    }


async def build_html_email(state: ReportState) -> dict[str, str]:
    html = await CerebrasReportService(get_report_settings()).build_html(
        state["message"]["content"]["content"]
    )
    return {"email_html": html}


async def send_gmail(state: ReportState) -> dict[str, str]:
    await GmailReportService(get_report_settings()).send_html(
        state.get("email"), state["email_html"]
    )
    return {"gmail_status": "SENT"}


def finalize_response(state: ReportState) -> dict[str, dict[str, Any]]:
    if state.get("gmail_status") != "SENT":
        raise RuntimeError("Gmail delivery did not complete")
    return {
        "response": {
            "job_id": state.get("job_id"),
            "message": "SENT",
            "output": {"base_report": state["email_html"]},
            "report": {"message": state["message"]},
            "gmail_status": "SENT",
        }
    }


def create_report_graph():
    graph = StateGraph(ReportState)
    graph.add_node("normalize_request", normalize_request)
    graph.add_node("build_sections_text", build_sections_text)
    graph.add_node("fetch_finnhub_news", fetch_finnhub_news)
    graph.add_node("fetch_market_context", fetch_market_context)
    graph.add_node("generate_base_report", generate_base_report)
    graph.add_node("enrich_report", enrich_report)
    graph.add_node("normalize_report_envelope", normalize_report_envelope)
    graph.add_node("build_html_email", build_html_email)
    graph.add_node("send_gmail", send_gmail)
    graph.add_node("finalize_response", finalize_response)

    graph.add_edge(START, "normalize_request")
    graph.add_edge("normalize_request", "build_sections_text")
    graph.add_edge("build_sections_text", "fetch_finnhub_news")
    graph.add_edge("fetch_finnhub_news", "fetch_market_context")
    graph.add_edge("fetch_market_context", "generate_base_report")
    graph.add_edge("generate_base_report", "enrich_report")
    graph.add_edge("enrich_report", "normalize_report_envelope")
    graph.add_edge("normalize_report_envelope", "build_html_email")
    graph.add_edge("build_html_email", "send_gmail")
    graph.add_edge("send_gmail", "finalize_response")
    graph.add_edge("finalize_response", END)
    return graph.compile()


report_graph = create_report_graph()
