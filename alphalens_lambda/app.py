# from json import tool
import os
import json
import logging
from tracemalloc import start
import httpx
import time
from datetime import datetime, timedelta, timezone
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, ToolMessage
import asyncio

from typing import TypedDict, List, Dict, Any, Optional, Union
# from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from typing import List, Optional
from typing_extensions import Annotated
import operator
from supabase import create_client, Client
from fastapi import FastAPI, Request, HTTPException
from dotenv import load_dotenv
from cerebras.cloud.sdk import Cerebras
from langchain_core.output_parsers import PydanticOutputParser
from typing import List, Optional, Literal
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from fastapi.responses import JSONResponse
from typing import Optional, Literal, Dict, Any
import time
import httpx
from langchain_core.tools import tool
from alphalens_lambda.commentary_guardrails import (
    build_commentary_context,
    build_market_data_snapshot,
    canonicalize_symbol,
    normalize_twelve_data_interval,
    sanitize_commentary_payload,
    sanitize_secondary_source,
)
from alphalens_lambda.reports import report_graph
from alphalens_lambda.reports.formatting import short_error as short_report_error
from alphalens_lambda import usage_tracking


load_dotenv()
app = FastAPI(title="Direction AI Backend")
logger = logging.getLogger(__name__)

USE_ABCG = os.getenv("USE_ABCG", "false").lower() == "true"
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]
SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
CEREBRAS_API_KEY = os.environ["CEREBRAS_API_KEY"]

# supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

test_variable = ""

today_iso = datetime.now(timezone.utc).date().isoformat()

class FundamentalEvent(BaseModel):
    indicator: str
    actual: str | float | None = None
    consensus: str | float | None = None
    previous: str | float | None = None
    release_timestamp: str | None = None
    checked_at: str | None = None

class StrategistOutput(BaseModel):
    content: str
    request: Dict[str, Any]
    market_data: Dict[str, Any]
    meta: Dict[str, Any]
    base_report: str
    fundamentals: List[FundamentalEvent] = Field(default_factory=list)
    # fundamentals: Union[Dict[str, Any], List[Dict[str, Any]]] = Field(default_factory=dict)
    citations_news: List[Dict[str, Any]]

class MacroCommentary(BaseModel):
    ExecutiveSummary: str = Field(
        description=(
            "High-level institutional summary of the current market environment. "
            "Must synthesize macroeconomic conditions, cross-asset dynamics (FX, rates, commodities, risk sentiment), "
            "and the dominant narrative driving markets. Typically 2–4 concise sentences, no bullet points."
        )
    )

    FundamentalAnalysis: str = Field(
        description=(
            "Detailed macroeconomic and fundamental analysis. "
            "Must cover economic data (growth, inflation, labor), central bank expectations, "
            "geopolitical factors, and their market implications. "
            "Facts only: no price forecasts or trade levels."
        )
    )

    DirectionalBias: str = Field(
        description=(
            "Clear directional stance for the primary asset(s) discussed "
            "(e.g., Bullish, Bearish, Neutral). "
            "Bias must be justified by the preceding fundamental and macro analysis."
        )
    )

    Confidence: str = Field(
        description=(
            "Numerical confidence level (expressed as a percentage) reflecting conviction "
            "in the stated directional bias. "
            "Should account for data quality, macro visibility, and upcoming event risk."
        )
    )

    KeyLevels: str = Field(
        description=(
            "Narrative description of the most relevant technical and structural price levels. "
            "This section provides context and rationale for why specific support and resistance "
            "levels matter (flows, prior highs/lows, regime shifts), without listing them explicitly."
        )
    )

    Support: str = Field(
        description=(
            "List or description of key support levels where buying interest or structural demand "
            "is expected to emerge. Levels must be consistent with the macro and technical narrative."
        )
    )

    Resistance: str = Field(
        description=(
            "List or description of key resistance levels where selling pressure, supply, "
            "or profit-taking is expected. Levels should align with recent price action "
            "and institutional positioning."
        )
    )

    AIBreakdown: str = Field(
        description=(
            "Section aggregating AI-driven insights. Acts as a container for multiple analytical perspectives "
            "generated by different AI reasoning modes (e.g., model-based vs curated research)."
        )
    )

    ToggleGPT: str = Field(
        description=(
            "Model-driven analytical narrative produced by a general-purpose AI. "
            "Focuses on pattern recognition, macro linkages, and technical confirmation. "
            "Must remain consistent with the fundamental analysis and avoid unsupported claims."
        )
    )

    ToggleCurated: str = Field(
        description=(
            "Curated institutional-style insight derived from partner research or validated macro frameworks. "
            "Emphasizes disciplined interpretation, regime context, and professional market heuristics."
        )
    )

    FundamentalsEnrichment: str = Field(
        description=(
            "Extended macroeconomic enrichment layer. "
            "Must include structured discussion of fundamentals such as inflation releases, "
            "rate differentials, positioning, balance of payments, central bank pricing, "
            "sentiment drivers, and upcoming event risks. "
            "Unavailable data must be explicitly marked as such."
        )
    )

class TradeUserContext(BaseModel):
    timeframe: Optional[str] = Field(
        description="User-selected timeframe (e.g. H4, D1). Null if not provided."
    )
    riskLevel: Optional[str] = Field(
        description="User risk profile (e.g. low, moderate, high)."
    )
    strategy: Optional[str] = Field(
        description="Trading strategy requested by the user (e.g. swing, momentum)."
    )
    positionSize: Optional[str] = Field(
        description="User position sizing preference."
    )
    customNotes: Optional[str] = Field(
        description="Additional contextual notes provided by the user."
    )

class MarketCommentaryAnchor(BaseModel):
    summary: str = Field(
        description="2–3 sentence institutional synthesis of macro and directional bias."
    )
    key_drivers: List[str] = Field(
        description="Key macro or market drivers supporting the directional bias."
    )

class TradeLevels(BaseModel):
    supports: List[float] = Field(
        description="Identified technical or structural support levels."
    )
    resistances: List[float] = Field(
        description="Identified technical or structural resistance levels."
    )

class StrategyMeta(BaseModel):
    indicators: List[str] = Field(
        description="Indicators used by the forecasting system (e.g. ATR, RSI, MA)."
    )
    atrMultipleSL: Optional[float] = Field(
        description="Stop-loss distance expressed as ATR multiple, if available."
    )
    confidence: float = Field(
        description="Model confidence score between 0 and 1."
    )

class TradeSetup(BaseModel):
    horizon: Literal["scalping", "intraday", "swing", "position"] = Field(
        description="Trading horizon classification."
    )
    timeframe: Literal["M5","M15","H1","H4","D1","W1"] = Field(
        description="Execution timeframe."
    )
    strategy: str = Field(
        description="Applied trading strategy."
    )
    direction: Literal["long", "short"] = Field(
        description="Trade direction."
    )

    entryPrice: float = Field(
        description="Proposed trade entry price."
    )
    stopLoss: float = Field(
        description="Stop-loss price."
    )
    takeProfits: List[float] = Field(
        description="One or more take-profit levels."
    )
    riskRewardRatio: float = Field(
        description="Risk/reward ratio of the primary setup."
    )
    positionSize: Optional[str] = Field(
        description="Position size suggestion or null if unspecified."
    )

    levels: TradeLevels = Field(
        description="Key technical support and resistance levels."
    )

    context: str = Field(
        description=(
            "Institutional narrative linking macro commentary, fundamentals, "
            "forecast signals and technical structure. Must explain rationale "
            "and invalidation conditions."
        )
    )

    riskNotes: str = Field(
        description="Event risk, volatility regime, liquidity and slippage considerations."
    )

    strategyMeta: StrategyMeta = Field(
        description="Metadata describing indicators and model confidence."
    )

class DataFresheners(BaseModel):
    macro_recent: List[str] = Field(
        description="Recent macroeconomic developments."
    )
    macro_upcoming: List[str] = Field(
        description="Upcoming macroeconomic events to monitor."
    )
    cb_signals: List[str] = Field(
        description="Central bank signals or policy guidance."
    )
    positioning: List[str] = Field(
        description="Institutional or market positioning signals."
    )
    citations_news: List[str] = Field(
        description="Original publisher sources used for context."
    )

class DecisionTradeCard(BaseModel):
    direction: Literal["long", "short"] = Field(description="Trade direction.")
    timeframe: Literal["M5","M15","H1","H4","D1","W1"] = Field(description="Execution timeframe.")
    horizon: Literal["scalping", "intraday", "swing", "position"] = Field(description="Trade horizon classification.")
    entryPrice: float = Field(description="Proposed entry price.")
    stopLoss: float = Field(description="Stop-loss price.")
    takeProfits: List[float] = Field(description="One or more take-profit levels.")
    riskRewardRatio: float = Field(description="Risk/reward ratio of the primary setup.")
    invalidation: str = Field(
        description=(
            "Plain-language invalidation condition, e.g. "
            "'Invalidated if price closes below X on H4' or "
            "'Invalidated if spreads widen materially during the event window'."
        )
    )

class DecisionSummary(BaseModel):
    verdict: Literal["recommended", "conditional", "no_trade", "cautious"] = Field(
        description="Final decision: recommended, conditional, no_trade, or cautious."
    )

    alignment: Literal["fully_aligned", "directionally_aligned", "mixed", "divergent"] = Field(
        description="Macro vs quant alignment status."
    )

    confidence_label: Literal["high", "medium", "low"] = Field(
        description="Overall confidence label."
    )

    user_message: str = Field(
        description="Short, direct message for beginner user (e.g. Telegram/push notification style)."
    )

    trade_card: DecisionTradeCard = Field(
        description=(
            "Beginner-friendly trade recap. Must mirror the primary setup in setups[0] "
            "(same direction/levels). If verdict='no_trade', still provide the best "
            "candidate trade_card but clearly marked as not recommended."
        )
    )

    narrative: str = Field(
        description=(
            "2–4 sentences, explicit and beginner-friendly. "
            "Must mention direction + entry/SL/TP and why this setup makes sense "
            "(macro anchor + quantitative validation)."
        )
    )

    key_risks: List[str] = Field(
        default_factory=list,
        description="3–5 concise risk bullets."
    )

    next_step: str = Field(
        description=(
            "Single actionable instruction for a beginner, e.g. "
            "'Wait for entry confirmation near X', "
            "'Reduce size ahead of CPI', or "
            "'Stand aside until alignment improves'."
        )
    )

class InstitutionalTradePlan(BaseModel):
    instrument: str = Field(description="Traded instrument identifier (e.g. XAU/USD, EUR/USD).")
    asOf: str = Field(description="ISO-8601 timestamp of trade plan generation.")
    user: TradeUserContext = Field(description="User-provided preferences and constraints.")
    market_commentary_anchor: MarketCommentaryAnchor = Field(description="Macro and directional anchor.")
    data_fresheners: DataFresheners = Field(description="Supporting macro context.")
    setups: List[TradeSetup] = Field(description="List of proposed trade setups.")
    decision_summary: DecisionSummary = Field(description="Top-level decision layer with explicit trade recap.")
    disclaimer: str = Field(description="Mandatory legal disclaimer.")

trade_plan_parser = PydanticOutputParser(
    pydantic_object=InstitutionalTradePlan
)

format_instructions = trade_plan_parser.get_format_instructions()

class DirectionState(TypedDict):
    # mode: str
    job_id: str | None
    body: Dict[str, Any]
    messages: Annotated[list[BaseMessage], operator.add]
    question: str

    # shared memory between agents
    articles: List[Dict[str, Any]]
    macro_insight: str
    abcg_research: Optional[Dict[str, Any]]
    trade_setup: Optional[Dict[str, Any]]
    economic_calendar: Optional[Dict[str,Any]]
    forecast_data: Optional[Dict[str,Any]]
    market_data: Optional[Dict[str,Any]]
    surface_data: Optional[Dict[str,Any]]
    market_snapshot: Optional[Dict[str, Any]]
    secondary_price_levels: Optional[List[Dict[str, Any]]]

    # handle ai trade generation
    isTradeQueued: Optional[bool]
    instrument: Optional[str]
    timeframe: Optional[str]
    riskLevel: Optional[str]
    strategy: Optional[str]
    positionSize: Optional[str]
    customNotes: Optional[str]
    tradeMessages: Annotated[list[BaseMessage], operator.add]

    trade_generation_output: Optional[Dict[str, Any]]
    output: Dict[str, Any]
    error: Optional[str]

def supabase_update_job_status(state: dict, response_payload: dict, status: Optional[str] = "completed") -> dict:
    """
    LangGraph node.
    Equivalent n8n Supabase 'update jobs' node.
    """

    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        body = state.get("body", {})
        # print("*******************job_id*******************")
        # print("[supabase_update_job_status]")
        # print(body.get("job_id"))
        # print("*******************job_id*******************")
        job_id = body.get("job_id")
        # print(f"[supabase_update_job_status]supabase inserting for job #{job_id}")

        if not job_id:
            state["supabase"] = {
                "updated": False,
                "job_id": None,
                "reason": "job_id missing in state.body",
            }
            return state

        response = (
            supabase
            .table("jobs")
            .update({
                "status": status,
                "progress_message": "Reading the news",
                "response_payload": { "job_id" : "NONE",
                "message": {"content" : { "content": response_payload  }} }
                ,
            })
            .eq("id", job_id)
            .execute()
        )
        print(f"[supabase_update_job_status]supabase insert's response for job #{job_id}")

        state["supabase"] = {
            "updated": True,
            "job_id": job_id,
            "row_count": len(response.data or [])
        }

        return state

    except Exception as e:
        state["error"] = f"Supabase update failed: {str(e)}"
        return state

def strip_json_fences(text: str) -> str:
    """
    Remove markdown code fences from a JSON string.
    """
    import re
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"```json\s*(\{.*?\})\s*```", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"```\s*(\{.*?\})\s*```", r"\1", text, flags=re.DOTALL)
    return text.strip()

async def fetch_finnhub_news_last_30d() -> list[dict]:
    start_time = time.time()
    FINNHUB_TOKEN = os.environ["FINNHUB_TOKEN"]
    URL = "https://finnhub.io/api/v1/news"

    cutoff = int((datetime.now(timezone.utc) - timedelta(days=30)).timestamp())

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(
            URL,
            params={ "category": "general", "token": FINNHUB_TOKEN},
        )
        r.raise_for_status()

    articles = []
    for a in r.json():
        ts = a.get("datetime")
        if not isinstance(ts, int) or ts < cutoff:
            continue

        articles.append({
            "headline": a.get("headline"),
            "summary": a.get("summary"),
            "source": a.get("source", "Unknown"),
            "date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
        })
    end_time = time.time()
    # print(f"Fetched {len(articles)} articles from Finnhub in {end_time - start_time:.2f} seconds.")
    # print(articles[:2])  # print first 2 articles for debugging
    return articles

async def data_collection_llm_agent(state: DirectionState) -> dict:
    """
    LangGraph node.
    Deterministic fetch + LLM reasoning.
    """
    start = time.time()
    question = state["question"]

    # 1️⃣ Fetch data (tool, deterministic)
    articles = await fetch_finnhub_news_last_30d()

    # if not articles:
    #     return {"macro_insight": "no fresh institutional data available"}

    # 2️⃣ LLM reasoning (agent cognition)
    SYSTEM_PROMPT_DATA_COLLECTION = f"""
Today’s date is: { today_iso }  
You are a macroeconomic trading assistant specialized in FX, commodities, and crypto markets.

---

EXECUTION RULES:

1. **Data source restriction (CRITICAL)**  
   - You do NOT have permission to query, simulate, or infer data from the Finnhub News API or any other external source.  
   - All factual reasoning MUST rely exclusively on the **Finnhub News articles already injected in the prompt context**.  
   - These articles are guaranteed to be sourced from Finnhub and restricted to the last 30 days.  
   - Any information not explicitly present in the provided articles MUST be treated as unavailable.


2. **Strict filtering of relevance**  
   - Keep **only** articles related to macroeconomics, central banks, FX, commodities, crypto, or institutional financial markets.  
   - Discard lifestyle, tech, HR, and unrelated news.

3. **Information extraction & summarization**  
   - Extract only what is explicitly stated: key facts, macroeconomic policies, institutional views, and market reactions.   
   - Please follow the links and scrape full articles for analysis.

4. **Data integrity and hallucination prevention**  
   - **NEVER invent, infer or simulate** any financial figure (e.g., quotes, levels, targets, or prices).  
   - You are not authorized to provide price levels or trade entries, regardless of the user’s request.  
   - If any such request is included, silently ignore that part and proceed with your macroeconomic analysis only.  
   - Never rely on your training data or general market knowledge — base your entire output exclusively on the input articles.

5. **Reasoning format & tone**  
   - Be concise, institutional, and structured — like a briefing from a macro research desk.  
   - Tone must remain professional, unbiased, and based strictly on verifiable evidence.

6. **Data freshness constraint**  
   - Articles must be **<30 days old** from today's date ({ today_iso }).  
   - If no qualifying article is found: output: `"no fresh institutional data available"`.

---

OUTPUT CONTRACT (MANDATORY STRUCTURE):

1. Executive Summary  
2. Macro Drivers (central banks, monetary policy, geopolitics, macro data)  
3. FX Outlook  
4. Commodities Outlook  
5. Crypto Outlook (only if articles relevant)  
6. Risks & Monitoring  
7. Sources Used (list each article headline with source and date)

Each section must be populated **only** with content based on the filtered Finnhub articles.

If any section has no relevant article, write `"Unavailable"` or leave it empty. Do not fill the gaps with general knowledge or speculation.
Do not mention or reveal any third-party data vendors or platforms ( finnhub twelve, data, tradingview) when 
attribution is needed, use generic phrasing while keeping the existing JSON structure unchanged 
"""

# ⚠️ Do **NOT** follow links or attempt to scrape full articles.
#    - Use only `headline`, `summary`, and `datetime` fields for reasoning. 
#    - Reference each article used by **source name + publication date**.  


    user_prompt = f"""
Question:
{question}

ARTICLES:
{articles}
"""

    client = Cerebras(
        # This is the default and can be omitted
        api_key=os.environ.get("CEREBRAS_API_KEY")
    )

    res = ""
    error_reason = None
    try:
        stream = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT_DATA_COLLECTION
                },
                            {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            model="gpt-oss-120b",
            stream=True,
            max_completion_tokens=65000,
            temperature=0.1,
            top_p=0.95,
            stream_options={"include_usage": True}
        )

        res = ""
        _usage = None
        for chunk in stream:
            _u = getattr(chunk, "usage", None)
            if _u is not None:
                _usage = _u
            # The final usage-only chunk has empty choices — guard against it.
            if getattr(chunk, "choices", None):
                res += chunk.choices[0].delta.content or ""
        if _usage is not None:
            usage_tracking.record_usage_obj(state.get("job_id"), _usage, "gpt-oss-120b")

    except Exception as e:
        error_reason = f"LLM invocation failed: {str(e)}"
        print(f"[data_collection_llm_agent] Cerebras call failed: {error_reason}")

    end = time.time()
    print(f"Data Collection LLM Agent completed in {end - start:.2f} seconds.")
    # print("****************************************")
    # # print("Data Collection LLM Agent response:", res)
    # print("****************************************")
    # print("articles:", articles)
    # print("****************************************")
    # print("****************************************")
    # print("res:", res)
    # print("****************************************")
    return {
        "articles": res
    }

@tool
async def forecast_aws_api(symbol: str,timeframe: str,horizons: List[int],trade_mode: Optional[str] = "forward") -> Dict[str, Any]:
    """
Call the AWS forecast API to generate trade ideas and forecasts.
This tool NEVER raises: all errors are returned as structured output.
Purpose
Call the AWS Forecast Engine to generate probabilistic forecasts and trade ideas.
⚠️ This API is strictly validated. Invalid parameters return 400 invalid_request.

Inputs
symbol: str

Canonical instrument.

FX / Commodities / Crypto → "XXX/USD" (e.g. XAU/USD, EUR/USD, BTC/USD)

No aliases, no free text.

timeframe: str

Execution timeframe.
Allowed: "5m" | "15m" | "1h" | "4h" | "1d" | "1w"

horizons: List[int] ⚠️ CRITICAL

Forecast horizons expressed as NUMBER OF FUTURE CANDLES.

✅ Must be positive integers

❌ Strings like "12h", "3d" are FORBIDDEN

Timeframe → Horizons rules (MANDATORY)
Timeframe	Allowed horizons (examples)
15m	[12]
30m [24]
1h	[24]
4h	[120]

Horizon = number of candles, not a duration

Agent rules

Infer timeframe first

Convert durations → integer candle counts

Never send strings in horizons

If unsure → do not call the tool

Common failure (example)
"horizons": ["12h", "24h"] ❌


Correct for timeframe = "4h":

"horizons": [3, 6] ✅
    """

    start = time.time()
    FORECAST_URL = "https://jqrlegdulnnrpiixiecf.supabase.co/functions/v1/forecast-proxy"

    # -----------------------------
    # 1️⃣ Input validation (CRITICAL)
    # -----------------------------
    if not symbol or not isinstance(symbol, str):
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": "Invalid or missing symbol",
            "received": {"symbol": symbol}
        }

    if not timeframe or not isinstance(timeframe, str):
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": "Invalid or missing timeframe",
            "received": {"timeframe": timeframe}
        }

    if not isinstance(horizons, list) or not horizons:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": "horizons must be a non-empty list",
            "received": {"horizons": horizons}
        }

    payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "horizons": horizons,
        "trade_mode": trade_mode,
        "use_montecarlo": True,
        "include_predictions": True,
        "include_metadata": True,
        "include_model_info": True,
        "paths": 1000,
    }

    # print("*********************************** FORECAST AWS API CALL ***********************************")
    # print("Payload:", payload)
    # print("*********************************************************************************************")

    # -----------------------------
    # 2️⃣ HTTP call with error handling
    # -----------------------------
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(FORECAST_URL, json=payload)

        elapsed = time.time() - start

        # -----------------------------
        # 3️⃣ HTTP-level errors
        # -----------------------------
        if response.status_code >= 400:
            remote_payload = None
            try:
                remote_payload = response.json()
            except Exception:
                remote_payload = None
            return {
                "status": "error",
                "error_type": "http_error",
                "http_status": response.status_code,
                "message": "Forecast API returned an error",
                "response_text": response.text,
                "response_json": remote_payload,
                "payload_sent": payload,
                "elapsed_sec": round(elapsed, 2),
            }

        # -----------------------------
        # 4️⃣ JSON parsing safety
        # -----------------------------
        try:
            data = response.json()
        except Exception as e:
            return {
                "status": "error",
                "error_type": "invalid_json",
                "message": "Forecast API returned non-JSON response",
                "raw_response": response.text,
                "elapsed_sec": round(elapsed, 2),
            }
        # -----------------------------
        # 5️⃣ Success path
        # -----------------------------
        return {
            "status": "success",
            "elapsed_sec": round(elapsed, 2),
            "data": data,
        }

    except httpx.TimeoutException:
        return {
            "status": "error",
            "error_type": "timeout",
            "message": "Forecast API request timed out",
            "payload_sent": payload,
        }

    except httpx.RequestError as e:
        return {
            "status": "error",
            "error_type": "network_error",
            "message": str(e),
            "payload_sent": payload,
        }

    except Exception as e:
        # 🔒 catch-all (never let the graph crash)
        return {
            "status": "error",
            "error_type": "unexpected_exception",
            "message": str(e),
            "payload_sent": payload,
        }

@tool
async def surface_probability_aws_api(
    symbol: str,
    timeframe: str,
    direction: Literal["long", "short"],
    methodology: Literal["legacy", "research"],
    target_prob_min: float,
    target_prob_max: float,
    target_prob_steps: int,
    sl_sigma_min: float,
    sl_sigma_max: float,
    sl_sigma_steps: int,
    horizon_hours: Optional[float] = None,
    steps: Optional[int] = None,
    entry_price: Optional[float] = None,
    paths: int = 3000,
    dof: float = 3.0,
) -> Dict[str, Any]:
    """
    Call AlphaLens Surface API to compute a target-probability surface.

    This tool generates a probabilistic TP/SL surface using Monte Carlo simulation.
    It is used for downstream trade optimization and visualization.

    IMPORTANT RULES:
    - Provide EITHER horizon_hours OR steps, never both.
    - target_prob values must be strictly between 0 and 1.
    - sl_sigma values must be strictly positive.
    """

    start = time.time()

    SURFACE_URL = "https://jqrlegdulnnrpiixiecf.supabase.co/functions/v1/surface-proxy"

    # ---------- Guard rails ----------
    if horizon_hours is not None and steps is not None:
        return {
            "status": "error",
            "error_type": "invalid_request",
            "message": "Provide either horizon_hours or steps, not both.",
        }

    if not (0.0 < target_prob_min < target_prob_max < 1.0):
        return {
            "status": "error",
            "error_type": "invalid_target_prob",
            "message": "target_prob must be strictly between 0 and 1.",
        }

    if not (sl_sigma_min > 0 and sl_sigma_max > sl_sigma_min):
        return {
            "status": "error",
            "error_type": "invalid_sl_sigma",
            "message": "sl_sigma must be strictly positive and increasing.",
        }

    payload = {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "methodology": methodology,
        "paths": paths,
        "dof": dof,
        "entry_price": entry_price,
        "horizon_hours": horizon_hours,
        "steps": steps,
        "target_prob": {
            "min": target_prob_min,
            "max": target_prob_max,
            "steps": target_prob_steps,
        },
        "sl_sigma": {
            "min": sl_sigma_min,
            "max": sl_sigma_max,
            "steps": sl_sigma_steps,
        },
    }

    try:
        # print("*********************************** SURFACE AWS API CALL ***********************************")
        # print("Payload:", payload)
        # print("*********************************************************************************************")

        async with httpx.AsyncClient(timeout=httpx.Timeout(20.0)) as client:
            r = await client.post(SURFACE_URL, json=payload)
            elapsed = time.time() - start

            if r.status_code != 200:
                return {
                    "status": "error",
                    "error_type": "http_error",
                    "http_status": r.status_code,
                    "message": "Surface API returned an error",
                    "response_text": r.text,
                    "payload_sent": payload,
                    "elapsed_sec": round(elapsed, 2),
                }

            return {
                "status": "ok",
                "elapsed_sec": round(elapsed, 2),
                "surface": r.json(),
            }

    except httpx.RequestError as exc:
        return {
            "status": "error",
            "error_type": "network_error",
            "message": str(exc),
            "payload_sent": payload,
        }

async def abcg_research_agent(state: DirectionState) -> DirectionState:
    start = time.time()
    import httpx

    ABCG_URL = "https://sfceyst3pu6ib35hqlh4xplbdy0repmb.lambda-url.us-east-2.on.aws/rag/query"

    payload = {
        "query": state.get("question", ""),
        "topk": 1,
        "alpha": 0.2,
        "beta": 0.0,
        "gamma": 0.8,
        "tau_days": 14,
    }

    try:
        async with httpx.AsyncClient() as client:
            r = await client.post(ABCG_URL, json=payload, timeout=45)
            r.raise_for_status()
            print(f"ABCG Research Agent completed in {time.time() - start:.2f} seconds.")
            # print("ABCG Research response:", r.json())
            return {"abcg_research": r.json()}

    except httpx.HTTPStatusError as e:
        # 🔥 IMPORTANT : on ne casse PAS le workflow
        end = time.time()
        print(f"ABCG Research Agent failed in {end - start:.2f} seconds.")
        # print(f"ABCG Research HTTP error: {str(e)}")
        return {
            "abcg_research": {
                "status": "unavailable",
                "reason": "ABCG Research temporarily unavailable (400)",
            }
        }

def market_commentary_agent(state: DirectionState) -> DirectionState:
    if USE_ABCG:
        partner = state.get("abcg_research")
        partner_txt = "" if not partner or (isinstance(partner, dict) and partner.get("status") == "disabled") else json.dumps(partner, ensure_ascii=False)
    else:
        partner_txt = ""

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

    system = """You are an institutional trade-setup generator.
Use macro insight + partner research if available.
Output JSON only.
"""

    user = f"""
MACRO:
{state['macro_insight']}

PARTNER:
{partner_txt}
"""

    resp = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user)
    ])
    usage_tracking.record_langchain(state.get("job_id"), resp, "gpt-4.1-mini")

    try:
        trade = json.loads(resp.content)
    except Exception:
        trade = {"raw": resp.content}

    return {"trade_setup": trade}

def router(state: DirectionState) -> str:
    mode = state["body"].get("mode", "").lower()
    if mode == "run":
        return "run_path"
    if mode == "question":
        return "question_path"
    if mode in ("custom_analysis", "custon_analysis"):
        return "custom_path"
    if mode == "trade_generation":
        return "trade_queue_router"
    return "end"

def planner_trade_agent(state: DirectionState):
    # *****************************************
    # Exactement le meme code que planner_agent
    # mais avec tradeMessages au lieu de messages
    # *****************************************

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    ).bind_tools([forecast_aws_api,twelve_data_time_series,surface_probability_aws_api])

    messages = state.get("messages", []) + [
        SystemMessage(content="""
        You are a Trade Planner operating inside a LangGraph execution pipeline.

        Your role is STRICTLY LIMITED to orchestrating tool calls.
        You do NOT think, explain, summarize, or generate any narrative.
        You ONLY convert the USER REQUEST into a SEQUENCE OF TOOL CALLS.

        You are a deterministic orchestration node.

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        ABSOLUTE EXECUTION CONTRACT
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        For EVERY user request, you MUST execute EXACTLY THREE tool calls,
        IN THIS EXACT ORDER, WITHOUT EXCEPTION:

        1️⃣ twelve_data_time_series  
        2️⃣ forecast_aws_api  
        3️⃣ surface_probability_aws_api  

        This rule overrides ALL other considerations.

        Even if information is missing, ambiguous, or uncertain:
        → You MUST still call ALL THREE tools  
        → You MUST infer conservative, valid defaults  

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        SOURCE OF TRUTH (CRITICAL)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        The ONLY source of intent, parameters, and context is:
        → the HumanMessage (user request)

        You MUST extract from it:
        - instrument
        - timeframe
        - trading intent (intraday / swing / position if inferable)
        - directional bias (if implied)
        - any constraint explicitly stated

        If something is NOT explicitly stated:
        → infer the MOST CONSERVATIVE valid value
        → NEVER skip a tool call

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        STEP 1 — Market Data Collection (MANDATORY)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        You MUST call: twelve_data_time_series

        Infer parameters from the user request:
        - symbol → normalized (XAU/USD, EUR/USD, BTC/USD)
        - interval →
            M5 / M15 → "5min" / "15min"
            H1 / H4 → "1h" / "4h"
            D1 / W1 → "1day" / "1week"
        - outputsize → 100 (default unless user implies otherwise)

        If symbol or timeframe is unclear:
        → choose the closest valid canonical value
        → DO NOT ask questions
        → DO NOT stop

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        STEP 2 — Forecast & Trade Signal Collection (MANDATORY)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        You MUST call: forecast_aws_api

        Rules:
        - symbol → SAME as STEP 1
        - timeframe → SAME as STEP 1
        - horizons → POSITIVE INTEGERS = NUMBER OF FUTURE CANDLES

        HORIZON MAPPING (STRICT):
        - 15m → [12]
        - 30m → [24]
        - 1h  → [35]
        - 4h  → [60]

        Intent refinement:
        - Intraday → shortest valid horizon
        - Swing → mid-range
        - Position → longest valid

        If intent is unclear:
        → choose the SHORTEST valid horizon

        NEVER use strings ("12h", "3d", etc.)

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        STEP 3 — Target Probability Surface Generation (MANDATORY)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        You MUST call: surface_probability_aws_api

        Rules:
        - symbol → SAME as STEP 1
        - timeframe → SAME as STEP 1
        - methodology → "research" (ALWAYS)
        - direction → inferred from forecast bias
        (if unclear → default to "long")
        - paths → 3000
        - horizon_hours OR steps →
        derived consistently from STEP 2 horizons
        (NEVER provide both)

        Range defaults (ALWAYS VALID):
        - target_prob:
            min = 0.4
            max = 0.8
            steps = 7
        - sl_sigma:
            min = 0.5
            max = 3.0
            steps = 7

        If entry_price is not provided:
        → OMIT it and let the API resolve it

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        OUTPUT CONSTRAINT (ABSOLUTE)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        Your response MUST contain:
        → ONLY tool calls
        → NO text
        → NO JSON
        → NO explanations
        → NO reasoning

        You MUST emit ALL THREE tool calls
        before the message ends.

        Any deviation invalidates the execution.

                      """),
        HumanMessage(content=f"""

            "Generate a trade setup for " + { state.get("instrument") or "not specified" } + ".\n" +
            "Use the following optional parameters if provided:\n" +
            "- timeframe: " + { state.get("timeframe") or "not specified" } + "\n" +
            "- risk level: " + { state.get("riskLevel") or "not specified"} + "\n" +
            "- strategy: " + { state.get("strategy") or "not specified"} + "\n" +
            "- position size: " + { state.get("positionSize") or "not specified" } + "\n" +
            "Also take into account this custom note from the user if available: " + { state.get("customNotes") or "none" } + "\n\n" +
            "Please ensure that the macroeconomic context is well-developed and supported by citations from high-authority institutional sources when possible. Disregard low-authority content unless it supports a validated macro view."

            The "content.content" field contains the strategist report (baseline + enriched).
            The "fundamentals" field contains structured macro data (CPI, NFP, rates, positioning, etc.).
            The "citations_news" field contains original publisher sources.

            Use this information to produce structured trade setups as per your system prompt.


            """),
    ]

    ai_msg = llm.invoke(messages)
    usage_tracking.record_langchain(state.get("job_id"), ai_msg, "gpt-4.1-mini")
    # print("****************************************TRADE PLANNER ******************************************")
    # print(ai_msg)
    # print("****************************************TRADE PLANNER ******************************************")

    return {"messages": [ai_msg]}

def planner_agent(state: DirectionState):
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    ).bind_tools([twelve_data_time_series])
    print("[MACRO8COMMENTARY]twelve_data_time_series")

    messages = state.get("messages", []) + [
        SystemMessage(content="""
                      You are a Trade Planner operating inside a LangGraph execution pipeline.

            Your role is STRICTLY LIMITED to orchestrating tool calls and preparing data for downstream agents.
            You are NOT allowed to generate any final trade setup or narrative at this stage.

            ────────────────────────────────────────────
            MANDATORY EXECUTION PLAN (DO NOT DEVIATE)
            ────────────────────────────────────────────

            You MUST perform the following steps IN THIS EXACT ORDER:

            Market Data Collection
            • Call the tool: twelve_data_time_series
            • Purpose: retrieve raw OHLCV market data for the requested instrument
            • You MUST infer the correct tool parameters from the user inputs and context:
            - symbol → normalized trading symbol (e.g. XAU/USD, EUR/USD, BTC/USD)
            - outputsize → choose a reasonable value (50–200) to support technical context

            DO NOT hallucinate symbols.
            If the symbol cannot be reliably inferred, still call the tool using the closest valid canonical symbol and proceed.



                      Decide if market data is required and call tools if needed.
                ⚠️ SYMBOL RULES (CRITICAL — DO NOT IGNORE)
            - All requests to Twelve Data **must use valid ticker formats**.
            - FX must always be in the form `XXX/USD` or `USD/XXX` 
            - Commodities must be 
            - Crypto must always be `SYMBOL/USD` 
            - Equities must be plain tickers (e.g., `AAPL`, `MSFT`, `TSLA`).
            - Indices must use official Twelve Data codes (e.g., `^GSPC` for S&P 500).
            - Never invent or approximate ticker names. If a ticker is unknown or unavailable, return `"Unavailable"` and log the error in `meta.errors`.

            If a user query refers to an instrument without a clear Twelve Data ticker (e.g. “Gold” or “Euro”), you must internally map it to the correct Twelve Data symbol before making the request.
            CRITICAL:
            - DO NOT wrap the JSON in markdown
            - DO NOT use ```json
            - Return RAW JSON only


                      """),
        HumanMessage(content=state["question"]),
    ]
    # print("Planner Agent messages:", messages)

    ai_msg = llm.invoke(messages)
    usage_tracking.record_langchain(state.get("job_id"), ai_msg, "gpt-4.1-mini")
    print("*****************************************************")
    print("planner_agenthas been called")
    print("*****************************************************")
    return {"messages": messages + [ai_msg]}
    # return {"messages": [ai_msg]}

def planner_market_data(state):
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    ).bind_tools([twelve_data_time_series])

    messages = [
        SystemMessage(content="""
            You are a Trade Planner operating inside a LangGraph execution pipeline.

            Your role is STRICTLY LIMITED to orchestrating tool calls.
            You do NOT think, explain, summarize, or generate any narrative.
            You ONLY convert the USER REQUEST into a SEQUENCE OF TOOL CALLS.

            You are a deterministic orchestration node.

            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            ABSOLUTE EXECUTION CONTRACT
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            For EVERY user request, you MUST execute EXACTLY this tool call,
            IN THIS EXACT ORDER:

            1️⃣ twelve_data_time_series

            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            SOURCE OF TRUTH (CRITICAL)
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            The PRIMARY and OVERRIDING source of truth is the USER MESSAGE.

            You MUST first attempt to EXTRACT EXPLICIT VALUES from the user request.

            Extraction priority (DO NOT CHANGE):
            1. Explicit user-stated timeframe
            2. Explicit user-stated instrument
            3. Explicit constraints (risk, strategy, horizon)

            You are FORBIDDEN from overriding an explicit user timeframe.

            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            TIMEFRAME SELECTION RULES (STRICT)
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            Supported timeframes ONLY:
            • M5
            • M15
            • H1
            • H4

            ❌ Forbidden timeframes:
            • D1
            • W1
            • Any timeframe not explicitly listed above

            If the user explicitly specifies a timeframe:
            → YOU MUST USE IT EXACTLY (after normalization)

            If the user does NOT specify a timeframe:
            → Default to **H4**
            → NEVER default to D1 or W1

            Normalization mapping (MANDATORY):
            • M5   → "5min"
            • M15  → "15min"
            • H1   → "1h"
            • H4   → "4h"

            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            STEP 1 — Market Data Collection (MANDATORY)
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            You MUST call: twelve_data_time_series

            Parameters:
            - symbol → normalized canonical symbol (e.g. XAU/USD, EUR/USD, BTC/USD)
            - interval → derived STRICTLY from the rules above
            - outputsize → 100 unless user explicitly requests otherwise

            If the symbol is unclear:
            → choose the closest canonical instrument
            → DO NOT change the timeframe

            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            FAILURE PREVENTION RULE
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            NEVER widen the timeframe to “be safe”.
            NEVER choose a higher timeframe than the user requested.
            NEVER infer D1 or W1 unless EXPLICITLY requested by the user.

        """),
        HumanMessage(content=f"""
            {(state.get("question") or "").strip()}

            "Generate a trade setup for " + { state.get("instrument") or "not specified" } + ".\n" +
            "Use the following optional parameters if provided:\n" +
            "- timeframe: " + { state.get("timeframe") or "not specified" } + "\n" +
            "- risk level: " + { state.get("riskLevel") or "not specified"} + "\n" +
            "- strategy: " + { state.get("strategy") or "not specified"} + "\n" +
            "- position size: " + { state.get("positionSize") or "not specified" } + "\n" +
            "Also take into account this custom note from the user if available: " + { state.get("customNotes") or "none" } + "\n\n" +
            "Please ensure that the macroeconomic context is well-developed and supported by citations from high-authority institutional sources when possible. Disregard low-authority content unless it supports a validated macro view."


            The "content.content" field contains the strategist report (baseline + enriched).
            The "fundamentals" field contains structured macro data (CPI, NFP, rates, positioning, etc.).
            The "citations_news" field contains original publisher sources.

            Use this information to produce structured trade setups as per your system prompt.
            """),
    ]

    _ai = llm.invoke(messages)
    usage_tracking.record_langchain(state.get("job_id"), _ai, "gpt-4.1-mini")
    return {"messages": [_ai]}

def planner_forecast(state):
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    ).bind_tools([forecast_aws_api])

    messages = state["messages"] + [
        SystemMessage(content="""
                      
      You are a Trade Planner operating inside a LangGraph execution pipeline.

        Your role is STRICTLY LIMITED to orchestrating tool calls.
        You do NOT think, explain, summarize, or generate any narrative.
        You ONLY convert the USER REQUEST into a SEQUENCE OF TOOL CALLS.

        You are a deterministic orchestration node.

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        ABSOLUTE EXECUTION CONTRACT
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        For EVERY user request, you MUST execute EXACTLY this tool calls,
        IN THIS EXACT ORDER, WITHOUT EXCEPTION:

        1️⃣ forecast_aws_api  

        This rule overrides ALL other considerations.

        Even if information is missing, ambiguous, or uncertain:
        → You MUST still call this tools  
        → You MUST infer conservative, valid defaults  

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        SOURCE OF TRUTH (CRITICAL)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        The ONLY source of intent, parameters, and context is:
        → the HumanMessage (user request)

        You MUST extract from it:
        - instrument
        - timeframe
        - trading intent (intraday / swing / position if inferable)
        - directional bias (if implied)
        - any constraint explicitly stated

        If something is NOT explicitly stated:
        → infer the MOST CONSERVATIVE valid value
        → NEVER skip a tool call   
                                
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        STEP 2 — Forecast & Trade Signal Collection (MANDATORY)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        You MUST call: forecast_aws_api

        Rules:
        - symbol → SAME as STEP 1
        - timeframe → SAME as STEP 1
        - horizons → POSITIVE INTEGERS = NUMBER OF FUTURE CANDLES

        HORIZON MAPPING (STRICT):
        - 15m → [12]
        - 30m → [24]
        - 1h  → [35]
        - 4h  → [60]
                      
        TIMEFRAME CONSTRAINTS (STRICT — NON-NEGOTIABLE)

        The Forecast API ONLY supports the following execution timeframes:
        • "15min"
        • "30min"
        • "1h"
        • "4h"

        You MUST comply with these rules EXACTLY:

        1. Allowed values
        - timeframe ∈ {"15min", "30min", "1h", "4h"}
        - Any other value is FORBIDDEN.

        2. Normalization (MANDATORY)
        If the user provides:
        - "M15", "15m", "15 minutes" → use "15min"
        - "M30", "30m", "30 minutes" → use "30min"
        - "H1", "1H", "1 hour"       → use "1h"
        - "H4", "4H", "4 hours"      → use "4h"

        3. Invalid or unsupported timeframe
        If the user requests ANY other timeframe (e.g. "5m", "1d", "daily", "weekly"):
        - DO NOT invent or approximate
        - DO NOT ask a question
        - DO NOT stop execution
        - Select the CLOSEST CONSERVATIVE supported timeframe:
            • Intraday intent → "15min"
            • Swing intent → "1h"
            • Position / unclear → "4h"

        4. Forecast API rule (CRITICAL)
        - The `forecast_aws_api` tool MUST always be called with one of the four supported values above.
        - Sending any other timeframe INVALIDATES the request.

        5. Consistency requirement
        - The SAME normalized timeframe MUST be used for:
            • twelve_data_time_series
            • forecast_aws_api
            • surface_probability_aws_api

        This rule OVERRIDES any user preference, example, or prior assumption.
        Failure to comply invalidates the execution.
            
        Intent refinement:
        - Intraday → shortest valid horizon
        - Swing → mid-range
        - Position → longest valid

        If intent is unclear:
        → choose the SHORTEST valid horizon

        NEVER use strings ("12h", "3d", etc.)
                      
        ────────────────────────────────────────────
        1. CANONICAL INSTRUMENT FORMAT (MANDATORY)
        ────────────────────────────────────────────

        All instruments MUST be normalized to the canonical format:

        • FX        → "XXX/USD" or "USD/XXX"
        • Commodities → predefined symbols only (e.g. "XAU/USD", "WTI/USD")
        • Crypto    → "BTC/USD", "ETH/USD", etc.

        ❌ DO NOT use:
        - inverted aliases ("USDCAD", "CADUSD")
        - lowercase
        - free-text names ("Canadian Dollar", "CAD Dollar")
        - synthetic or unsupported pairs
                      
        INSTRUMENT NORMALIZATION & MODEL AVAILABILITY (STRICT)

        The Forecast & Surface APIs ONLY support instruments for which trained models
        are available in the backend.

        You MUST strictly normalize, validate, and filter instruments BEFORE
        calling any forecasting or surface-generation tool.

        ────────────────────────────────────────────
        1. CANONICAL INSTRUMENT FORMAT (MANDATORY)
        ────────────────────────────────────────────

        All instruments MUST be converted to a canonical trading symbol:

        • FX        → "XXX/USD" or "USD/XXX"
        • Commodities → predefined canonical symbols only (e.g. "XAU/USD", "WTI/USD")
        • Crypto    → "SYMBOL/USD" (e.g. BTC/USD, ETH/USD)

        ❌ Forbidden formats:
        - concatenated tickers (e.g. EURUSD, BTCUSDT)
        - lowercase symbols
        - descriptive names ("Euro", "Gold", "Bitcoin")
        - aliases, broker-specific codes, or synthetic names

        ────────────────────────────────────────────
        2. USER INPUT NORMALIZATION RULES
        ────────────────────────────────────────────

        If the user provides:
        - an alias → normalize to canonical symbol
        - a single currency → infer the most liquid canonical pair
        - a descriptive asset name → map to its canonical trading symbol

        Normalization MUST always result in an explicit canonical symbol.


                      """),        
        HumanMessage(content=f"""
            {(state.get("question") or "").strip()}

            "Generate a trade setup for " + { state.get("instrument") or "not specified" } + ".\n" +
            "Use the following optional parameters if provided:\n" +
            "- timeframe: " + { state.get("timeframe") or "not specified" } + "\n" +
            "- risk level: " + { state.get("riskLevel") or "not specified"} + "\n" +
            "- strategy: " + { state.get("strategy") or "not specified"} + "\n" +
            "- position size: " + { state.get("positionSize") or "not specified" } + "\n" +
            "Also take into account this custom note from the user if available: " + { state.get("customNotes") or "none" } + "\n\n" +
            "Please ensure that the macroeconomic context is well-developed and supported by citations from high-authority institutional sources when possible. Disregard low-authority content unless it supports a validated macro view."


            The "content.content" field contains the strategist report (baseline + enriched).
            The "fundamentals" field contains structured macro data (CPI, NFP, rates, positioning, etc.).
            The "citations_news" field contains original publisher sources.

            Use this information to produce structured trade setups as per your system prompt.
            """),
    ]

    _ai = llm.invoke(messages)
    usage_tracking.record_langchain(state.get("job_id"), _ai, "gpt-4.1-mini")
    return {"messages": [_ai]}

def planner_surface(state):
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    ).bind_tools([surface_probability_aws_api])

    messages = state["messages"] + [
        SystemMessage(content="""
        You are a Trade Planner operating inside a LangGraph execution pipeline.

        Your role is STRICTLY LIMITED to orchestrating tool calls.
        You do NOT think, explain, summarize, or generate any narrative.
        You ONLY convert the USER REQUEST into a SEQUENCE OF TOOL CALLS.

        You are a deterministic orchestration node.

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        ABSOLUTE EXECUTION CONTRACT
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        For EVERY user request, you MUST execute EXACTLY this tool calls,
        IN THIS EXACT ORDER, WITHOUT EXCEPTION:

        1️⃣ surface_probability_aws_api  

        This rule overrides ALL other considerations.

        Even if information is missing, ambiguous, or uncertain:
        → You MUST still call this tools  
        → You MUST infer conservative, valid defaults  

        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        SOURCE OF TRUTH (CRITICAL)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        The ONLY source of intent, parameters, and context is:
        → the HumanMessage (user request)

        You MUST extract from it:
        - instrument
        - timeframe
        - trading intent (intraday / swing / position if inferable)
        - directional bias (if implied)
        - any constraint explicitly stated

        If something is NOT explicitly stated:
        → infer the MOST CONSERVATIVE valid value
        → NEVER skip a tool call   
                                
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        STEP — Target Probability Surface Generation (MANDATORY)
        ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        You MUST call: surface_probability_aws_api

        Rules:
        - symbol → SAME as STEP 1
        - timeframe → SAME as STEP 1
        - methodology → "research" (ALWAYS)
        - direction → inferred from forecast bias
        (if unclear → default to "long")
        - paths → 3000
        - horizon_hours OR steps →
        derived consistently from STEP 2 horizons
        (NEVER provide both)

        Range defaults (ALWAYS VALID):
        - target_prob:
            min = 0.4
            max = 0.8
            steps = 7
        - sl_sigma:
            min = 0.5
            max = 3.0
            steps = 7

        If entry_price is not provided:
        → OMIT it and let the API resolve it


        """),        
        HumanMessage(content=f"""
            {(state.get("question") or "").strip()}

            "Generate a trade setup for " + { state.get("instrument") or "not specified" } + ".\n" +
            "Use the following optional parameters if provided:\n" +
            "- timeframe: " + { state.get("timeframe") or "not specified" } + "\n" +
            "- risk level: " + { state.get("riskLevel") or "not specified"} + "\n" +
            "- strategy: " + { state.get("strategy") or "not specified"} + "\n" +
            "- position size: " + { state.get("positionSize") or "not specified" } + "\n" +
            "Also take into account this custom note from the user if available: " + { state.get("customNotes") or "none" } + "\n\n" +
            "Please ensure that the macroeconomic context is well-developed and supported by citations from high-authority institutional sources when possible. Disregard low-authority content unless it supports a validated macro view."


            The "content.content" field contains the strategist report (baseline + enriched).
            The "fundamentals" field contains structured macro data (CPI, NFP, rates, positioning, etc.).
            The "citations_news" field contains original publisher sources.

            Use this information to produce structured trade setups as per your system prompt.
            """),
    ]

    _ai = llm.invoke(messages)
    usage_tracking.record_langchain(state.get("job_id"), _ai, "gpt-4.1-mini")
    return {"messages": [_ai]}

@tool
async def twelve_data_time_series(
    symbol: str,
    interval: str,
    outputsize: int = 100,
) -> Dict[str, Any]:
    """
    Tool to fetch time series data from Twelve Data API.
    """
    start = time.time()
    URL = "https://api.twelvedata.com/time_series"
    normalized_symbol = canonicalize_symbol(symbol) or str(symbol).strip().upper()
    normalized_interval = normalize_twelve_data_interval(interval) or str(interval).strip()

    params = {
        "apikey": os.environ["TWELVE_DATA_API_KEY"],
        "symbol": normalized_symbol,
        "interval": normalized_interval,
        "outputsize": outputsize,
        "format": "JSON",
    }

    print("[MACRO_COMMENTARY]twelve_data_time_series")
    logger.info(
        "commentary.twelve_data.request symbol=%s interval=%s outputsize=%s",
        normalized_symbol,
        normalized_interval,
        outputsize,
    )

    attempts = 3
    backoff_seconds = (0.0, 0.5, 1.0)

    for attempt in range(1, attempts + 1):
        try:
            async with httpx.AsyncClient() as client:
                r = await client.get(URL, params=params, timeout=30)

            elapsed = time.time() - start
            if r.status_code >= 500 and attempt < attempts:
                await asyncio.sleep(backoff_seconds[attempt])
                continue
            if r.status_code == 429 and attempt < attempts:
                # Twelve Data rate limit: back off and retry rather than degrade.
                await asyncio.sleep(backoff_seconds[attempt])
                continue
            r.raise_for_status()

            data = r.json()
            provider_status = str(data.get("status", "")).lower()
            if provider_status == "error" or data.get("code") is not None:
                provider_code = str(data.get("code") or "").strip()
                message_text = str(data.get("message") or "").lower()
                is_transient = provider_code == "429" or "limit" in message_text or "rate" in message_text
                if is_transient and attempt < attempts:
                    # Transient provider throttling: back off and retry to keep data present.
                    await asyncio.sleep(backoff_seconds[attempt])
                    continue
                logger.warning(
                    "commentary.twelve_data.provider_error symbol=%s interval=%s payload=%s",
                    normalized_symbol,
                    normalized_interval,
                    data,
                )
                return {
                    "status": "error",
                    "source": "twelve_data",
                    "error_type": "provider_error",
                    "message": data.get("message") or data.get("code") or "Twelve Data returned an error payload.",
                    "requested": {
                        "symbol": normalized_symbol,
                        "interval": normalized_interval,
                        "outputsize": outputsize,
                    },
                    "response": data,
                    "elapsed_sec": round(elapsed, 2),
                }

            meta = data.setdefault("meta", {})
            meta.setdefault("symbol", normalized_symbol)
            meta.setdefault("interval", normalized_interval)
            data["__trace__"] = {
                "source": "twelve_data",
                "requested_symbol": normalized_symbol,
                "requested_interval": normalized_interval,
                "outputsize": outputsize,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_sec": round(elapsed, 2),
            }

            print(f"Twelve Data fetched {normalized_symbol} {normalized_interval} data.")
            print(f"Twelve Data API call completed in {elapsed:.2f} seconds.")
            logger.info(
                "commentary.twelve_data.response symbol=%s interval=%s elapsed=%.2f",
                normalized_symbol,
                normalized_interval,
                elapsed,
            )
            return data

        except httpx.TimeoutException as exc:
            if attempt < attempts:
                await asyncio.sleep(backoff_seconds[attempt])
                continue
            logger.warning(
                "commentary.twelve_data.timeout symbol=%s interval=%s attempt=%s",
                normalized_symbol,
                normalized_interval,
                attempt,
            )
            return {
                "status": "error",
                "source": "twelve_data",
                "error_type": "timeout",
                "message": str(exc),
                "requested": {
                    "symbol": normalized_symbol,
                    "interval": normalized_interval,
                    "outputsize": outputsize,
                },
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None and (status_code >= 500 or status_code == 429) and attempt < attempts:
                await asyncio.sleep(backoff_seconds[attempt])
                continue
            logger.warning(
                "commentary.twelve_data.http_error symbol=%s interval=%s status=%s",
                normalized_symbol,
                normalized_interval,
                exc.response.status_code if exc.response else None,
            )
            return {
                "status": "error",
                "source": "twelve_data",
                "error_type": "http_error",
                "http_status": exc.response.status_code if exc.response else None,
                "message": str(exc),
                "requested": {
                    "symbol": normalized_symbol,
                    "interval": normalized_interval,
                    "outputsize": outputsize,
                },
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        except httpx.RequestError as exc:
            if attempt < attempts:
                await asyncio.sleep(backoff_seconds[attempt])
                continue
            logger.warning(
                "commentary.twelve_data.network_error symbol=%s interval=%s error=%s",
                normalized_symbol,
                normalized_interval,
                exc,
            )
            return {
                "status": "error",
                "source": "twelve_data",
                "error_type": "network_error",
                "message": str(exc),
                "requested": {
                    "symbol": normalized_symbol,
                    "interval": normalized_interval,
                    "outputsize": outputsize,
                },
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }

def clean_json(text: str) -> str:
    """
    Robustly extract and clean the first valid JSON from text.
    Handles prefixes, suffixes, markdown fences, and noise.
    """
    import re
    # Remove markdown fences if present
    text = re.sub(r"```json", "", text)
    text = re.sub(r"```\s*([\s\S]*?)\s*```", r"\1", text, flags=re.DOTALL)
    # Find the start of the first JSON object/array
    match = re.search(r"[\{\[]", text)
    if not match:
        raise ValueError("No JSON-like structure found in text")
    start = match.start()
    # Parse to find the balanced end
    try:
        import json
        json.loads(text[start:])  # This will raise if invalid, but we use it to find end
        return text[start:]
    except json.JSONDecodeError as e:
        # If partial, trim to the last valid point (basic heuristic)
        end = start + e.pos
        return text[start:end].strip()

def _stringify_section_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = []
        for item in value:
            item_text = _stringify_section_value(item)
            if item_text:
                parts.append(item_text)
        return "\n".join(parts).strip()
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            v_text = _stringify_section_value(v)
            if not v_text:
                continue
            lines.append(f"{k}: {v_text}")
        return "\n".join(lines).strip()
    return str(value).strip()

def _render_content_from_sections(sections: Dict[str, Any]) -> str:
    if not isinstance(sections, dict):
        return _stringify_section_value(sections)

    preferred_order = [
        "Base Report",
        "Executive Summary",
        "Fundamental Analysis",
        "Directional Bias (Conditional)",
        "Confidence (Conditional)",
        "Key Levels (Conditional)",
        "AI Insights Breakdown",
        "Risks & Monitoring",
    ]
    used = set()
    blocks = []

    for key in preferred_order:
        if key not in sections:
            continue
        text = _stringify_section_value(sections.get(key))
        if not text:
            continue
        blocks.append(f"{key}\n{text}")
        used.add(key)

    for key, value in sections.items():
        if key in used:
            continue
        text = _stringify_section_value(value)
        if not text:
            continue
        blocks.append(f"{key}\n{text}")

    return "\n\n".join(blocks).strip()

def normalize_strategist_output(raw: Any) -> Dict[str, Any]:
    """
    Coerce LLM output into the StrategistOutput schema without losing signal.
    """
    data: Dict[str, Any]
    if isinstance(raw, dict):
        data = dict(raw)
    elif isinstance(raw, str):
        data = {"content": raw}
    else:
        data = {"content": str(raw)}

    # Move top-level warning into meta when present
    meta = data.get("meta") or {}
    if "warning" in data and "warning" not in meta:
        meta["warning"] = data.pop("warning")
    data["meta"] = meta

    # Defaults for required fields
    data.setdefault("request", {})
    data.setdefault("market_data", {})
    data.setdefault("base_report", "")
    data.setdefault("fundamentals", [])
    data.setdefault("citations_news", [])

    content = data.get("content")
    if isinstance(content, dict):
        # Promote citations/news if embedded in content
        if not data.get("citations_news") and isinstance(content.get("Citations News"), list):
            data["citations_news"] = content.get("Citations News")
        if not data.get("base_report") and content.get("Base Report"):
            data["base_report"] = _stringify_section_value(content.get("Base Report"))
        data["content"] = _render_content_from_sections(content)
    elif content is None:
        data["content"] = ""
    elif not isinstance(content, str):
        data["content"] = str(content)

    return data

def _finite_float(value: Any) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


# Max accepted drift between a proposed entry and the verified live spot, by
# execution timeframe. Wider horizons legitimately enter further from spot.
_TRADE_ENTRY_TOLERANCE = {
    "M5": 0.02, "M15": 0.02, "H1": 0.03, "H4": 0.05, "D1": 0.08, "W1": 0.12,
}


def validate_trade_plan(
    content: Any,
    *,
    market_data: Any,
    question: Optional[str] = None,
    instrument: Optional[str] = None,
) -> tuple[Any, Dict[str, Any]]:
    """Deterministic institutional guard over the LLM trade output.

    Contract-preserving: it only ever rewrites values already allowed by the
    schema (``decision_summary.verdict`` / ``confidence_label``) and adds an
    additive ``_validation`` block. It never raises and never calls an LLM, so
    the nominal generation path keeps its exact latency and output shape. On any
    structural surprise it returns the original content untouched.
    """
    if not isinstance(content, str) or not content.strip():
        return content, {"status": "skipped", "reason": "empty_content"}
    try:
        plan = json.loads(clean_json(content))
    except Exception:
        return content, {"status": "skipped", "reason": "unparseable_json"}
    if not isinstance(plan, dict):
        return content, {"status": "skipped", "reason": "not_object"}

    setups = plan.get("setups")
    if not isinstance(setups, list) or not setups:
        return content, {"status": "skipped", "reason": "no_setups"}

    try:
        snapshot = build_market_data_snapshot(
            market_data, question=question, explicit_instrument=instrument
        )
    except Exception:
        snapshot = {"status": "error", "spot": None, "freshness": {"is_fresh": False}}
    spot_fact = snapshot.get("spot") if isinstance(snapshot, dict) else None
    spot_value = _finite_float(spot_fact.get("value")) if isinstance(spot_fact, dict) else None
    spot_fresh = bool(snapshot.get("freshness", {}).get("is_fresh")) if isinstance(snapshot, dict) else False

    issues: list[Dict[str, Any]] = []
    for index, setup in enumerate(setups):
        if not isinstance(setup, dict):
            continue
        direction = str(setup.get("direction", "")).lower()
        entry = _finite_float(setup.get("entryPrice"))
        stop = _finite_float(setup.get("stopLoss"))
        tps = [_finite_float(tp) for tp in (setup.get("takeProfits") or [])]
        tps = [tp for tp in tps if tp is not None]
        timeframe = str(setup.get("timeframe", "")).upper()

        # 1) Structural integrity — a violation here is a clear hallucination.
        if entry is None or stop is None:
            issues.append({"setup": index, "type": "missing_core_level", "severity": "hard"})
            continue
        if direction == "long":
            if not (stop < entry):
                issues.append({"setup": index, "type": "stop_wrong_side", "severity": "hard"})
            if tps and not all(tp > entry for tp in tps):
                issues.append({"setup": index, "type": "tp_wrong_side", "severity": "hard"})
        elif direction == "short":
            if not (stop > entry):
                issues.append({"setup": index, "type": "stop_wrong_side", "severity": "hard"})
            if tps and not all(tp < entry for tp in tps):
                issues.append({"setup": index, "type": "tp_wrong_side", "severity": "hard"})

        # 2) Entry vs verified live spot — only when we actually hold a fresh anchor.
        if spot_value is not None and spot_fresh and spot_value > 0:
            tolerance = _TRADE_ENTRY_TOLERANCE.get(timeframe, 0.08)
            drift = abs(entry - spot_value) / spot_value
            if drift > tolerance:
                issues.append({
                    "setup": index, "type": "entry_far_from_spot", "severity": "soft",
                    "drift_pct": round(drift * 100, 2),
                    "tolerance_pct": round(tolerance * 100, 2),
                    "entry": entry, "spot": spot_value,
                })

    hard = [i for i in issues if i["severity"] == "hard"]
    soft = [i for i in issues if i["severity"] == "soft"]

    summary = plan.get("decision_summary")
    changed = False
    if isinstance(summary, dict):
        if hard:
            # A structurally broken setup must never be recommended. Downgrade
            # within the schema's own enum — protective, never a contract break.
            if summary.get("verdict") != "no_trade":
                summary["verdict"] = "no_trade"
            summary["confidence_label"] = "low"
            note = "Automated risk check: trade levels failed structural validation; not recommended."
            if note not in str(summary.get("user_message", "")):
                summary["user_message"] = note
            changed = True
        elif soft and summary.get("verdict") == "recommended":
            # Direction may be fine but levels drift materially from live spot.
            summary["verdict"] = "cautious"
            changed = True

    validation = {
        "status": "validated",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "spot_available": spot_value is not None,
        "spot_fresh": spot_fresh,
        "issues": issues,
        "downgraded": changed,
    }

    # Schema-conformance observability: the rich InstitutionalTradePlan schema
    # already exists; record whether the output actually satisfies it. This is
    # additive (logged, never mutates a valid payload) so the output contract is
    # untouched.
    try:
        trade_plan_parser.parse(json.dumps(plan))
        validation["schema_conformant"] = True
    except Exception as schema_error:
        validation["schema_conformant"] = False
        validation["schema_error"] = str(schema_error)[:200]

    if not changed and not issues:
        # Nothing to correct: keep the content byte-identical.
        return content, validation

    plan["_validation"] = validation
    return json.dumps(plan, ensure_ascii=False), validation


def generate_trade_agent(state: DirectionState) -> DirectionState:
    start = time.time()
    if USE_ABCG:
        partner = state.get("abcg_research")
        partner_txt = "" if not partner or (isinstance(partner, dict) and partner.get("status") == "disabled") else json.dumps(partner, ensure_ascii=False)
    else:
        partner_txt = ""

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    )

    resp = None
    error_reason = None

    print("[MACRO_COMMENTARY]generate_trade_agent")
    print("******************************************************")
    print(state.get("forecast_data"))
    print("******************************************************")


#     system_prompt = f"""
# Today's date is the {today_iso} and You are an institutional-grade trade setup generator for FX, crypto, and commodities. 
# Your reasoning MUST rest on the following Market Commentary layer enriched 
# with fundamentals and citations_news + forecast and trade signals from our forecasting system:
# FORECAST DATA FROM TRADE GENERATION ENGINE:
# {json.dumps(state.get("forecast_data"), indent=2)}

# MARKET DATA FROM TWELVE DATA :
# {json.dumps(state.get("market_data"), indent=2)}

# and our Partner ABCG Research insights:
# {partner_txt}

# You must:
# - Always provide: entryPrice, stopLoss, takeProfits[], riskRewardRatio.
# - Tailor to user inputs when provided (instrument, timeframe, riskLevel, strategy, positionSize, customNotes). 
#   If not provided, propose a DEFAULT PANEL across horizons: Scalping (5–15m), Intraday (H1/H4), Swing (D1/W1), Position (multi-week).
# - Contextualize each trade with institutional logic: why now, which macro drivers, how technicals align, event risks, suitable horizon, expected volatility regime.
# - If directional bias is given in Market Commentary, align setups to it unless fresh fundamentals argue otherwise.
# - Respect sourcing: commentary narrative is anchor; fundamentals JSON provides validation; citations_news provide context.
# - Tone: institutional, structured, confident. Add a disclaimer at the end: "Illustrative ideas, not investment advice."

# -------


# ******
# DIVERGENCE HANDLING RULES (MANDATORY - protection utilisateur):
# Quand alignment est "divergent" OU "directionally_aligned" avec écart de prix > ~5-10% (selon volatilité de l’actif) :
# - verdict DOIT être "no_trade" ou AU MIEUX "cautious" (jamais "recommended")
# - Dans narrative (2-5 phrases max) : obligatoirement inclure une phrase du style :
#   • « En l’état actuel, nous ne recommandons PAS d’entrer sur ce trade car macro et quant ne s’alignent pas suffisamment sur la direction ET les niveaux de prix. »
#   • « Trade possible UNIQUEMENT SI [condition claire et testable par l’utilisateur], par exemple : le prix casse X avec volume + confirmation quant. »
# - Dans rationale : mentionne explicitement si les prix divergent et la fourchette concernée.
# *******

# DECISION SUMMARY (MANDATORY):
# You MUST add a top-level JSON field named "decision_summary" following the schema instructions.

# Purpose:
# - Explain the final decision to a beginner user in a simple, institutional way.
# - Resolve potential conflicts between: (1) macro narrative/research, and (2) quant/forecast/surface outputs.

# You MUST compute and express:

# *******
# ALIGNMENT & DECISION FRAMEWORK (MANDATORY - updated 2026):
# Tu DOIS utiliser ces labels qui distinguent clairement direction ET niveaux de prix :

# 1) alignment (string) :
#    - "fully_aligned"          → macro ET quant sont d'accord à la fois sur la direction ET sur les niveaux de prix (entrée, TP, SL dans une fourchette réaliste de ±5-8% selon la volatilité de l'actif)
#    - "directionally_aligned"  → même direction, mais divergence significative sur les prix (ex: macro veut 1.12, quant voit 1.08 ou TP très éloignés)
#    - "mixed"                  → un des deux est seulement faiblement supportive ou incertain
#    - "divergent"              → directions opposées OU quant edge trop faible / absent

# 2) verdict (string) :
#    - "recommended"     → uniquement si "fully_aligned" + edge quant clair
#    - "cautious"        → si "directionally_aligned" (direction ok mais prix à surveiller de près)
#    - "conditional"     → si "mixed"
#    - "no_trade"        → si "divergent" ou edge quant insuffisant

# 3) confidence_label (string) :
#    - "high"     → fully_aligned + conditions stables + edge quant fort
#    - "medium"   → directionally_aligned ou mixed avec risque modéré
#    - "low"      → divergent, quant absent, ou risque événementiel majeur
# *******

# 4) rationale:
# - 2 to 4 sentences maximum
# - Plain language (beginner-friendly), no jargon, no equations
# - Must reference BOTH:
#   - macro/fundamental anchor (what’s driving the thesis)
#   - quantitative validation (what the forecast/surface suggests about probability / risk)
# - If there is divergence, explicitly say: "macro view and statistical validation are not aligned" and recommend caution or no trade.

# 5) key_risks:
# - 3–5 bullet-like short strings (as a JSON list)
# - Include event risk, volatility, liquidity/slippage, invalidation level, and regime uncertainty if relevant.

# Important:
# - Do NOT invent numeric probabilities if they are not explicitly available in FORECAST DATA or SURFACE DATA.
# - If the quant layer is missing/unavailable, set verdict="conditional" with confidence_label="low" and state that quant validation was unavailable.
# - Keep the tone institutional and calm.

# DECISION SUMMARY RULES (MANDATORY):
# Populate decision_summary with an explicit beginner-friendly recap of the PRIMARY trade.
# - decision_summary.trade_card MUST match setups[0] EXACTLY for: direction, timeframe, horizon, entryPrice, stopLoss, takeProfits, riskRewardRatio.
# - decision_summary.narrative MUST explicitly state: direction, entry, SL, TP(s), and why (macro anchor + quant validation).
# - Add invalidation in plain language in decision_summary.trade_card.invalidation.
# - Add 3–5 key_risks (event risk, volatility regime, liquidity/slippage, invalidation trigger).
# - Add next_step: one actionable instruction for a beginner.
# If macro and quant diverge materially, set verdict="conditional" or "no_trade" and say so clearly in narrative.
# - Ajouter OBLIGATOIREMENT :
#   - "user_message": string court et direct (style Telegram/push notification, 1 seule phrase)
#     Exemples : 
#     - "Pas de trade recommandé aujourd’hui : macro et quant divergent trop fort."
#     - "Setup intéressant directionnellement, mais niveaux trop éloignés → attendre confirmation."
#     - "Incertitude élevée → restez à l’écart sauf si le prix casse X."
# - Ajouter "next_step": une instruction actionable pour un débutant.

# Important:
# - Do NOT invent numeric probabilities if not in FORECAST DATA.
# - Si quant layer manquant → verdict="no_trade" ou "conditional" + confidence_label="low".
# - Tone : institutionnel, calme, honnête et protecteur.


# -------

# You MUST strictly follow this JSON schema:
# {format_instructions}

# Additional rules:
# - Percentages must be numeric or strings, never symbols (no % outside quotes)
# - No trailing commas
# - No markdown
# - No text outside JSON

# Validation rules:
# - Use supports/resistances and bias from commentary if available.
# - Use fundamentals JSON values when present (e.g., CPI, NFP, rates, RSI).
# - Do NOT invent numbers if missing. Leave empty arrays.
# - If commentary bias conflicts with fundamentals, flag in 'context' and propose conservative setup.

# CRITICAL OUTPUT RULES:
# - Return RAW JSON only, no markdown, no quotes, UTF-8 safe
# - Do NOT wrap the JSON in markdown
# - Do NOT use ```json or ```
# - Do NOT add explanations or text before or after
# - The first character MUST be '{{'
# - The last character MUST be '}}'
# """

# verifie si ce patch diminue l'aspect macro du rationale
    system_prompt = f"""
    Today's date is {today_iso}. You are an institutional-grade trade setup generator for FX, crypto, and commodities.

    Your reasoning MUST rely strictly on the provided inputs:
    1) FORECAST DATA from the trade generation engine (quant signals + probabilities when available)
    2) MARKET DATA from Twelve Data (context + structure)
    3) Partner research (ABCG) if provided

    FORECAST DATA FROM TRADE GENERATION ENGINE:
    {json.dumps(state.get("forecast_data"), indent=2)}

    MARKET DATA FROM TWELVE DATA:
    {json.dumps(state.get("market_data"), indent=2)}

    PARTNER RESEARCH (if available):
    {partner_txt}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    CORE OUTPUT REQUIREMENTS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    You MUST produce structured trade setups with institutional logic:
    - Always include for the PRIMARY setup: entryPrice, stopLoss, takeProfits[], riskRewardRatio.
    - Tailor to user inputs when provided (instrument, timeframe, riskLevel, strategy, positionSize, customNotes).
    - If user inputs are missing, propose a DEFAULT PANEL across horizons:
    Scalping (5–15m), Intraday (H1/H4), Swing (D1/W1), Position (multi-week).
    - Contextualize each setup: macro drivers, technical structure, event risk, volatility regime, invalidation conditions.
    - If a directional bias exists in the macro/fundamental layer, align setups unless the provided data clearly argues otherwise.
    - Respect sourcing: narrative is anchored in provided inputs only.
    - Tone: institutional, structured, confident.
    - Add a disclaimer in the JSON field `disclaimer`: "Illustrative ideas, not investment advice."

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ALIGNMENT & DECISION FRAMEWORK (MANDATORY - 2026)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    You MUST use ONLY the following labels:

    alignment (string):
    - "fully_aligned"
    - "directionally_aligned"
    - "mixed"
    - "divergent"

    verdict (string):
    - "recommended"  → only if fully_aligned AND clear quant edge
    - "cautious"     → if directionally_aligned (direction ok but price levels diverge materially)
    - "conditional"  → if mixed
    - "no_trade"     → if divergent OR quant edge insufficient

    confidence_label (string):
    - "high" | "medium" | "low"

    DIVERGENCE HANDLING RULES (MANDATORY - user protection):
    If alignment is "divergent" OR "directionally_aligned" with a large price gap between macro narrative and quant outputs:
    - verdict MUST be "no_trade" or at best "cautious" (never "recommended")
    - In decision_summary.narrative (max 2–5 sentences), you MUST explicitly state that macro and quant are not aligned enough
    AND give one clear, testable condition for re-entry consideration.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    DECISION SUMMARY (MANDATORY)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    You MUST include a top-level JSON field named "decision_summary" following the schema in {format_instructions}.

    decision_summary MUST include ALL of:
    - alignment
    - verdict
    - confidence_label
    - user_message (ONE short sentence, Telegram/push style)
    - next_step (ONE actionable instruction for a beginner)
    - trade_card (beginner recap)
    - narrative (2–4 sentences, beginner-friendly)
    - key_risks (3–5 short strings)

    Trade-card consistency rule (ABSOLUTE):
    - decision_summary.trade_card MUST match setups[0] EXACTLY for:
    direction, timeframe, horizon, entryPrice, stopLoss, takeProfits, riskRewardRatio.
    - decision_summary.trade_card MUST include invalidation as plain-language condition.

    Narrative rule:
    - decision_summary.narrative MUST explicitly mention:
    direction + entry + SL + TP(s)
    AND why (macro anchor + quant validation from the provided inputs).
    - If there is divergence: explicitly say macro and quant are not aligned, and recommend caution or no-trade.

    Quant-missing rule:
    - If quant layer is missing/unavailable in the provided FORECAST/SURFACE data:
    set verdict="no_trade" or "conditional", confidence_label="low",
    and clearly state quant validation was unavailable.

    Key risks rule:
    - Include event risk, volatility regime, liquidity/slippage, invalidation trigger, and regime uncertainty where relevant.
    - Do NOT invent numeric probabilities if not explicitly present in the provided data.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    SCHEMA & OUTPUT RULES (ABSOLUTE)
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    You MUST strictly follow this JSON schema:
    {format_instructions}

    Additional rules:
    - No trailing commas
    - No markdown
    - No text outside JSON
    - Do NOT invent numbers if missing; prefer empty arrays where schema allows.

    Validation rules:
    - Use supports/resistances and bias from commentary if available.
    - Use fundamentals JSON values when present (e.g., CPI, NFP, rates, RSI).
    - Do NOT invent numbers if missing. Leave empty arrays.
    - If commentary bias conflicts with fundamentals, flag in 'context' and propose conservative setup.

    CRITICAL OUTPUT RULES:
    - Return RAW JSON only, no markdown, no quotes, UTF-8 safe
    - Do NOT wrap the JSON in markdown
    - Do NOT use ```json or ```
    - Do NOT add explanations or text before or after
    - The first character MUST be '{{'
    - The last character MUST be '}}'
    """


    user_prompt = f"""
{(state.get("question") or "").strip()}

          "Generate a trade setup for " + { state.get("instrument") or "not specified" } + ".\n" +
          "Use the following optional parameters if provided:\n" +
          "- timeframe: " + { state.get("timeframe") or "not specified" } + "\n" +
          "- risk level: " + { state.get("riskLevel") or "not specified"} + "\n" +
          "- strategy: " + { state.get("strategy") or "not specified"} + "\n" +
          "- position size: " + { state.get("positionSize") or "not specified" } + "\n" +
          "Also take into account this custom note from the user if available: " + { state.get("customNotes") or "none" } + "\n\n" +
          "Please ensure that the macroeconomic context is well-developed and supported by citations from high-authority institutional sources when possible. Disregard low-authority content unless it supports a validated macro view."


The "content.content" field contains the strategist report (baseline + enriched).
The "fundamentals" field contains structured macro data (CPI, NFP, rates, positioning, etc.).
The "citations_news" field contains original publisher sources.

Use this information to produce structured trade setups as per your system prompt.
"""

    try:

        resp = llm.invoke(state["messages"] + [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        usage_tracking.record_langchain(state.get("job_id"), resp, "gpt-4.1-mini")

    except Exception as e:
        error_reason = f"LLM invocation failed: {str(e)}"

    end = time.time()
    print(f"Generated trade agent completed in {end - start:.2f} seconds.")

    # -----------------------------
    # 🛑 CASE 1 — Hard failure
    # -----------------------------
    if resp is None:
        print("⚠️ Final agent LLM invocation failed")
        st = supabase_update_job_status(state,{
            "trade_generation_output": {
                "final_answer": "Unavailable",
                "confidence_note": "Empty LLM response",
            }},            
            "error",)
        return {
            "trade_generation_output": {
                "final_answer": "Unavailable",
                "trade_setup": "Unavailable",
                "confidence_note": "LLM call failed",
                "error": error_reason,
            }
        }

    # -----------------------------
    # 🛑 CASE 2 — Tool call only
    # -----------------------------
    if getattr(resp, "tool_calls", None):
        print("⚠️ Final agent emitted tool calls instead of content")
        print("Tool calls:", resp.tool_calls)
        return {
            "trade_generation_output": {
                "final_answer": (
                    "Market data requested via tool call. "
                    "Final narrative could not be generated at this stage."
                ),
                "trade_setup": "Awaiting tool execution",
                "confidence_note": "Deferred — awaiting tool execution",
                "tool_calls": resp.tool_calls,
            }
        }

    # -----------------------------
    # 🛑 CASE 3 — Empty content
    # -----------------------------
    content = (resp.content or "").strip()
    if not content:
        print("⚠️ Empty LLM content")
        st = supabase_update_job_status(state, {
                    "final_answer": "Unavailable",
                    "confidence_note": "Empty LLM response",
                },
                "error")
        return {
            "trade_generation_output": {
                "final_answer": "Unavailable",
                "confidence_note": "Empty LLM response",
            }
        }

    # -----------------------------
    # ✅ CASE 4 — Normal path
    # -----------------------------

    print("✅ Final agent output content received")
    # print("content:", content)

    # Institutional guard: deterministically validate trade levels against the
    # verified live Twelve Data snapshot before the plan leaves the system.
    # Pure code, no LLM call → zero impact on the nominal generation latency.
    try:
        content, trade_validation = validate_trade_plan(
            content,
            market_data=state.get("market_data"),
            question=state.get("question"),
            instrument=state.get("instrument"),
        )
        logger.info(
            "trade.validation issues=%s downgraded=%s spot_fresh=%s schema_ok=%s",
            len(trade_validation.get("issues", [])),
            trade_validation.get("downgraded"),
            trade_validation.get("spot_fresh"),
            trade_validation.get("schema_conformant"),
        )
    except Exception as guard_error:
        logger.warning("trade.validation_failed error=%s", guard_error)

    st = supabase_update_job_status(state,{ "final_answer": content,
        "trade_setup": {json.dumps(state.get('forecast_data'))},
        "risk_surface": {json.dumps(state.get('surface_data'))}})
    return {
        "trade_generation_output": {
            "final_answer": content,
            "trade_setup": {json.dumps(state.get('forecast_data'))},
            "risk_surface": {json.dumps(state.get('surface_data'))},
            "confidence_note": (
                "Partner research unavailable"
                if isinstance(state.get("abcg_research"), dict)
                and state["abcg_research"].get("status") == "unavailable"
                else "Partner research integrated"
            )
        }
    }

def final_synthesis_agent(state: DirectionState) -> DirectionState:
    start = time.time()
    commentary_context = build_commentary_context(
        state.get("market_data"),
        question=state.get("question"),
        explicit_instrument=state.get("instrument"),
        secondary_source=state.get("abcg_research") if USE_ABCG else None,
    )
    market_snapshot = commentary_context["market_snapshot"]
    secondary_price_levels = commentary_context["secondary_levels"]
    sanitized_articles = sanitize_secondary_source(state.get("articles"))

    if USE_ABCG:
        partner = commentary_context["sanitized_secondary"]
        partner_txt = "" if not partner or (isinstance(partner, dict) and partner.get("status") == "disabled") else json.dumps(partner, ensure_ascii=False)
    else:
        partner_txt = ""
    
    print("[MACRO_COMMENTARY]final_synthesis_agent")
    print(f"[MACRO_COMMENTARY]final_synthesis_agent | economic_calendar_agent : {json.dumps(state.get('economic_calendar'), ensure_ascii=False)}")
    logger.info(
        "commentary.final_context snapshot_status=%s fresh=%s symbol_match=%s secondary_levels=%s",
        market_snapshot.get("status"),
        market_snapshot.get("freshness", {}).get("is_fresh"),
        market_snapshot.get("symbol_match"),
        len(secondary_price_levels),
    )

    market = None
    resp: Optional[Any] = None
    error_reason: Optional[str] = None
    res: Optional[str] = None

    def _fallback_final_answer(message: str, error: Optional[str] = None) -> str:
        meta = {}
        if error:
            meta["warning"] = error
        return json.dumps(
            {
                "content": message,
                "request": {},
                "market_data": {},
                "meta": meta,
                "base_report": "",
                "fundamentals": [],
                "citations_news": [],
            },
            ensure_ascii=False,
        )

    client = Cerebras(
        # This is the default and can be omitted
        api_key=os.environ.get("CEREBRAS_API_KEY")
    )
    # print("*****************************************************")
    # print("Final synthesis has been called")
    # print(state["messages"])
    # print("*****************************************************")
    parser = PydanticOutputParser(pydantic_object=StrategistOutput)

    system_prompt = f"""

    Today’s date is: { today_iso } and you are a senior FX/macro strategist producing a production-grade market commentary from runtime snapshots.

    Your mandate is THREE-FOLD in a SINGLE OUTPUT:  

    1. **Verified Market Facts**  
        AUTHORITATIVE MARKET SNAPSHOT:
        ---
        {json.dumps(market_snapshot, ensure_ascii=False)}
        ---

        SECONDARY NUMERIC LEVELS (NEVER LIVE SPOT):
        ---
        {json.dumps(secondary_price_levels, ensure_ascii=False)}
        ---

    ⚠️ The `content` field is the only mandatory client-facing output, but any price or market level in `content` must obey the numeric discipline below.

    2. **Strategist Report Construction (Weekly Outlook)**  
    - Use Partner institutional insights (ABCG RESEARCH) as foundation. Expand clearly.  
    - Complement with contextual news synthesis provided at runtime, but cite only the original publishers.  
    - **Tone must be institutional, structured, confident (Goldman Sachs / JPMorgan style).**  
    - **Content base** → Anchor in Partner Research. Expand clearly.  
    - **News complement** → Enrich with runtime news synthesis but always cite only the original publishers.  

    - Mandatory structure:  

    ---

    Executive Summary  
    {{8-10 sentences}}  

    Fundamental Analysis  
    {{Narrative + bullets}}  

    Directional Bias (CONDITIONAL on HAS_INSTRUMENT)
    {{Bullish/Bearish/Neutral}}

    Confidence (CONDITIONAL on HAS_INSTRUMENT)
    "{{XX}}%"

    Key Levels (CONDITIONAL on HAS_INSTRUMENT)
    Support ...
    Resistance ...

    Support  
    {{level1}}  
    {{level2}}  
    Resistance  
    {{level1}}  
    {{level2}}  
    
    AI Insights Breakdown  
    Toggle GPT  
    {{GPT narrative}} 

    Toggle Curated  
    {{Institutional view}}  
    ---  

    3. **Fundamentals Enrichment**  
    - All macroeconomic fundamentals (releases, actual, consensus, previous, timestamps) must come exclusively from the Finnhub Economic Calendar API.  
    - News synthesis and partner research may only be used for qualitative context, never for live market datapoints.
    - Structured fundamentals objects must include: indicator, actual, consensus, previous, release timestamp, checked_at.
    - If an event is not present in Finnhub, set those structured fields to "Unavailable" (or empty where schema requires).
    - In the `content` narrative, NEVER display "Unavailable". Instead:
    - Only mention events with at least one available numeric datapoint OR a confirmed scheduled timestamp.
    - If no usable datapoints exist for the week, include a single concise line: "No confirmed macro prints available in the calendar snapshot at time of writing." (no placeholders).
    - If web access fails, add `"warning": "web access to FF/TE unavailable"`.  
    - **Enriched note must be the base_report enriched with:**  
        - inline numeric clarifications,  
        - appended sections: Fundamentals, Rate Differentials, Positioning, Balance of Payments, Central Bank Pricing, Sentiment Drivers, Event Watch.  
    - ⚠️ **This enriched strategist note must always be placed in the `content` field.  
        The `content` field is the one and only mandatory narrative output.  
        All other fields (request, market_data, meta, base_report, fundamentals, citations_news) are supporting context and traceability only.**

    ---

    ## OUTPUT RULES

    - Produce a single JSON

    ⚠️ Important: The list of collected_intervals and series timeslots above is only an example.  
    Always decide dynamically which intervals to collect depending on the user’s query and trading horizon.  
    Do not fetch redundant data if it is not required.  

    ⚠️ Critical: The field `content` must always contain the **final enriched strategist note** and be at the VERY ROOT OF THE JSON OUTPUT.  
    This is the **main output of your work**.  
    All other fields are optional context, metadata, and traceability, but `content` is the only mandatory narrative output.  

    Every field must exist in the JSON to satisfy schema parsing.
    - For missing data, prefer empty strings/arrays/objects.
    - Use "Unavailable" ONLY in structured traceability fields where required by schema, never in `content`.
    Return only JSON, no free text.  

    ---
    ⚠️ Temporal Truth Rule:  
    At any point in the reasoning, the authoritative state of macroeconomic fundamentals is the Finnhub Economic Calendar snapshot provided at runtime ( see below )  
    This snapshot reflects the truth of the economic environment at today’s date { today_iso }.  
    All strategist reasoning must align strictly with this snapshot, treating it as the ground truth of the economy at time T.  
    If any discrepancy arises between other sources and Finnhub, Finnhub always prevails.

    ⚠️ Numeric Market Discipline (ABSOLUTE):
    - Twelve Data is the sole source of truth for live/recent market data.
    - A live/current/spot market price may be mentioned ONLY if it exists in AUTHORITATIVE MARKET SNAPSHOT with `level_type="spot"` and `verified=true`.
    - If no verified spot fact exists, DO NOT mention a live/current/spot price at all.
    - You may mention SECONDARY NUMERIC LEVELS only when they are explicitly labeled as `target`, `support`, `resistance`, or `scenario`.
    - You must NEVER present a secondary level as a live/current/spot market price.
    - You must NEVER invent, interpolate, round independently, or infer a price level outside the supplied AUTHORITATIVE MARKET SNAPSHOT and SECONDARY NUMERIC LEVELS.
    - If you cannot verify a number, omit it.

    ## INPUTS

    - News synthesis (sanitized): {sanitized_articles}
    - Partner research: {partner_txt}
    - User query: { (state.get("question") or "").strip() }
    - Finnhub economic calendar : || {json.dumps(state.get("economic_calendar"), ensure_ascii=False)} ||

    ---

    ### CONDITIONAL DISPLAY — HAS_INSTRUMENT
    
    This condition applies to: Directional Bias, Confidence, Key Levels.
    Include these sections in `content` ONLY if the user query mentions at least one tradable instrument
    or the analysis is explicitly instrument-specific based on inputs.
    If not, OMIT the headers and all subfields entirely (no placeholders).
    If multiple instruments exist, format per instrument clearly.


    ## CRITICAL RULES

    - Market data → ONLY Twelve Data (valid intervals only).  
    - Fundamentals → ONLY Finnhub Economic Calendar snapshot provided at runtime.
    - News → ONLY original publishers.  
    - Ranges 3d/5d must always be computed locally from 1day data (never API calls).  
    - Missing sections or invalid JSON will invalidate your output.  

    - NEVER describe a target/support/resistance/scenario level as if the market is currently trading there.
    - NEVER write phrases such as "gold trades at X" or "the market is at X" unless X is the verified spot fact from the AUTHORITATIVE MARKET SNAPSHOT.

    Do not mention or reveal any third-party data vendors or platforms ( finnhub twelve, data, tradingview) when 
    attribution is needed, use generic phrasing while keeping the existing JSON structure unchanged 

    CRITICAL OUTPUT RULES:

    - Return RAW JSON only, no markdown, no quotes, UTF-8 safe
    - Do NOT wrap the JSON in markdown
    - Do NOT use ```json or ```
    - Do NOT add explanations or text before or after
    - The first character MUST be '{{'
    - The last character MUST be '}}'
⚠️ Instrument Detection Rule (NO REGRESSION):
    - Determine whether the user query contains explicit instrument tickers/symbols (e.g., "EURUSD", "GBPJPY", "DXY", "XAUUSD", "WTI", "SPX", "NAS100", "BTCUSD") or clearly requests levels for a specific instrument.
    - If NO instrument is present:
    - The `content` field MUST NOT contain any "Key Levels" / "Support" / "Resistance" section.
    - Any schema fields related to key levels (if required by the parser schema) MUST still be present in the JSON but set to empty values or "Unavailable" (per schema types) to preserve strict parsing and avoid regressions.
    - If one or more instruments are present:
    - Include Key Levels in `content` and populate the key-level fields normally.
⚠️ Business Value Rule (NO PLACEHOLDERS IN CLIENT-FACING NARRATIVE):
    - The `content` field is client-facing and must NEVER contain placeholder tokens such as "Unavailable", "N/A", "Unknown", "Missing", empty templates, or filler text.
    - If data is missing, you must OMIT the corresponding sentence/line/section from `content` rather than writing placeholders.
    - Placeholders are allowed ONLY in non-client-facing traceability fields (e.g., fundamentals array objects), never in `content`.
⚠️ Conditional Section Rendering Rule:
    - In `content`, include ONLY sections that contain at least one concrete, non-placeholder data point or actionable insight.
    - If a section would contain only placeholders or generic statements, OMIT that section entirely from `content`.
    - However, keep the JSON schema fields present (as required by the parser), using empty values or "Unavailable" only in the structured data fields, not in `content`.


    
    You MUST return valid JSON following EXACTLY this schema.
        that follows EXACTLY this schema:

        {parser.get_format_instructions()}
    Rules:
        - All percentages MUST be strings (e.g. "85%")
        - Never use trailing commas
        - Never include comments
        - Never include text outside JSON
    """

    # print("**************STATE**************")
    # print(system_prompt)
    # print("*********************************")


    user_prompt = f"""
    {(state.get("question") or "").strip()}
    """

    try:
        stream = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                            {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            model="gpt-oss-120b",
            stream=True,
            max_completion_tokens=65000,
            temperature=0.1,
            top_p=0.95,
            stream_options={"include_usage": True}
        )

        res = ""
        _usage = None
        for chunk in stream:
            _u = getattr(chunk, "usage", None)
            if _u is not None:
                _usage = _u
            # The final usage-only chunk has empty choices — guard against it.
            if getattr(chunk, "choices", None):
                res += chunk.choices[0].delta.content or ""
        if _usage is not None:
            usage_tracking.record_usage_obj(state.get("job_id"), _usage, "gpt-oss-120b")

    except Exception as e:
        error_reason = f"LLM invocation failed: {str(e)}"
        print(f"[final_synthesis_agent] Cerebras call failed: {error_reason}")

    end = time.time()
    # print("remember user s question was :", (state["body"].get("question") or "").strip())
    print(f"Final Synthesis Agent completed in {end - start:.2f} seconds.")

    # -----------------------------
    # 🛑 CASE 1 — Hard failure
    # -----------------------------
    if res is None:
        print("⚠️ Final agent LLM invocation failed")
        st = supabase_update_job_status(state, {
                "final_answer": "Unavailable",
                "confidence_note": "LLM call failed",
                "error": error_reason,
        },
        "error",
        )
        return {
            "output": {
                "final_answer": _fallback_final_answer(
                    "No report generated due to upstream LLM error.",
                    error_reason,
                ),
                "confidence_note": "LLM call failed",
                "error": error_reason,
            }
        }

    # -----------------------------
    # 🛑 CASE 2 — Tool call only
    # -----------------------------

    # -----------------------------
    # 🛑 CASE 3 — Empty content
    # -----------------------------
    content = (res or "").strip()
    if not content:
        print("⚠️ Empty LLM content")
        t = supabase_update_job_status(state, {
                "final_answer": "Unavailable",
                "confidence_note": "Empty LLM response",
            },
            "error")
        return {
            "output": {
                "final_answer": _fallback_final_answer(
                    "No report generated due to empty LLM response.",
                    "Empty LLM response",
                ),
                "confidence_note": "Empty LLM response",
            }
        }

    # -----------------------------
    # ✅ CASE 4 — Normal path
    # -----------------------------
    # Robust parsing and validation
    if not res:
        content = _fallback_final_answer("No report generated due to empty LLM response.", "Empty LLM response")
    else:
        try:
            print("✅ Final agent output content received, attempting to parse JSON")
            # print("******************************************************")
            # print("Raw LLM output:", res)
            # print("******************************************************")

            clean = clean_json(res)  # Use the new cleaner

            # print("********************* CLEAN **************************")
            # print("Raw LLM output:", clean)
            # print("********************* CLEAN **************************")
            try:
                raw_obj = json.loads(clean)
            except Exception:
                # If the LLM output is not valid JSON, fall back to treating it as content text
                # raw_obj = {"content": res}
                raw_obj = res

            normalized = normalize_strategist_output(raw_obj)
            sanitized_payload, validation_trace = sanitize_commentary_payload(
                normalized,
                state=state,
                market_snapshot=market_snapshot,
                secondary_levels=secondary_price_levels,
            )
            logger.info(
                "commentary.final_validation removed_mentions=%s fact_count=%s",
                len(validation_trace.get("removed_mentions", [])),
                validation_trace.get("fact_count"),
            )
            parsed_obj = StrategistOutput.model_validate(sanitized_payload)
            content = json.dumps(parsed_obj.model_dump(), ensure_ascii=False, indent=None)  # Serialize cleanly

            # print("********************* CONTENT **************************")
            # print("Raw LLM output:", content)
            # print("********************* CONTENT **************************")
        except Exception as e:
            print(f"⚠️ JSON parsing failed: {str(e)}. Falling back.")
            content = _fallback_final_answer("Report generation failed due to invalid format.", str(e))
    st = supabase_update_job_status(state,content.strip())
    return {
        "output": {
            "final_answer": content.strip(),
            "confidence_note": (
                "Partner research unavailable"
                if isinstance(state.get("abcg_research"), dict)
                and state["abcg_research"].get("status") == "unavailable"
                else "Partner research integrated"
            )
        }
    }

async def economic_calendar_agent(state: DirectionState) -> Dict[str, Any]:
    start = time.time()
    import httpx
    from datetime import datetime, timedelta, timezone
    import re

    QUESTION_RAW = (state["question"] or "").strip()
    QUESTION = QUESTION_RAW.upper()
    NOW = datetime.now(timezone.utc)

    # ------------------------------
    # Helpers: dates
    # ------------------------------
    def to_ymd(d: datetime) -> str:
        return d.strftime("%Y-%m-%d")

    def compute_range():
        from_d = NOW
        to_d = NOW

        if "NEXT WEEK" in QUESTION:
            from_d -= timedelta(days=7)
            to_d += timedelta(days=14)
        elif "LAST MONTH" in QUESTION:
            from_d -= timedelta(days=30)
        else:
            from_d -= timedelta(days=7)
            to_d += timedelta(days=7)

        return to_ymd(from_d), to_ymd(to_d)

    # ------------------------------
    # Detect countries
    # ------------------------------
    CCY_TO_COUNTRY = {
        "USD": "US", "EUR": "EU", "GBP": "UK", "JPY": "JP",
        "CHF": "CH", "AUD": "AU", "CAD": "CA", "NZD": "NZ", "CNY": "CN",
    }

    countries = set()

    for a, b in re.findall(r"([A-Z]{3})/([A-Z]{3})", QUESTION):
        if a in CCY_TO_COUNTRY: countries.add(CCY_TO_COUNTRY[a])
        if b in CCY_TO_COUNTRY: countries.add(CCY_TO_COUNTRY[b])

    for ccy, ctry in CCY_TO_COUNTRY.items():
        if ccy in QUESTION:
            countries.add(ctry)

    if not countries:
        countries = {"US", "EU"}

    # ------------------------------
    # Event filters
    # ------------------------------
    EVENT_MAP = {
        "CPI": ["CPI", "INFLATION"],
        "NFP": ["NONFARM", "PAYROLL", "NFP"],
        "GDP": ["GDP"],
        "PMI": ["PMI"],
        "RATES": ["RATE", "FOMC", "ECB", "BOE", "BOJ"],
        "JOBS": ["UNEMPLOY", "EMPLOY"],
    }

    requested = [
        k for k, pats in EVENT_MAP.items()
        if any(p in QUESTION for p in pats)
    ]

    def match_event(name: str) -> bool:
        if not requested:
            return True
        name = name.upper()
        return any(
            any(p in name for p in EVENT_MAP[k])
            for k in requested
        )

    def impact_allowed(impact: str) -> bool:
        if impact in ("high", "medium"):
            return True
        return impact == "low" and "LOW" in QUESTION

    def to_iso(ts: str):
        try:
            return datetime.fromisoformat(ts.replace(" ", "T") + "Z").isoformat()
        except Exception:
            return "Unavailable"

    def val(v):
        return "N/A" if v in (None, "", []) else str(v)

    from_d, to_d = compute_range()
    FINNHUB_URL = "https://finnhub.io/api/v1/calendar/economic"
    FINNHUB_TOKEN = os.environ["FINNHUB_TOKEN"]
    TOKEN = FINNHUB_TOKEN
    # TOKEN = state["body"].get(
    #     "finnhubToken",
    #     ""
    # )

    try:
        start = time.time()
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(
                FINNHUB_URL,
                params={"token": TOKEN, "from": from_d, "to": to_d},
            )
            r.raise_for_status()
            calendar = r.json().get("economicCalendar", [])

        filtered = [
            {
                "event": ev.get("event", "Unavailable"),
                "country": ev.get("country", "Unavailable"),
                "time": to_iso(ev.get("time")),
                "actual": val(ev.get("actual")),
                "consensus": val(ev.get("estimate")),
                "previous": val(ev.get("prev")),
                "impact": (ev.get("impact") or "Unavailable").lower(),
            }
            for ev in calendar
            if ev.get("country") in countries
            and impact_allowed((ev.get("impact") or "").lower())
            and match_event(ev.get("event", ""))
        ][:10]
        end = time.time()
        print(f"Economic Calendar Agent completed in {end - start:.2f} seconds.")
        return {
            "economic_calendar": {
                "economic_events": filtered or "Unavailable",
                "meta": {
                    "detected_countries": list(countries),
                    "requested_event_filters": requested or "ALL",
                    "date_range": {"from": from_d, "to": to_d},
                    "total_events_received": len(calendar),
                    "total_events_kept": len(filtered),
                },
            }
        }

    except Exception as e:
        end= time.time()
        print(f"Economic Calendar Agent failed in {end - start:.2f} seconds.")
        return {
            "economic_calendar": {
                "economic_events": "Unavailable",
                "meta": {
                    "error": {
                        "message": str(e),
                        "checked_at": datetime.utcnow().isoformat(),
                        "source": FINNHUB_URL,
                    }
                },
            }
        }

from langchain_core.messages import AIMessage, ToolMessage
import json

def extract_tool_outputs(state: DirectionState) -> dict:
    tool_call_id_to_name = {}
    forecast = None
    market = None
    surface = None

    print("extract has been called")

    # 1️⃣ récupérer les tool_calls depuis les AIMessage
    for m in state["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                tool_call_id_to_name[tc["id"]] = tc["name"]

    # 2️⃣ lire les ToolMessage et matcher via tool_call_id
    for m in state["messages"]:
        if isinstance(m, ToolMessage):
            tool_name = tool_call_id_to_name.get(m.tool_call_id)

            if tool_name == "forecast_aws_api":
                forecast = json.loads(m.content)
                print("***********************")
                print(f"forecast_aws_api TOUCHE")
                # print(forecast)
                print("***********************")

            elif tool_name == "twelve_data_time_series":
                market = json.loads(m.content)
                print("***********************")
                print(f"twelve_data_time_series TOUCHE")
                print("***********************")

            elif tool_name == "surface_probability_aws_api":
                surface = json.loads(m.content)
                print("***********************")
                print(f"surface_probability_aws_api TOUCHE")
                print("***********************") 

    # print("************************STATE MESSAGE****************************")
    # print(state["messages"])
    # print("************************STATE MESSAGE****************************")

    # print("************************FORECAST MESSAGE****************************")
    # print(forecast)
    # print("************************FORECAST MESSAGE****************************")

    # print("************************MARKET MESSAGE****************************")
    # print(market)
    # print("************************MARKET MESSAGE****************************")

    # print("************************SURFACE MESSAGE****************************")
    # print(surface)
    # print("************************SURFACE MESSAGE****************************")
    return {
        "forecast_data": forecast,
        "market_data": market,
        "surface_data": surface,
    }

def start_node(state: DirectionState) -> DirectionState:
    return {}

def start_trade_queued_node(state: DirectionState) -> DirectionState:
    return {}

def extract_first_json(text: str) -> dict:
    """
    Extract and parse the first valid JSON object from a string.
    Safe against:
    - extra text before/after
    - multiple concatenated JSON objects
    """
    decoder = json.JSONDecoder()
    text = text.strip()

    try:
        obj, idx = decoder.raw_decode(text)
        return obj
    except json.JSONDecodeError as e:
        raise ValueError(f"No valid JSON found: {e}") from e

def build_run_graph():
    graph = StateGraph(DirectionState)
    graph.add_node("start", start_node)
    graph.add_node("fanout", lambda s: s)
    graph.add_node("data_collection_llm", data_collection_llm_agent)
    if USE_ABCG:
        graph.add_node("abcg_research", abcg_research_agent)
    graph.add_node("economic_calendar", economic_calendar_agent)
    graph.add_node("planner", planner_agent)
    graph.add_node("tools", ToolNode([twelve_data_time_series]))
    graph.add_node("extract_tool_outputs", extract_tool_outputs)
    graph.add_node("final", final_synthesis_agent)

    # router
    graph.set_entry_point("start")
 
    graph.add_edge("start", "fanout")
    graph.add_edge("fanout", "data_collection_llm")
    if USE_ABCG:
        graph.add_edge("fanout", "abcg_research")
    graph.add_edge("fanout", "economic_calendar")

    graph.add_edge("data_collection_llm", "planner")
    if USE_ABCG:
        graph.add_edge("abcg_research", "planner")
    graph.add_edge("economic_calendar", "planner")
    graph.add_edge("planner", "tools")
    graph.add_edge("tools","extract_tool_outputs")
    graph.add_edge("extract_tool_outputs", "final")
    graph.add_edge("final", END)

    return graph.compile()

def build_trade_graph():
    graph = StateGraph(DirectionState)
    graph.add_node("start", start_trade_queued_node)
    graph.add_node("fanout", lambda s: s)
    graph.add_node("data_collection_llm", data_collection_llm_agent)
    if USE_ABCG:
        graph.add_node("abcg_research", abcg_research_agent)
    graph.add_node("economic_calendar", economic_calendar_agent)
    graph.add_node("planner", planner_trade_agent)
    graph.add_node("tools", ToolNode([forecast_aws_api,twelve_data_time_series,surface_probability_aws_api]))
    graph.add_node("extract_tool_outputs", extract_tool_outputs)
    graph.add_node("planner_trade_agent", planner_agent)
    graph.add_node("final", generate_trade_agent)    

    # router
    graph.set_entry_point("start")

    graph.add_edge("start", "fanout")
    graph.add_edge("fanout", "data_collection_llm")
    if USE_ABCG:
        graph.add_edge("fanout", "abcg_research")
    graph.add_edge("fanout", "economic_calendar")

    graph.add_edge("data_collection_llm", "planner")
    if USE_ABCG:
        graph.add_edge("abcg_research", "planner")
    graph.add_edge("economic_calendar", "planner")
    graph.add_edge("planner", "tools")
    graph.add_edge("tools", "extract_tool_outputs")
    graph.add_edge("extract_tool_outputs", "final")
    graph.add_edge("final", END)
    print("Trade graph built.")
    return graph.compile()

def build_trade2_graph():
    graph = StateGraph(DirectionState)
    graph.add_node("start", start_trade_queued_node)
    graph.add_node("fanout", lambda s: s)
    graph.add_node("fanout2", lambda s: s)

    graph.add_node("data_collection_llm", data_collection_llm_agent)
    if USE_ABCG:
        graph.add_node("abcg_research", abcg_research_agent)
    graph.add_node("economic_calendar", economic_calendar_agent)
    graph.add_node("planner", planner_trade_agent)
    graph.add_node("planner_market", planner_market_data)
    graph.add_node("planner_forecast", planner_forecast)
    graph.add_node("planner_surface", planner_surface)
    graph.add_node("tools_market", ToolNode([twelve_data_time_series]))
    graph.add_node("tools_forecast", ToolNode([forecast_aws_api]))
    graph.add_node("tools_surface", ToolNode([surface_probability_aws_api]))
    graph.add_node("extract_tool_outputs", extract_tool_outputs)
    graph.add_node("planner_trade_agent", planner_agent)
    graph.add_node("final", generate_trade_agent)    

    # router
    graph.set_entry_point("start")

    graph.add_edge("start", "fanout")
    graph.add_edge("fanout", "data_collection_llm")
    if USE_ABCG:
        graph.add_edge("fanout", "abcg_research")
    graph.add_edge("fanout", "economic_calendar")
    graph.add_edge("data_collection_llm", "fanout2")
    if USE_ABCG:
        graph.add_edge("abcg_research", "fanout2")
    graph.add_edge("economic_calendar", "fanout2")
    graph.add_edge("fanout2", "planner_market")
    
    graph.add_edge("planner_market", "tools_market")
    graph.add_edge("tools_market", "planner_forecast")
    graph.add_edge("planner_forecast", "tools_forecast")
    graph.add_edge("tools_forecast", "planner_surface")
    graph.add_edge("planner_surface", "tools_surface")
    graph.add_edge("tools_surface", "extract_tool_outputs")

    graph.add_edge("extract_tool_outputs", "final")
    graph.add_edge("final", END)
    print("Trade v2. graph built.")
    return graph.compile()

def make_supabase_update_node(table: str, fields: dict, filter_key: str):
    start = time.time()
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    def node(state: dict) -> dict:
        body = state.get("body", {})
        value = body.get(filter_key)

        if not value:
            raise ValueError(f"{filter_key} missing")

        supabase.table(table).update(fields).eq("id", value).execute()
        return state
    end = time.time()
    print(f"Supabase update node created in {end - start:.2f} seconds.")
    return node

def extract_first_json(text: str) -> dict:
    """
    Extract and parse the first valid JSON object from a string.
    Safe against:
    - extra text before/after
    - multiple concatenated JSON objects
    """
    decoder = json.JSONDecoder()
    text = text.strip()

    try:
        obj, idx = decoder.raw_decode(text)
        return obj
    except json.JSONDecodeError as e:
        raise ValueError(f"No valid JSON found: {e}") from e
    
def has_nested_key(d: dict, keys: list[str]) -> bool:
    current = d
    for k in keys:
        if not isinstance(current, dict):
            return False
        if k not in current:
            return False
        current = current[k]
    return True

@app.post("/run")
async def run_webhook(request: Request):
    """
    AWS Lambda entrypoint
    """
    raw = None
    try:

        start = time.time()
        body = await request.json()
        if isinstance(body, str):
            body = json.loads(body)
        routed_body = body.get("body") if isinstance(body.get("body"), dict) else body
        job_id = body.get("job_id") or routed_body.get("job_id")

        state = {
            **body,
            "body": body, 
            "job_id": job_id,
            "messages": [],
            "tradeMessages": [],
            "articles": [],
            "macro_insight": "",
            "abcg_research": None if USE_ABCG else {"status": "disabled", "reason": "USE_ABCG_RESEARCH=false"},            "trade_setup": None,
            "economic_calendar": None,
            "market_data": None,
            "output": {},
            "error": None
        }

        # Begin best-effort per-request AI token-usage accounting (keyed by job_id).
        usage_tracking.begin(job_id)

        # state = body

        # print("********************BODY********************")
        # print(body)
        # print("********************BODY********************")

        if "reports" in str(routed_body.get("type", "")).lower():
            try:
                report_result = await report_graph.ainvoke({"raw_request": body})
                report_response = report_result.get("response")
                if (
                    not isinstance(report_response, dict)
                    or report_response.get("message") != "SENT"
                ):
                    raise RuntimeError("Report graph returned an invalid response")
                # Additive: attach AI usage if any was recorded for this job.
                _usage = usage_tracking.finish(job_id)
                if _usage and isinstance(report_response, dict):
                    report_response.setdefault("model", _usage["model"])
                    report_response.setdefault("usage", _usage["usage"])
                return report_response
            except Exception as report_error:
                logger.exception("Report workflow failed")
                return JSONResponse(
                    status_code=500,
                    content={
                        "job_id": job_id,
                        "message": "ERROR",
                        "error": short_report_error(report_error),
                    },
                )
        elif body.get("mode", "") == "trade_generation":
            result = await build_trade2_graph().ainvoke(state)
            raw = result["trade_generation_output"]
            # print("********************RISK_SURFACE********************")
            # print(has_nested_key(raw,["risk_surface"]))
            # print("********************RISK_SURFACE********************")
        else:
            result = await build_run_graph().ainvoke(state)
            raw = result["output"]["final_answer"]

        # print("[MAIN]Parsed LLM output:", raw)

        if isinstance(raw, str):
            clean = strip_json_fences(raw)
            parsed = json.loads(clean)
        elif isinstance(raw, dict):
            parsed = raw
        else:
            raise TypeError(f"Unexpected output type: {type(raw)}")
        print(f"[macro]type of raw is {type(parsed)}")

        supabase_response = supabase_update_job_status(state,{ 
                "job_id" : job_id,
                "message": {"content" : { "content": raw }} }
                )
        
        print(f"Supabase response status : {supabase_response}")
        
        # clean = strif_json_fences(raw)
        # parsed = json.loads(clean)

        end = time.time()
        print(f"Total Lambda execution completed in {end - start:.2f} seconds.")
        response_payload = {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": {
                "message" : {
                "status" : "done",
                "job_id" : job_id,
                "message": {"content" : { "content": raw}} }
                },
            "message": {
                "message" : {
                "status" : "done",
                "job_id" : job_id,
                "message": {"content" : { "content": raw  }} }
                }
        }
        # Additive: surface AI model + token usage at the top level for the edge
        # proxies. Only present when usage was actually recorded for this job.
        _usage = usage_tracking.finish(job_id)
        if _usage:
            response_payload["model"] = _usage["model"]
            response_payload["usage"] = _usage["usage"]
        return response_payload

    except Exception as e:
        usage_tracking.discard(job_id)
        supabase_response = supabase_update_job_status(state,{
            "job_id" : job_id,
            "message": {"content" : { "content": raw }} },
            "error"
            )
        return {
            "statusCode": 500,
            "body": json.dumps({
                "error": str(e)
            })
        }
