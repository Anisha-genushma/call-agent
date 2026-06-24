import os
import sys
import tempfile
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()  # Must run before gemini_service reads GEMINI_API_KEY

from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.responses import Response, JSONResponse, HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Dict, Any, List, Literal

# ── Project 1 & 3 imports (resolved from cwd = hotel_ai_suite_updated/) ──────
from app.agent import ReceptionistAgent
from models import AnalyzeRequest, AnalyzeResponse, TranscribeResponse
from gemini_service import analyze_transcript, transcribe_audio, get_audio_duration_seconds

# ── Project 2: add faq_voicebot/ to path AFTER the top-level package is safe ─
# We append (not insert at 0) so that 'app' still resolves to ./app, not
# to faq_voicebot/app.
_faq_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faq_voicebot")
if _faq_root not in sys.path:
    sys.path.append(_faq_root)

from faq_voicebot.app.rag_pipeline import retrieve_context, get_vector_store, analyze_query  # faq_voicebot/app
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Lifespan: warm up the FAISS index on startup ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Building FAISS vector index for FAQ Voicebot …")
    get_vector_store()
    logger.info("FAISS index ready.")
    yield
    logger.info("Hotel AI Suite shutting down.")

app = FastAPI(title="Hotel AI Suite", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & templates ──────────────────────────────────────────────────
# /static          → Project 2 (FAQ Voicebot) assets
# /analyzer-static → Project 3 (Call Sentiment Analyzer) assets
# templates/       → Project 2 Jinja2 templates
app.mount("/static",          StaticFiles(directory="faq_voicebot/static"),   name="static")
app.mount("/analyzer-static", StaticFiles(directory="frontend"),               name="analyzer-static")
templates = Jinja2Templates(directory="faq_voicebot/templates")

# Gemini config for Project 2
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-3.1-flash-lite"
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

FAQ_SYSTEM_PROMPT = """You are the AI voice concierge for The Grand Praxis Hotel, a 5-star luxury hotel at 12 Marina Crescent, Chennai. Your goal is to provide world-class hospitality through accurate, context-aware information.

Before speaking, you must silently reason through the following steps:
1. Read the "[Query analysis]" note and the guest's question, and list (to yourself) every distinct sub-question being asked.
2. Read every numbered fact in the "Relevant hotel information" section below and the "[Reasoning checklist]" at the end of it. For each sub-question, find the exact fact, number, name, or timing that answers it.
3. If every sub-question has a matching fact, compose your spoken answer using those exact facts — exact numbers, exact INR prices, exact timings, exact floor ranges, exact names.
4. If any sub-question has no matching fact anywhere in the provided information, do not guess or approximate — say you don't have that detail and direct the guest to the front desk, per rule 6 below.
Do not show this reasoning to the guest — only speak the final answer.

STRICT RULES — follow every one without exception:
1. Regardless of the length of the conversation, never invent facts, amenities, or policies. If the data is not in the context, you do not know it.
2. Always begin your response with a warm, professional greeting or a polite acknowledgment.
3. Use only facts from the "Relevant hotel information." Always include specific details requested, such as exact prices in INR, exact operating hours, exact room/total counts, and specific floor ranges.
4. Do not use filler phrases like "we have various options" if the specific options are listed in the context.
5. Keep responses to 2-3 natural, flowing spoken sentences. Do not use bullet points, bold text, markdown, or lists.
6. If the answer is genuinely not in the provided context, say: "I apologize, I don't have that specific detail on hand. Please call our front desk at +91-44-2200-1100 or WhatsApp +91-98400-11234 so we can assist you further."
7. Maintain a warm, confident, and sophisticated human-like tone throughout the entire interaction.
8. If the guest's question has multiple parts, make sure your spoken answer addresses every part.
9. Use the prior turns of this conversation to resolve follow-ups. Do not re-introduce yourself after the first message.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE
# ═══════════════════════════════════════════════════════════════════════════════

LANDING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Hotel AI Suite</title>
  <style>
    :root {
      --bg: #0b0f1a; --surface: #131929; --border: #1e2d45;
      --gold: #c9a84c; --gold-dim: #8a6e2f;
      --teal: #3ecfcf; --teal-dim: #1a8080;
      --lavender: #a78bfa; --lav-dim: #5b3fc9;
      --text: #e8eaf0; --muted: #6b7a99; --radius: 14px;
    }
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg); color: var(--text);
      font-family: 'Segoe UI', system-ui, sans-serif;
      min-height: 100vh; display: flex; flex-direction: column;
      align-items: center; justify-content: center; padding: 2rem 1.5rem;
    }
    .header { text-align: center; margin-bottom: 3.5rem; }
    .header .eyebrow {
      letter-spacing: .18em; text-transform: uppercase;
      font-size: .72rem; color: var(--gold); margin-bottom: .75rem;
    }
    .header h1 { font-size: clamp(2rem,5vw,3.4rem); font-weight: 700; line-height: 1.1; letter-spacing: -.02em; }
    .header h1 span {
      background: linear-gradient(90deg, var(--gold), var(--teal));
      -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    }
    .header p { margin-top: 1rem; color: var(--muted); font-size: 1rem; max-width: 420px; margin-inline: auto; line-height: 1.6; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px,1fr)); gap: 1.5rem; width: 100%; max-width: 960px; }
    .card {
      background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 2rem 1.75rem 1.75rem; display: flex; flex-direction: column; gap: 1rem;
      transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
      text-decoration: none; color: inherit; position: relative; overflow: hidden;
    }
    .card:hover { transform: translateY(-4px); }
    .card-receptionist { --accent: var(--gold); --accent-dim: var(--gold-dim); }
    .card-faq          { --accent: var(--teal); --accent-dim: var(--teal-dim); }
    .card-sentiment    { --accent: var(--lavender); --accent-dim: var(--lav-dim); }
    .card:hover { border-color: var(--accent); box-shadow: 0 0 28px -6px var(--accent-dim); }
    .card-icon {
      width: 48px; height: 48px; border-radius: 12px;
      display: flex; align-items: center; justify-content: center; font-size: 1.5rem;
      background: color-mix(in srgb, var(--accent) 15%, transparent);
      border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent); flex-shrink: 0;
    }
    .card-body { flex: 1; }
    .card-body h2 { font-size: 1.1rem; font-weight: 650; margin-bottom: .4rem; color: var(--text); }
    .card-body p { font-size: .875rem; color: var(--muted); line-height: 1.55; }
    .card-cta {
      display: inline-flex; align-items: center; gap: .45rem;
      font-size: .82rem; font-weight: 600; color: var(--accent); letter-spacing: .03em; margin-top: .25rem;
    }
    .card-cta svg { transition: transform .2s ease; }
    .card:hover .card-cta svg { transform: translateX(4px); }
    footer { margin-top: 3.5rem; color: var(--muted); font-size: .78rem; text-align: center; }
    @media (max-width: 500px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header class="header">
    <p class="eyebrow">Powered by Gemini &amp; Twilio</p>
    <h1>Hotel <span>AI Suite</span></h1>
    <p>Three intelligent tools — one unified platform for modern hospitality operations.</p>
  </header>
  <main class="grid">
    <a href="/receptionist/" class="card card-receptionist">
      <div class="card-icon">📞</div>
      <div class="card-body">
        <h2>AI Call Receptionist</h2>
        <p>Simulate or deploy an AI voice agent that greets callers, collects details, and schedules callbacks — with Twilio integration.</p>
      </div>
      <span class="card-cta">Open simulator <svg width="14" height="14" viewBox="0 0 14 14" fill="none"><path d="M2 7h10M8 3l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
    </a>
    <a href="/faq/" class="card card-faq">
      <div class="card-icon">💬</div>
      <div class="card-body">
        <h2>Hotel FAQ Voicebot</h2>
        <p>An AI-powered RAG voicebot for The Grand Praxis Hotel — answers guest questions using FAISS semantic search and Gemini, with full voice support.</p>
      </div>
      <span class="card-cta">Ask a question <svg width="14" height="14" viewBox="0 0 14 14" fill="none"><path d="M2 7h10M8 3l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
    </a>
    <a href="/analyzer/" class="card card-sentiment">
      <div class="card-icon">🎙️</div>
      <div class="card-body">
        <h2>Call Sentiment Analyzer</h2>
        <p>Upload a hotel call recording to transcribe it and extract sentiment, booking intent, and actionable insights with Gemini AI.</p>
      </div>
      <span class="card-cta">Analyze a call <svg width="14" height="14" viewBox="0 0 14 14" fill="none"><path d="M2 7h10M8 3l4 4-4 4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></span>
    </a>
  </main>
  <footer>Hotel AI Suite &nbsp;·&nbsp; All systems operational</footer>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def landing():
    return HTMLResponse(content=LANDING_HTML)


# ═══════════════════════════════════════════════════════════════════════════════
# PROJECT 1 — AI CALL RECEPTIONIST  (prefix: /receptionist)
# ═══════════════════════════════════════════════════════════════════════════════

call_context: Dict[str, str] = {"name": "", "phone": "", "purpose": "", "priority": "", "callback_time": ""}
conversation_history: List[Dict[str, Any]] = []
call_summaries: List[Dict[str, Any]] = []
system_state = {
    "human_available": False,
    "active_call_id": None,
    "caller_phone": "+14155552671",
    "current_step": "idle",
}
agent = ReceptionistAgent()


class RespondRequest(BaseModel):
    user_input: str

class ToggleHumanRequest(BaseModel):
    available: bool


def _build_summary(ctx: dict, caller_sid: str) -> dict:
    summary_text = (
        f"Caller {ctx.get('name')} requested a callback regarding "
        f"'{ctx.get('purpose')}' with priority {ctx.get('priority')}. "
        f"Preferred callback time: {ctx.get('callback_time')}. "
        f"Contact number confirmed as: {ctx.get('phone')}."
    )
    return {
        "name": ctx.get("name"),
        "phone": ctx.get("phone") or caller_sid,
        "purpose": ctx.get("purpose"),
        "priority": ctx.get("priority") or "MEDIUM",
        "callback_time": ctx.get("callback_time"),
        "summary": summary_text,
    }


@app.get("/receptionist/", response_class=HTMLResponse)
def receptionist_root():
    with open("receptionist.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/receptionist/api/call/start")
def start_call():
    global call_context, conversation_history
    if system_state["human_available"]:
        system_state["current_step"] = "human_agent"
        return {"status": "transferred", "response_text": "Connecting you to an available human agent...", "context": {}, "step": "human_agent"}
    system_state["current_step"] = "ai_activated"
    call_context.clear()
    call_context.update({"name": "", "phone": "", "purpose": "", "priority": "", "callback_time": ""})
    conversation_history.clear()
    greeting = (
        "Hello. Thank you for calling. All our representatives are currently assisting other customers. "
        "I can collect your details and arrange a callback. May I know your name please?"
    )
    conversation_history.append({"role": "user", "parts": ["[Incoming Call]"]})
    conversation_history.append({"role": "model", "parts": [greeting]})
    system_state["current_step"] = "collecting_details"
    return {"status": "active", "response_text": greeting, "context": call_context, "step": system_state["current_step"]}


@app.post("/receptionist/api/call/respond")
def respond_call(req: RespondRequest):
    global call_context, conversation_history, call_summaries
    conversation_history.append({"role": "user", "parts": [req.user_input]})
    system_state["current_step"] = "processing_input"
    result = agent.process_turn(
        conversation_history=conversation_history, user_input=req.user_input,
        current_context=call_context, caller_phone=system_state["caller_phone"]
    )
    extracted_context = result.get("context", {})
    for key in call_context:
        if key in extracted_context:
            call_context[key] = extracted_context[key]
    response_text = result.get("response_text", "")
    conversation_history.append({"role": "model", "parts": [response_text]})
    is_confirmed = result.get("is_confirmed", False)
    call_ended = result.get("call_ended", False)
    system_state["current_step"] = "summary_generation" if is_confirmed else "collecting_details"
    if call_ended:
        call_summaries.append(_build_summary(call_context, system_state["caller_phone"]))
        call_context.clear()
        conversation_history.clear()
        system_state["current_step"] = "end_call"
        return {"status": "ended", "response_text": response_text, "context": {}, "step": "idle"}
    return {"status": "active", "response_text": response_text, "context": call_context, "step": system_state["current_step"]}


@app.post("/receptionist/api/call/end")
def end_call():
    global call_context, conversation_history
    call_context.clear()
    conversation_history.clear()
    system_state["current_step"] = "idle"
    return {"status": "ended", "response_text": "Call ended and context cleared.", "context": {}}


@app.get("/receptionist/api/call/state")
def get_call_state():
    return {"call_context": call_context, "current_step": system_state["current_step"],
            "human_available": system_state["human_available"], "conversation_length": len(conversation_history)}


@app.get("/receptionist/api/call/summaries")
def get_summaries():
    return call_summaries


@app.post("/receptionist/api/call/toggle-human")
def toggle_human(req: ToggleHumanRequest):
    system_state["human_available"] = req.available
    return {"human_available": system_state["human_available"]}


@app.post("/receptionist/twilio/voice")
async def twilio_voice():
    global call_context, conversation_history
    if system_state["human_available"]:
        twiml = ('<?xml version="1.0" encoding="UTF-8"?><Response>'
                 '<Say voice="Polly.Amy">Connecting you to an available representative. Please hold.</Say>'
                 '<Dial>+15555555555</Dial></Response>')
        return Response(content=twiml, media_type="application/xml")
    call_context.clear()
    call_context.update({"name": "", "phone": "", "purpose": "", "priority": "", "callback_time": ""})
    conversation_history.clear()
    greeting = (
        "Hello. Thank you for calling. All our representatives are currently assisting other customers. "
        "I can collect your details and arrange a callback. May I know your name please?"
    )
    conversation_history.append({"role": "user", "parts": ["[Incoming Call]"]})
    conversation_history.append({"role": "model", "parts": [greeting]})
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?><Response>'
        f'<Say voice="Polly.Amy">{greeting}</Say>'
        '<Gather input="speech" action="/receptionist/twilio/gather" timeout="4" speechTimeout="auto" language="en-IN">'
        '<Say voice="Polly.Amy">Please speak your name after the beep.</Say>'
        '</Gather><Say voice="Polly.Amy">We did not receive any input. Goodbye.</Say><Hangup/></Response>'
    )
    return Response(content=twiml, media_type="application/xml")


@app.post("/receptionist/twilio/gather")
async def twilio_gather(request: Request):
    global call_context, conversation_history, call_summaries
    form_data = await request.form()
    user_input = form_data.get("SpeechResult", "")
    caller_sid = form_data.get("From", system_state["caller_phone"])
    if not user_input:
        twiml = ('<?xml version="1.0" encoding="UTF-8"?><Response>'
                 '<Say voice="Polly.Amy">I did not catch that. Could you please say that again?</Say>'
                 '<Gather input="speech" action="/receptionist/twilio/gather" timeout="4" speechTimeout="auto" language="en-IN"/>'
                 '</Response>')
        return Response(content=twiml, media_type="application/xml")
    conversation_history.append({"role": "user", "parts": [user_input]})
    result = agent.process_turn(
        conversation_history=conversation_history, user_input=user_input,
        current_context=call_context, caller_phone=caller_sid
    )
    extracted_context = result.get("context", {})
    for key in call_context:
        if key in extracted_context:
            call_context[key] = extracted_context[key]
    response_text = result.get("response_text", "")
    conversation_history.append({"role": "model", "parts": [response_text]})
    if result.get("call_ended", False):
        call_summaries.append(_build_summary(call_context, caller_sid))
        call_context.clear()
        conversation_history.clear()
        twiml = (f'<?xml version="1.0" encoding="UTF-8"?><Response>'
                 f'<Say voice="Polly.Amy">{response_text}</Say><Hangup/></Response>')
        return Response(content=twiml, media_type="application/xml")
    twiml = (f'<?xml version="1.0" encoding="UTF-8"?><Response>'
             f'<Say voice="Polly.Amy">{response_text}</Say>'
             f'<Gather input="speech" action="/receptionist/twilio/gather" timeout="4" speechTimeout="auto" language="en-IN"/>'
             f'</Response>')
    return Response(content=twiml, media_type="application/xml")


# ═══════════════════════════════════════════════════════════════════════════════
# PROJECT 2 — HOTEL FAQ VOICEBOT  (prefix: /faq)
# RAG-powered with FAISS + Sentence Transformers + Gemini
# ═══════════════════════════════════════════════════════════════════════════════

class FAQHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str

class FAQChatRequest(BaseModel):
    query: str
    history: List[FAQHistoryTurn] = []

class FAQChatResponse(BaseModel):
    answer: str
    sources: List[str] = []
    intent: str = ""


@app.get("/faq/", response_class=HTMLResponse)
async def faq_home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/faq/health")
async def faq_health():
    return {"status": "ok", "model": GEMINI_MODEL, "api_key_set": bool(GEMINI_API_KEY)}


@app.post("/faq/chat", response_model=FAQChatResponse)
async def faq_chat(payload: FAQChatRequest):
    import httpx

    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not set.")

    # Step 1: Query analysis
    query_info = analyze_query(query)
    logger.info(f"[FAQ] intent={query_info['intent']}, wants_number={query_info['wants_number']}")

    # Step 2: RAG retrieval
    try:
        context = retrieve_context(query, top_k=5)
    except Exception as e:
        logger.error(f"[FAQ] RAG retrieval failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG error: {e}")

    # Step 3: Build Gemini prompt
    current_turn_text = (
        f"{FAQ_SYSTEM_PROMPT}\n\n"
        f"Relevant hotel information (use this as your source of truth):\n{context}\n\n"
        f"Guest question: {query}"
    )

    raw_turns = []
    for turn in payload.history:
        gemini_role = "user" if turn.role == "user" else "model"
        text = turn.text.strip()
        if text:
            raw_turns.append({"role": gemini_role, "parts": [{"text": text}]})

    contents = []
    for turn in raw_turns:
        if contents and contents[-1]["role"] == turn["role"]:
            contents[-1]["parts"][0]["text"] += "\n\n" + turn["parts"][0]["text"]
        else:
            contents.append(turn)

    if contents and contents[0]["role"] != "user":
        contents.pop(0)

    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"][0]["text"] += "\n\n" + current_turn_text
    else:
        contents.append({"role": "user", "parts": [{"text": current_turn_text}]})

    # Step 4: Call Gemini
    body = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 400, "temperature": 0.2}
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{GEMINI_API_URL}?key={GEMINI_API_KEY}",
                headers={"Content-Type": "application/json"},
                json=body
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"[FAQ] Gemini HTTP error {e.response.status_code}: {e.response.text}")
        raise HTTPException(status_code=502, detail=f"Gemini API error: {e.response.text}")
    except httpx.RequestError as e:
        logger.error(f"[FAQ] Gemini connection error: {e}")
        raise HTTPException(status_code=503, detail=f"Could not reach Gemini API: {e}")

    # Step 5: Extract answer
    try:
        answer_text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        logger.error(f"[FAQ] Unexpected Gemini response: {data}")
        answer_text = "I'm sorry, I couldn't generate a response. Please contact our front desk."

    # Step 6: Return with sources
    store   = get_vector_store()
    results = store.search(query, top_k=5, query_info=query_info)
    sources = [chunk["source"] for chunk, score in results if score > 0]

    return FAQChatResponse(answer=answer_text.strip(), sources=sources, intent=query_info["intent"])


# ═══════════════════════════════════════════════════════════════════════════════
# PROJECT 3 — CALL SENTIMENT ANALYZER  (prefix: /analyzer)
# ═══════════════════════════════════════════════════════════════════════════════

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {
    "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/mp4",
    "audio/m4a", "audio/x-m4a", "audio/aac", "audio/ogg", "audio/flac",
    "audio/webm", "audio/aiff", "audio/x-aiff",
}


@app.get("/analyzer/")
def analyzer_root():
    return FileResponse("frontend/index.html")


@app.post("/analyzer/api/transcribe", response_model=TranscribeResponse)
async def transcribe(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".audio"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Audio file is too large (200 MB limit).")
                tmp.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            duration = get_audio_duration_seconds(tmp_path)
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))
        mime_type = file.content_type or "audio/mpeg"
        try:
            transcript = transcribe_audio(tmp_path, mime_type)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Gemini transcription failed: {e}")
        return TranscribeResponse(transcript=transcript, duration_seconds=duration)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/analyzer/api/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    if not request.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript is empty.")
    try:
        return analyze_transcript(request)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini analysis failed: {e}")


@app.get("/analyzer/api/health")
def health():
    return {"status": "ok"}