Hotel AI Suite
A unified FastAPI platform combining three AI-powered tools for modern hospitality operations, all powered by Google Gemini and (optionally) Twilio for voice calls.
Tool	Route	Description
📞 AI Call Receptionist	/receptionist/	Simulates or deploys an AI voice agent that greets callers, collects guest details, and can hand off to Twilio for real phone calls.
💬 FAQ Voicebot	/faq/	A RAG-based chat/voice assistant that answers guest questions using hotel knowledge data, powered by Gemini + FAISS semantic search.
🎧 Call Sentiment Analyzer	/analyzer/	Upload a call recording to get an automatic transcript plus sentiment/quality analysis.
A landing page at / links to all three tools.
Project Structure
hotel_ai_suite_updated/
├── main.py                     # FastAPI app entrypoint — mounts all 3 projects
├── models.py                   # Pydantic models (Analyzer & Receptionist)
├── gemini_service.py           # Gemini calls for transcription & sentiment analysis
├── requirements.txt
├── .env                        # GEMINI_API_KEY goes here (not committed)
├── receptionist.html           # Receptionist simulator UI
│
├── app/
│   └── agent.py                 # AI Call Receptionist agent logic
│
├── faq_voicebot/                 # Project 2 — FAQ Voicebot
│   ├── app/
│   │   └── rag_pipeline.py       # RAG: embeddings, FAISS vector store, query analysis
│   ├── data/
│   │   └── hotel_knowledge.json  # Source-of-truth hotel facts used for answers
│   ├── static/
│   │   ├── faq_style.css
│   │   └── faq_script.js
│   └── templates/
│       └── index.html
│
└── frontend/                     # Project 3 — Call Sentiment Analyzer UI
    ├── index.html
    └── style.css
Prerequisites
Python 3.10+
A Google Gemini API key
(Optional) A Twilio account, only needed if you want real inbound/outbound phone calls for the Receptionist
Setup
Clone / extract the project, then move into the project root (the folder containing main.py).
Create a virtual environment (recommended):
Install dependencies:
Configure environment variables. Create a .env file in the project root:
Run the app:
Open your browser at:
 
This shows the landing page with links to all three tools.
Note: On startup, the app builds a FAISS vector index for the FAQ Voicebot from faq_voicebot/data/hotel_knowledge.json. This happens once via the FastAPI lifespan hook and may take a few seconds the first time.
Tools in Detail
1. AI Call Receptionist (/receptionist/)
GET /receptionist/ — Simulator UI
POST /receptionist/api/call/start — Start a simulated call
POST /receptionist/api/call/respond — Send a caller response, get the agent's reply
POST /receptionist/api/call/end — End the call and generate a summary
GET /receptionist/api/call/state — Get current call state
GET /receptionist/api/call/summaries — Get past call summaries
POST /receptionist/api/call/toggle-human — Hand off to/from a human agent
POST /receptionist/twilio/voice / POST /receptionist/twilio/gather — Twilio webhooks for real phone calls
2. FAQ Voicebot (/faq/)
GET /faq/ — Chat UI
GET /faq/health — Health check (model name, whether API key is set)
POST /faq/chat — Send a guest question (+ conversation history) and get a grounded answer
The voicebot uses a RAG pipeline: it retrieves the most relevant facts from hotel_knowledge.json using FAISS similarity search, then asks Gemini to answer using only those facts — it's instructed never to invent hotel details, prices, or hours.
3. Call Sentiment Analyzer (/analyzer/)
GET /analyzer/ — Upload UI
POST /analyzer/api/transcribe — Upload an audio file (wav, mp3, m4a, aac, ogg, flac, webm, aiff — up to 200 MB), get back a transcript
POST /analyzer/api/analyze — Submit a transcript, get back sentiment/quality analysis
GET /analyzer/api/health — Health check
Tech Stack
Backend: FastAPI, Uvicorn, Pydantic
AI: Google Gemini (google-generativeai, google-genai), gemini-3.1-flash-lite for FAQ chat
RAG: sentence-transformers for embeddings, faiss-cpu for vector search
Audio: mutagen for duration/metadata
Telephony (optional): Twilio webhooks for the Receptionist
Frontend: Plain HTML/CSS/JS (Jinja2 templates for the FAQ Voicebot)
Notes
All three tools share a single FastAPI process and port — there's no need to run separate servers.
The .env file should never be committed to version control; it holds your GEMINI_API_KEY.
CORS is currently open to all origins (allow_origins=["*"]) for ease of local development — restrict this before deploying publicly.
http://127.0.0.1:8000/
uvicorn main:app --reload
GEMINI_API_KEY=your_gemini_api_key_here
pip install -r requirements.txt
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
Sign in - Google Accounts
 