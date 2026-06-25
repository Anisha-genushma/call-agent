"""
RAG Pipeline — Gemini SDK Embeddings + pure-Python cosine similarity
---------------------------------------------------------------------
Uses google-genai SDK (already in requirements.txt) with
gemini-embedding-001 model instead of sentence-transformers + FAISS.

Memory footprint:
  OLD: all-MiniLM-L6-v2 + FAISS  ~400 MB
  NEW: Gemini SDK embedding        ~15 MB  (no local model loaded)
"""

import json
import math
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional

from google import genai

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

DATA_PATH             = Path(__file__).parent.parent / "data" / "hotel_knowledge.json"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"

DEFAULT_TOP_K        = 5
MIN_RELEVANCE_SCORE  = 0.20
KEYWORD_BONUS_WEIGHT = 0.35

NUMERIC_INTENT_WORDS = {
    "how many", "number of", "total", "count", "rooms does",
    "how much", "price", "cost", "rate", "fee", "charge",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "did", "what", "when",
    "where", "who", "how", "why", "i", "you", "we", "can", "could",
    "would", "to", "of", "for", "in", "on", "at", "and", "or", "your",
    "my", "me", "please", "tell", "about", "have", "has", "with",
}


# ─────────────────────────────────────────────
# 1. Loader
# ─────────────────────────────────────────────

def load_knowledge_base() -> dict:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────
# 2. Chunker
# ─────────────────────────────────────────────

def chunk_knowledge_base(kb: dict) -> List[dict]:
    chunks = []

    hotel   = kb.get("hotel", {})
    loc     = hotel.get("location", {})
    contact = hotel.get("contact", {})

    chunks.append({
        "source": "hotel_identity",
        "text": (
            f"Hotel name: {hotel.get('name', '')}. "
            f"Tagline: {hotel.get('tagline', '')}. "
            f"Star rating: {hotel.get('star_rating', '')} stars."
        )
    })

    chunks.append({
        "source": "hotel_key_facts",
        "text": (
            f"The {hotel.get('name', 'hotel')} has a total of "
            f"{hotel.get('total_rooms', '')} rooms. "
            f"It is a {hotel.get('star_rating', '')}-star hotel located in "
            f"{loc.get('city', '')}, {loc.get('country', '')}. "
            f"Total room count: {hotel.get('total_rooms', '')} rooms."
        )
    })

    chunks.append({
        "source": "hotel_location",
        "text": (
            f"Address: {loc.get('address', '')}. "
            f"Landmark: {loc.get('landmark', '')}. "
            f"City: {loc.get('city', '')}, Country: {loc.get('country', '')}."
        )
    })

    chunks.append({
        "source": "hotel_contact",
        "text": (
            f"Front desk: {contact.get('front_desk', '')}. "
            f"Reservations: {contact.get('reservations', '')}. "
            f"Email: {contact.get('email', '')}. "
            f"WhatsApp: {contact.get('whatsapp', '')}."
        )
    })

    cico  = kb.get("check_in_check_out", {})
    early = cico.get("early_check_in", {})
    late  = cico.get("late_check_out", {})
    chunks.append({
        "source": "check_in_check_out",
        "text": (
            f"Check-in time: {cico.get('check_in_time', '')}. "
            f"Check-out time: {cico.get('check_out_time', '')}. "
            f"Early check-in: available {early.get('available', '')}, "
            f"subject to {early.get('subject_to', '')}, "
            f"fee: {early.get('fee', '')}, "
            f"complimentary if: {early.get('complimentary', '')}. "
            f"Late check-out: available until {late.get('until', '')}, "
            f"fee: {late.get('fee', '')}. "
            f"Express checkout: {cico.get('express_checkout', '')}."
        )
    })

    for room in kb.get("room_types", []):
        amenities = ", ".join(room.get("amenities", []))
        chunks.append({
            "source": f"room_{room.get('id', 'unknown').lower()}",
            "text": (
                f"Room: {room.get('name', '')}. "
                f"Size: {room.get('size_sqft', '')} sq ft. "
                f"Bed: {room.get('bed_type', '')}. "
                f"Max occupancy: {room.get('max_occupancy', '')} guests. "
                f"Floors: {room.get('floor_range', '')}. "
                f"View: {room.get('view', '')}. "
                f"Price: INR {room.get('price_per_night_inr', '')} per night. "
                f"Description: {room.get('description', '')}. "
                f"Amenities: {amenities}."
            )
        })

    for dining in kb.get("dining", []):
        timings    = dining.get("timings", {})
        timing_str = ", ".join(f"{k}: {v}" for k, v in timings.items())
        cuisine    = ", ".join(dining.get("cuisine", []))
        chunks.append({
            "source": f"dining_{dining.get('name', '').split()[0].lower()}",
            "text": (
                f"Restaurant: {dining.get('name', '')}. "
                f"Type: {dining.get('type', '')}. "
                f"Location: {dining.get('location', '')}. "
                f"Timings: {timing_str}. "
                f"Cuisine: {cuisine}. "
                f"Dress code: {dining.get('dress_code', '')}. "
                f"Reservations: {dining.get('reservations', '')}. "
                f"Average cost: INR "
                f"{dining.get('average_cost_per_person_inr', dining.get('surcharge_inr', ''))} "
                f"per person. "
                f"Highlights: {dining.get('highlights', '')}."
            )
        })

    fac = kb.get("facilities_and_amenities", {})

    pool = fac.get("pool", {})
    if pool:
        chunks.append({
            "source": "facility_pool",
            "text": (
                f"Swimming Pool: {pool.get('name', '')}. "
                f"Location: {pool.get('location', '')}. "
                f"Timings: {pool.get('timings', '')}. "
                f"Type: {pool.get('type', '')}. "
                f"Pool bar: {pool.get('pool_bar', '')}. "
                f"Pool bar timings: {pool.get('pool_bar_timings', '')}."
            )
        })

    spa = fac.get("spa", {})
    if spa:
        treatments = ", ".join(spa.get("treatments", []))
        chunks.append({
            "source": "facility_spa",
            "text": (
                f"Spa: {spa.get('name', '')}. "
                f"Location: {spa.get('location', '')}. "
                f"Timings: {spa.get('timings', '')}. "
                f"Treatments: {treatments}. "
                f"Advance booking: {spa.get('advance_booking', '')}. "
                f"Contact: {spa.get('contact', '')}."
            )
        })

    gym = fac.get("gym", {})
    if gym:
        equipment = ", ".join(gym.get("equipment", []))
        trainer   = gym.get("personal_trainer", {})
        chunks.append({
            "source": "facility_gym",
            "text": (
                f"Gym: {gym.get('name', '')}. "
                f"Location: {gym.get('location', '')}. "
                f"Timings: {gym.get('timings', '')}. "
                f"Equipment: {equipment}. "
                f"Personal trainer available: {trainer.get('available', '')}. "
                f"Trainer cost: INR {trainer.get('cost_per_session_inr', '')} per session."
            )
        })

    biz = fac.get("business_center", {})
    if biz:
        services = ", ".join(biz.get("services", []))
        chunks.append({
            "source": "facility_business_center",
            "text": (
                f"Business Center: location {biz.get('location', '')}. "
                f"Timings: {biz.get('timings', '')}. "
                f"Services: {services}."
            )
        })

    parking = fac.get("parking", {})
    if parking:
        chunks.append({
            "source": "facility_parking",
            "text": (
                f"Parking: valet available: {parking.get('valet_available', '')}. "
                f"Self-parking: {parking.get('self_parking', '')}. "
                f"Cost: INR {parking.get('cost_per_day_inr', '')} per day. "
                f"EV charging: {parking.get('ev_charging', '')}."
            )
        })

    laundry = fac.get("laundry", {})
    if laundry:
        chunks.append({
            "source": "facility_laundry",
            "text": (
                f"Laundry: same-day service: {laundry.get('same_day_service', '')}. "
                f"Express service: {laundry.get('express_service', '')}. "
                f"Timings: {laundry.get('timings', '')}."
            )
        })

    for venue in kb.get("meeting_and_events", []):
        features = ", ".join(venue.get("features", []))
        chunks.append({
            "source": f"venue_{venue.get('name', '').split()[0].lower()}",
            "text": (
                f"Event venue: {venue.get('name', '')}. "
                f"Capacity: {venue.get('capacity', '')} people. "
                f"Type: {venue.get('type', '')}. "
                f"Location: {venue.get('location', '')}. "
                f"Features: {features}."
            )
        })

    transport = kb.get("transportation", {})
    airport   = transport.get("airport_transfer", {})
    local     = transport.get("local_transport", {})
    shuttle   = local.get("hotel_shuttle_to_mall", {})
    chunks.append({
        "source": "transportation",
        "text": (
            f"Airport transfer to {airport.get('airport', '')} "
            f"({airport.get('distance_km', '')} km): "
            f"Sedan INR {airport.get('sedan_cost_inr', '')}, "
            f"SUV INR {airport.get('suv_cost_inr', '')}. "
            f"Booking: {airport.get('booking', '')}. "
            f"Cab on call: {local.get('cab_on_call', '')}, partner: {local.get('partner', '')}. "
            f"Rental cars: {local.get('rental_cars', '')}. "
            f"Hotel shuttle to {shuttle.get('destination', '')}: "
            f"{shuttle.get('schedule', '')}."
        )
    })

    policies     = kb.get("policies", {})
    cancellation = policies.get("cancellation", {})
    pets         = policies.get("pets", {})
    smoking      = policies.get("smoking", {})
    children     = policies.get("children", {})

    chunks.append({
        "source": "policy_cancellation",
        "text": (
            f"Cancellation policy: {cancellation.get('standard', '')}. "
            f"Non-refundable rates: {cancellation.get('non_refundable_rate', '')}. "
            f"No-show: {cancellation.get('no_show', '')}."
        )
    })
    chunks.append({
        "source": "policy_pets_smoking",
        "text": (
            f"Pets allowed: {pets.get('allowed', '')}. Note: {pets.get('note', '')}. "
            f"Smoking policy: {smoking.get('policy', '')}. "
            f"Designated smoking area: {smoking.get('designated_areas', '')}."
        )
    })
    chunks.append({
        "source": "policy_children_id",
        "text": (
            f"Children policy: {children.get('complimentary_age', '')}. "
            f"Extra bed cost: INR {children.get('extra_bed_cost_inr', '')} per night. "
            f"Baby cot: {children.get('baby_cot', '')}. "
            f"ID proof required: {policies.get('id_proof', '')}."
        )
    })

    loyalty     = kb.get("loyalty_program", {})
    benefits    = loyalty.get("benefits", {})
    benefit_str = ". ".join(f"{tier}: {desc}" for tier, desc in benefits.items())
    chunks.append({
        "source": "loyalty_program",
        "text": (
            f"Loyalty program: {loyalty.get('name', '')}. "
            f"Tiers: {', '.join(loyalty.get('tiers', []))}. "
            f"Benefits — {benefit_str}. "
            f"Enrollment: {loyalty.get('enrollment', '')}."
        )
    })

    for faq in kb.get("faq", []):
        q = faq.get("question", "")
        a = faq.get("answer", "")
        if q and a:
            chunks.append({
                "source": "faq",
                "text": f"Q: {q} A: {a}"
            })

    return chunks


# ─────────────────────────────────────────────
# 3. Query analysis
# ─────────────────────────────────────────────

def analyze_query(query: str) -> dict:
    q_lower = query.lower()
    wants_number       = any(phrase in q_lower for phrase in NUMERIC_INTENT_WORDS)
    has_digit_question = bool(re.search(r"\bhow (many|much)\b", q_lower))
    tokens   = re.findall(r"[a-zA-Z0-9]+", q_lower)
    keywords = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    intent = "general"
    if wants_number or has_digit_question:
        intent = "numeric_fact"
    elif any(w in q_lower for w in ("cancel", "refund", "policy")):
        intent = "policy"
    elif any(w in q_lower for w in ("price", "cost", "rate", "fee", "charge")):
        intent = "pricing"
    elif any(w in q_lower for w in ("restaurant", "dining", "food", "breakfast", "eat")):
        intent = "dining"
    elif any(w in q_lower for w in ("room", "suite", "bed", "occupancy")):
        intent = "room_info"

    return {
        "raw_query":    query,
        "intent":       intent,
        "wants_number": wants_number or has_digit_question,
        "keywords":     keywords,
    }


# ─────────────────────────────────────────────
# 4. Gemini SDK Vector Store
# ─────────────────────────────────────────────

def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set.")
    return genai.Client(api_key=api_key)


def _embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts using Gemini SDK.
    Uses embed_content per text (SDK handles batching internally).
    """
    client = _get_client()
    embeddings = []
    for text in texts:
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=text,
        )
        embeddings.append(response.embeddings[0].values)
    return embeddings


def _embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    client = _get_client()
    response = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=query,
    )
    return response.embeddings[0].values


def _dot(a: List[float], b: List[float]) -> float:
    """Dot product of two L2-normalised vectors = cosine similarity."""
    return sum(x * y for x, y in zip(a, b))


def _normalise(v: List[float]) -> List[float]:
    mag = math.sqrt(sum(x * x for x in v))
    if mag == 0:
        return v
    return [x / mag for x in v]


class GeminiVectorStore:
    def __init__(self, chunks: List[dict]):
        self.chunks = chunks

        print(f"  Embedding {len(chunks)} chunks via Gemini SDK ...")
        texts          = [c["text"] for c in chunks]
        raw_embeddings = _embed_texts(texts)
        self.embeddings = [_normalise(e) for e in raw_embeddings]

        # Pre-tokenise for keyword overlap scoring
        self._chunk_tokens = [
            set(re.findall(r"[a-zA-Z0-9]+", c["text"].lower())) for c in chunks
        ]
        print(f"  Index ready: {len(self.embeddings)} vectors, dim={len(self.embeddings[0])}")

    def _keyword_overlap_score(self, keywords: List[str], chunk_idx: int) -> float:
        if not keywords:
            return 0.0
        hits = sum(1 for kw in keywords if kw in self._chunk_tokens[chunk_idx])
        return hits / len(keywords)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        query_info: Optional[dict] = None,
        min_relevance: float = MIN_RELEVANCE_SCORE,
    ) -> List[Tuple[dict, float]]:
        if query_info is None:
            query_info = analyze_query(query)

        q_emb        = _normalise(_embed_query(query))
        keywords     = query_info.get("keywords", [])
        wants_number = query_info.get("wants_number", False)

        scored = []
        for idx, chunk_emb in enumerate(self.embeddings):
            cosine   = _dot(q_emb, chunk_emb)
            kw_score = self._keyword_overlap_score(keywords, idx)
            hybrid   = cosine + KEYWORD_BONUS_WEIGHT * kw_score

            if wants_number and any(ch.isdigit() for ch in self.chunks[idx]["text"]):
                hybrid += 0.05

            scored.append((idx, hybrid))

        scored.sort(key=lambda p: p[1], reverse=True)
        filtered = [(idx, s) for idx, s in scored if s >= min_relevance]
        if not filtered and scored:
            filtered = scored[:1]

        return [(self.chunks[idx], score) for idx, score in filtered[:top_k]]


# ─────────────────────────────────────────────
# 5. Singleton
# ─────────────────────────────────────────────

_vector_store: Optional[GeminiVectorStore] = None


def get_vector_store() -> GeminiVectorStore:
    global _vector_store
    if _vector_store is None:
        kb            = load_knowledge_base()
        chunks        = chunk_knowledge_base(kb)
        _vector_store = GeminiVectorStore(chunks)
    return _vector_store


# ─────────────────────────────────────────────
# 6. Public retrieval function
# ─────────────────────────────────────────────

def retrieve_context(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    query_info = analyze_query(query)
    store      = get_vector_store()
    results    = store.search(query, top_k=top_k, query_info=query_info)

    if not results:
        return (
            "No specific information found in the knowledge base. "
            "Answer based on general hotel knowledge, or direct the "
            "guest to the front desk if no reasonable answer exists."
        )

    parts = [
        f"[Query analysis] Detected intent: {query_info['intent']}; "
        f"looking for a specific number/figure: {query_info['wants_number']}."
    ]

    for i, (chunk, score) in enumerate(results, 1):
        parts.append(
            f"[{i}] (source: {chunk['source']}, relevance: {score:.3f})\n{chunk['text']}"
        )

    parts.append(
        "[Reasoning checklist] Before answering: (1) Re-read the guest's "
        "question and identify every sub-part that needs an answer. "
        "(2) For each sub-part, locate the exact fact, number, or name in "
        "the numbered information above. (3) If a needed fact is missing "
        "from the information above, say so plainly rather than guessing. "
        "(4) Double-check any numbers or names you are about to state "
        "match the information above exactly."
    )

    return "\n\n".join(parts)