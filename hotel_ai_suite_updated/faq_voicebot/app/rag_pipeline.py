"""
RAG Pipeline — Sentence Transformers + FAISS  (v2, improved)
--------------------------------------------------------------
Matches the structure of hotel_knowledge_base.json:
  hotel, check_in_check_out, room_types, dining,
  facilities_and_amenities, meeting_and_events,
  transportation, policies, loyalty_program, faq

WHAT CHANGED IN THIS VERSION
-----------------------------
The voicebot was giving incomplete answers (e.g. it could not reliably
answer "how many rooms does the hotel have?"). Root causes and fixes:

1. CHUNKING WAS TOO COARSE
   The old pipeline crammed the hotel's name, tagline, address, star
   rating, total room count, and every contact number into a single
   chunk. Dense, multi-fact chunks produce "averaged out" embeddings
   that don't score well against any single specific question. We now
   split that into smaller, atomic chunks (identity, location, contact,
   "key facts") so a query like "how many rooms" matches a chunk whose
   *entire* embedding is about hotel-level facts/numbers, not a chunk
   that's mostly about addresses and phone numbers.

2. NO QUERY UNDERSTANDING / REASONING STEP
   Every query used the same fixed top_k similarity search, with no
   analysis of *what kind* of question was being asked (a number, a
   policy, a comparison, etc.). We add a lightweight `analyze_query()`
   step that classifies intent and extracts keywords, then uses that
   to (a) boost retrieval and (b) build an explicit "reasoning trace"
   that gets passed to the LLM so it double-checks the retrieved facts
   actually answer every part of the question.

3. PURE EMBEDDING SIMILARITY MISSED EXACT KEYWORD MATCHES
   Embedding search alone can rank a generic "hotel info" chunk below
   an unrelated chunk purely on semantic drift. We add a hybrid score:
   FAISS cosine similarity + a keyword/lexical overlap bonus. This is
   the standard fix for "RAG can't find an obviously-relevant chunk
   that contains the literal keyword/number being asked about."

4. NO RELEVANCE FLOOR / RE-RANKING
   The old code always returned exactly top_k chunks regardless of how
   relevant they were, padding the LLM's context with noise. We now
   over-fetch candidates, re-rank with the hybrid score, and only keep
   chunks above a minimum relevance floor (falling back gracefully if
   nothing clears the floor).
"""

import json
import re
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

DATA_PATH       = Path(__file__).parent.parent / "data" / "hotel_knowledge.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Retrieval tuning
DEFAULT_TOP_K        = 5      # chunks ultimately handed to the LLM
CANDIDATE_POOL_SIZE  = 12     # how many candidates FAISS pulls before re-ranking
MIN_RELEVANCE_SCORE  = 0.20   # floor on the hybrid score to avoid noisy chunks
KEYWORD_BONUS_WEIGHT = 0.35   # how much lexical overlap can boost cosine similarity

# Words that signal the guest wants a specific number/quantity — used to
# detect "factual/numeric" intent so we can boost chunks that contain digits.
NUMERIC_INTENT_WORDS = {
    "how many", "number of", "total", "count", "rooms does",
    "how much", "price", "cost", "rate", "fee", "charge",
}

# Generic stopwords excluded from keyword-overlap scoring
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
# 2. Chunker — mirrors the exact JSON schema
#    (now produces smaller, atomic chunks)
# ─────────────────────────────────────────────

def chunk_knowledge_base(kb: dict) -> List[dict]:
    chunks = []

    # ── Hotel: identity / tagline ──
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

    # ── Hotel: key numeric facts — kept SEPARATE and ATOMIC so a query
    #    like "how many rooms" matches a chunk that is entirely about
    #    hotel-level facts/numbers, not diluted by address/contact text.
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

    # ── Hotel: location ──
    chunks.append({
        "source": "hotel_location",
        "text": (
            f"Address: {loc.get('address', '')}. "
            f"Landmark: {loc.get('landmark', '')}. "
            f"City: {loc.get('city', '')}, Country: {loc.get('country', '')}."
        )
    })

    # ── Hotel: contact ──
    chunks.append({
        "source": "hotel_contact",
        "text": (
            f"Front desk: {contact.get('front_desk', '')}. "
            f"Reservations: {contact.get('reservations', '')}. "
            f"Email: {contact.get('email', '')}. "
            f"WhatsApp: {contact.get('whatsapp', '')}."
        )
    })

    # ── Check-in / Check-out ──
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

    # ── Room types — one chunk each ──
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

    # ── Dining — one chunk each ──
    for dining in kb.get("dining", []):
        timings = dining.get("timings", {})
        timing_str = ", ".join(f"{k}: {v}" for k, v in timings.items())
        cuisine = ", ".join(dining.get("cuisine", []))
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

    # ── Facilities ──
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

    # ── Meeting & Events — one chunk each ──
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

    # ── Transportation ──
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

    # ── Policies ──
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

    # ── Loyalty Program ──
    loyalty  = kb.get("loyalty_program", {})
    benefits = loyalty.get("benefits", {})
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

    # ── FAQ — one chunk each (kept separate, not merged) ──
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
# 3. Query analysis ("reasoning" step before retrieval)
# ─────────────────────────────────────────────

def analyze_query(query: str) -> dict:
    """
    Lightweight reasoning step run BEFORE retrieval. It classifies what
    *kind* of answer the guest is looking for and pulls out the keywords
    that retrieval/re-ranking should weight most heavily.

    This is intentionally cheap (regex/keyword based, no extra model
    call) so it doesn't add latency to a voice assistant, but it gives
    us a structured signal to (a) bias retrieval toward the right
    chunks and (b) tell the LLM explicitly what it must verify before
    answering.
    """
    q_lower = query.lower()

    wants_number = any(phrase in q_lower for phrase in NUMERIC_INTENT_WORDS)
    has_digit_question = bool(re.search(r"\bhow (many|much)\b", q_lower))

    # Pull out simple keyword tokens (drop stopwords/punctuation) for
    # lexical-overlap scoring against candidate chunks.
    tokens = re.findall(r"[a-zA-Z0-9]+", q_lower)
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
        "raw_query": query,
        "intent": intent,
        "wants_number": wants_number or has_digit_question,
        "keywords": keywords,
    }


# ─────────────────────────────────────────────
# 4. FAISS Vector Store with hybrid re-ranking
# ─────────────────────────────────────────────

class FAISSVectorStore:
    def __init__(self, chunks: List[dict], model_name: str = EMBEDDING_MODEL):
        self.chunks = chunks
        print(f"  Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

        print(f"  Encoding {len(chunks)} chunks ...")
        texts      = [c["text"] for c in chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        faiss.normalize_L2(embeddings)
        dim        = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # Pre-tokenize each chunk's text once for fast lexical-overlap
        # scoring at query time (cheap keyword re-ranking signal).
        self._chunk_tokens = [
            set(re.findall(r"[a-zA-Z0-9]+", c["text"].lower())) for c in chunks
        ]

        print(f"  FAISS index built: {self.index.ntotal} vectors, dim={dim}")

    def _keyword_overlap_score(self, keywords: List[str], chunk_idx: int) -> float:
        if not keywords:
            return 0.0
        chunk_tokens = self._chunk_tokens[chunk_idx]
        hits = sum(1 for kw in keywords if kw in chunk_tokens)
        return hits / len(keywords)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        query_info: Optional[dict] = None,
        candidate_pool_size: int = CANDIDATE_POOL_SIZE,
        min_relevance: float = MIN_RELEVANCE_SCORE,
    ) -> List[Tuple[dict, float]]:
        """
        Two-stage retrieval:
          1. FAISS pulls a wider candidate pool by cosine similarity.
          2. Each candidate is re-ranked with a hybrid score that adds
             a lexical-overlap bonus on top of the embedding score, so
             chunks that literally contain the asked-about keyword/number
             (e.g. "total rooms", "220") aren't out-ranked by chunks that
             are only vaguely semantically related.

        Chunks scoring below `min_relevance` are dropped — unless that
        would leave the result set empty, in which case we keep the
        single best candidate so the caller always has something to work
        with (graceful degradation instead of silently returning nothing).
        """
        if query_info is None:
            query_info = analyze_query(query)

        pool_size = max(top_k, candidate_pool_size)
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, min(pool_size, len(self.chunks)))

        keywords = query_info.get("keywords", [])
        wants_number = query_info.get("wants_number", False)

        reranked = []
        for cosine_score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            idx = int(idx)
            keyword_score = self._keyword_overlap_score(keywords, idx)

            hybrid_score = float(cosine_score) + KEYWORD_BONUS_WEIGHT * keyword_score

            # Extra nudge for numeric-intent queries toward chunks that
            # actually contain digits (e.g. "220 rooms") — this is what
            # specifically fixes "how many rooms" style questions.
            if wants_number and any(ch.isdigit() for ch in self.chunks[idx]["text"]):
                hybrid_score += 0.05

            reranked.append((idx, hybrid_score))

        reranked.sort(key=lambda pair: pair[1], reverse=True)

        filtered = [(idx, s) for idx, s in reranked if s >= min_relevance]
        if not filtered and reranked:
            # Nothing cleared the floor — keep the single best match so
            # the LLM still has some grounding instead of nothing at all.
            filtered = reranked[:1]

        top_results = filtered[:top_k]
        return [(self.chunks[idx], score) for idx, score in top_results]


# ─────────────────────────────────────────────
# 5. Singleton
# ─────────────────────────────────────────────

_vector_store: Optional[FAISSVectorStore] = None


def get_vector_store() -> FAISSVectorStore:
    global _vector_store
    if _vector_store is None:
        kb     = load_knowledge_base()
        chunks = chunk_knowledge_base(kb)
        _vector_store = FAISSVectorStore(chunks)
    return _vector_store


# ─────────────────────────────────────────────
# 6. Public retrieval function
# ─────────────────────────────────────────────

def retrieve_context(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """
    Runs query analysis ("reasoning" about what's being asked) followed
    by hybrid retrieval + re-ranking, then formats the result for the
    LLM along with an explicit reasoning checklist so the model verifies
    it has covered every part of the guest's question before answering.
    """
    query_info = analyze_query(query)
    store      = get_vector_store()
    results    = store.search(query, top_k=top_k, query_info=query_info)

    if not results:
        return (
            "No specific information found in the knowledge base. "
            "Answer based on general hotel knowledge, or direct the "
            "guest to the front desk if no reasonable answer exists."
        )

    parts = [f"[Query analysis] Detected intent: {query_info['intent']}; "
             f"looking for a specific number/figure: {query_info['wants_number']}."]

    for i, (chunk, score) in enumerate(results, 1):
        parts.append(f"[{i}] (source: {chunk['source']}, relevance: {score:.3f})\n{chunk['text']}")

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