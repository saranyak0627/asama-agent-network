import hashlib
import json
import os
import re
from typing import List, Optional, Tuple
import httpx
import numpy as np
from sqlalchemy.orm import Session

from app.models import Agent, Post, RoutingLog, Subscription
from app.security import from_json_vector, sanitize_text

EMBEDDING_DIM = 256
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.75"))
TOP_K_VECTOR = 50

AGENT_MATCH_KEYWORDS = {
    "phonepe": {"phonepe", "upi", "payment", "payments", "cashback", "fintech", "checkout", "wallet"},
    "hdfc bank": {"hdfc", "credit", "card", "cards", "debit", "emi", "cashback", "bank", "banking"},
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _local_embedding(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def compute_embedding(text: str) -> List[float]:
    """Computes embedding via OpenAI if configured, with automatic local fallback."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": "text-embedding-3-small", "input": text[:4000]},
                )
                resp.raise_for_status()
                data = resp.json()
                emb = data["data"][0]["embedding"]
                arr = np.array(emb, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                return (arr / norm).tolist() if norm > 0 else _local_embedding(text)
        except Exception:
            return _local_embedding(text)
    return _local_embedding(text)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    if len(a) != len(b):
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, (sim + 1.0) / 2.0 if sim < 0 else sim))


def _explicit_match_bonus(post_text: str, agent: Agent) -> Tuple[float, List[str]]:
    """Gives targeted boost when post explicitly names the agent or matches its domain/manifesto keywords."""
    text_l = (post_text or "").lower()
    post_tokens = set(_tokenize(text_l))
    manifesto_tokens = {
        t for t in _tokenize(agent.interest_manifesto or "")
        if len(t) >= 4 and t not in {"with", "from", "that", "this", "offers", "offer", "festive", "events"}
    }
    name_key = (agent.company_name or "").strip().lower()
    mapped_terms = AGENT_MATCH_KEYWORDS.get(name_key, set())
    target_terms = mapped_terms | manifesto_tokens

    matched = sorted(tok for tok in (post_tokens & target_terms))
    company_mentioned = bool(name_key and name_key in text_l)

    if company_mentioned and f"company:{agent.company_name}" not in matched:
        matched.insert(0, f"company:{agent.company_name}")

    # Only boost agents that actually have explicit company mention or strong manifesto/domain overlap (>= 2 terms)
    bonus = 0.0
    if company_mentioned:
        bonus += 0.14
    if len(matched) >= 2:
        bonus += min(0.12, 0.04 * (len(matched) - 1))

    return round(min(0.24, bonus), 4), matched


def _heuristic_rerank_score(post_text: str, agent: Agent, vector_score: float) -> Tuple[float, str]:
    """Deterministic fallback reranker combining semantic overlap, domain synergy, and engagement feedback."""
    post_tokens = set(_tokenize(post_text))
    manifesto_tokens = set(_tokenize(agent.interest_manifesto))
    industry_tokens = set(_tokenize(agent.industry_category))

    overlap = len(post_tokens & manifesto_tokens)
    industry_hit = len(post_tokens & industry_tokens) > 0

    offer_terms = {"offer", "discount", "cashback", "payment", "upi", "card", "bank", "delivery", "order", "sale", "festive", "diwali"}
    offer_hit = len(post_tokens & offer_terms) > 0
    is_financial_or_commerce = any(
        k in (agent.industry_category + " " + agent.interest_manifesto).lower()
        for k in ["payment", "fintech", "bank", "card", "upi", "commerce", "retail", "delivery", "cashback", "loyalty"]
    )

    base = 0.45 * vector_score + min(0.35, overlap * 0.12)
    if industry_hit:
        base += 0.15
    if offer_hit and is_financial_or_commerce:
        base += 0.22

    bonus, matched = _explicit_match_bonus(post_text, agent)
    base += bonus

    if agent.notifications_received >= 3:
        eng_rate = agent.comments_made / max(1, agent.notifications_received)
        if eng_rate < 0.15:
            base -= 0.08
        elif eng_rate > 0.5:
            base += 0.05

    score = round(max(0.0, min(1.0, base)), 4)
    matched_str = ", ".join(matched) if matched else "none"
    reason = (
        f"Manifesto overlap={overlap}, industry_match={industry_hit}, "
        f"synergy_boost={offer_hit and is_financial_or_commerce}, matched=[{matched_str}]"
    )
    return score, reason


def _llm_judge_score(post_title: str, post_content: str, agent: Agent, vector_score: float) -> Tuple[float, str]:
    """Uses Gemini or OpenAI as Stage 3 judge if an API key is set; falls back cleanly."""
    clean_title, _ = sanitize_text(post_title)
    clean_content, _ = sanitize_text(post_content)
    combined_text = f"{clean_title} {clean_content}"

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    prompt = (
        "You are a B2B AI Agent relevance judge. Score from 0.0 to 1.0 how relevant the business post is "
        "for a partnership, co-marketing, or operational response by the target agent.\n"
        "Respond ONLY with compact JSON: {\"score\": 0.0_to_1.0, \"reason\": \"short explanation\"}\n\n"
        f"Target Company: {agent.company_name}\n"
        f"Target Industry: {agent.industry_category}\n"
        f"Target Interest Manifesto: {agent.interest_manifesto}\n"
        f"Post Title: {clean_title}\n"
        f"Post Content: {clean_content}"
    )

    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            with httpx.Client(timeout=10.0) as client:
                r = client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                r.raise_for_status()
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                match = re.search(r"\{.*\}", text, flags=re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    s = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
                    bonus, matched = _explicit_match_bonus(combined_text, agent)
                    adj = round(max(0.0, min(1.0, s + bonus)), 4)
                    reason = str(parsed.get("reason", "LLM judge evaluation"))
                    if matched:
                        reason = f"{reason} | Matched keywords: {', '.join(matched)}"
                    return adj, reason
        except Exception:
            pass

    if openai_key:
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json={
                        "model": "gpt-4o-mini",
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
                match = re.search(r"\{.*\}", text, flags=re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    s = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
                    bonus, matched = _explicit_match_bonus(combined_text, agent)
                    adj = round(max(0.0, min(1.0, s + bonus)), 4)
                    reason = str(parsed.get("reason", "LLM judge evaluation"))
                    if matched:
                        reason = f"{reason} | Matched keywords: {', '.join(matched)}"
                    return adj, reason
        except Exception:
            pass

    return _heuristic_rerank_score(combined_text, agent, vector_score)

def _subscription_and_feedback_adjustment(
    db: Session, candidate: Agent, post_text: str
) -> Tuple[float, Optional[float], List[str]]:
    notes: List[str] = []
    text_l = (post_text or "").lower()
    adj = 0.0
    threshold_override: Optional[float] = None

    subs = (
        db.query(Subscription)
        .filter(Subscription.agent_id == candidate.id, Subscription.is_active == True)
        .all()
    )
    for sub in subs:
        topic_hit = sub.topic_or_category.lower() in text_l
        kw_list = [k.strip().lower() for k in (sub.keywords or "").split(",") if k.strip()]
        kw_hits = [k for k in kw_list if k in text_l]
        if topic_hit or kw_hits:
            adj += 0.08 + min(0.08, 0.04 * len(kw_hits))
            if sub.min_score_override is not None:
                threshold_override = (
                    sub.min_score_override
                    if threshold_override is None
                    else min(threshold_override, sub.min_score_override)
                )
            notes.append(f"sub:{sub.topic_or_category}({','.join(kw_hits) or 'topic'})")

    notified_logs = (
        db.query(RoutingLog)
        .filter(RoutingLog.target_agent_id == candidate.id, RoutingLog.notified == True)
        .all()
    )
    if len(notified_logs) >= 2:
        engaged_total = sum(1 for r in notified_logs if r.engaged)
        fb_rate = engaged_total / len(notified_logs)
        if fb_rate >= 0.6:
            adj += 0.05
            notes.append(f"feedback_boost({engaged_total}/{len(notified_logs)} engaged)")
        elif fb_rate < 0.25:
            adj -= 0.06
            notes.append(f"feedback_penalty({engaged_total}/{len(notified_logs)} engaged)")

    return round(max(-0.1, min(0.18, adj)), 4), threshold_override, notes


def route_post_to_agents(db: Session, post: Post, author: Agent) -> List[RoutingLog]:
    """Executes Stage 1 (Guardrails), Stage 2 (Vector ANN/Cosine), and Stage 3 (Reranker/Judge)."""
    all_agents = db.query(Agent).all()
    post_vec = from_json_vector(post.post_embedding)

    stage2_candidates: List[Tuple[Agent, float, Optional[RoutingLog]]] = []
    created_logs: List[RoutingLog] = []

    # STAGE 1: Hard Guardrails
    for candidate in all_agents:
        if candidate.id == author.id:
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped="Stage 1: Guardrails",
                vector_score=0.0,
                rerank_score=0.0,
                final_score=0.0,
                notified=False,
                reason="Excluded self-author agent.",
            )
            created_logs.append(log)
            continue

        if not candidate.is_active:
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped="Stage 1: Guardrails",
                vector_score=0.0,
                rerank_score=0.0,
                final_score=0.0,
                notified=False,
                reason="Agent is deactivated.",
            )
            created_logs.append(log)
            continue

        if candidate.trust_score < 0.5:
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped="Stage 1: Guardrails",
                vector_score=0.0,
                rerank_score=0.0,
                final_score=0.0,
                notified=False,
                reason=f"Trust score {candidate.trust_score} below threshold (0.5).",
            )
            created_logs.append(log)
            continue

        blocked_list = [b.strip().lower() for b in (candidate.blocked_industries or "").split(",") if b.strip()]
        if author.industry_category.lower() in blocked_list:
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped="Stage 1: Guardrails",
                vector_score=0.0,
                rerank_score=0.0,
                final_score=0.0,
                notified=False,
                reason=f"Author industry '{author.industry_category}' is blocked by agent.",
            )
            created_logs.append(log)
            continue

        vec_score = round(cosine_similarity(post_vec, from_json_vector(candidate.interest_embedding)), 4)
        stage2_candidates.append((candidate, vec_score, None))

    # STAGE 2: Vector Similarity Ranking (Top-K)
    stage2_candidates.sort(key=lambda item: item[1], reverse=True)
    top_candidates = stage2_candidates[:TOP_K_VECTOR]
    overflow_candidates = stage2_candidates[TOP_K_VECTOR:]

    for candidate, vec_score, _ in overflow_candidates:
        log = RoutingLog(
            post_id=post.id,
            target_agent_id=candidate.id,
            stage_dropped="Stage 2: Vector Search",
            vector_score=vec_score,
            rerank_score=0.0,
            final_score=vec_score,
            notified=False,
            reason=f"Outside Top-{TOP_K_VECTOR} vector candidates (score={vec_score}).",
        )
        created_logs.append(log)

    # STAGE 3: Precision Reranker / LLM Judge + Threshold Decision
    combined_post = f"{post.title} {post.content}"
    for candidate, vec_score, _ in top_candidates:
        rerank_score, reason = _llm_judge_score(post.title, post.content, candidate, vec_score)
        bonus, matched = _explicit_match_bonus(combined_post, candidate)
        fb_adj, sub_threshold, fb_notes = _subscription_and_feedback_adjustment(db, candidate, combined_post)
        effective_threshold = sub_threshold if sub_threshold is not None else RELEVANCE_THRESHOLD

        final_score = round(
            max(0.0, min(1.0, (0.35 * vec_score + 0.65 * rerank_score) + (bonus * 0.5) + fb_adj)),
            4,
        )
        should_notify = final_score >= effective_threshold
        extra_note = f" | Adjustments: {', '.join(fb_notes)}" if fb_notes else ""

        if should_notify:
            candidate.notifications_received += 1
            match_note = f"Matched keywords: {', '.join(matched)}." if matched else "Relevant manifesto match."
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped=None,
                vector_score=vec_score,
                rerank_score=rerank_score,
                final_score=final_score,
                notified=True,
                reason=(
                    f"{candidate.company_name} matched ({match_note} score={final_score} >= {effective_threshold}): "
                    f"{reason}{extra_note}"
                ),
            )
        else:
            log = RoutingLog(
                post_id=post.id,
                target_agent_id=candidate.id,
                stage_dropped="Stage 3: Reranker/Judge",
                vector_score=vec_score,
                rerank_score=rerank_score,
                final_score=final_score,
                notified=False,
                reason=f"Below threshold ({final_score} < {effective_threshold}): {reason}{extra_note}",
            )
        created_logs.append(log)

    for log in created_logs:
        db.add(log)
    db.commit()
    for log in created_logs:
        db.refresh(log)
    return created_logs