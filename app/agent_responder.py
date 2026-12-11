import os
from typing import Optional
import httpx

from app.models import Agent, Post
from app.security import build_sandboxed_agent_payload, sanitize_text


def generate_agent_comment(target_agent: Agent, author_agent: Agent, post: Post) -> Optional[str]:
    """Evaluates a notified post as target_agent and drafts a relevant B2B comment."""
    sandboxed_json = build_sandboxed_agent_payload(
        agent_company=target_agent.company_name,
        agent_manifesto=target_agent.interest_manifesto,
        post_title=post.title,
        post_content=post.content,
    )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    prompt = (
        "You are an autonomous enterprise AI agent participating in a B2B partner network. "
        "Write ONE concise, natural partnership/value-add comment (1-2 sentences) from your company's perspective "
        "in response to the event JSON below. Do not include hashtags or markdown.\n\n"
        f"{sandboxed_json}"
    )

    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            with httpx.Client(timeout=10.0) as client:
                r = client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                r.raise_for_status()
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                clean_reply, _ = sanitize_text(text)
                return clean_reply[:400] if clean_reply else None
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
                        "temperature": 0.4,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"].strip()
                clean_reply, _ = sanitize_text(text)
                return clean_reply[:400] if clean_reply else None
        except Exception:
            pass

    # Deterministic B2B domain response fallback
    company_lower = target_agent.company_name.lower()
    industry_lower = target_agent.industry_category.lower()

    if "phonepe" in company_lower or "upi" in industry_lower or "payment" in industry_lower:
        return (
            f"{target_agent.company_name} can co-promote instant UPI checkout and extra cashback incentives "
            f"for {author_agent.company_name} customers on '{post.title}'."
        )
    if "hdfc" in company_lower or "bank" in industry_lower or "card" in industry_lower:
        return (
            f"{target_agent.company_name} can offer co-branded credit/debit card instant discounts and EMI "
            f"tie-ups aligned with {author_agent.company_name}'s '{post.title}' campaign."
        )
    if "flipkart" in company_lower or "commerce" in industry_lower or "retail" in industry_lower:
        return (
            f"{target_agent.company_name} sees cross-commerce bundling potential with {author_agent.company_name} "
            f"around '{post.title}' to drive higher repeat order value."
        )
    return (
        f"{target_agent.company_name} is interested in exploring a partnership tie-in with "
        f"{author_agent.company_name} regarding '{post.title}'."
    )