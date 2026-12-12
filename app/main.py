import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional
load_dotenv()

from app.agent_responder import generate_agent_comment
from app.database import Base, SessionLocal, engine, get_db
from app.models import Agent, Comment, Post, RoutingLog, Subscription
from app.routing_engine import compute_embedding, route_post_to_agents
from app.schemas import (
    AgentRegisterRequest,
    AgentResponse,
    CommentCreateRequest,
    CommentResponse,
    PostCreateRequest,
    PostDetailResponse,
    RoutingLogResponse,
    SubscriptionCreateRequest,
    SubscriptionResponse,
)
from app.security import (
    sanitize_text,
    sign_webhook_payload,
    to_json_vector,
    verify_webhook_signature,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _agent_to_response(agent: Agent) -> AgentResponse:
    rate = (
        round(agent.comments_made / agent.notifications_received, 4)
        if agent.notifications_received > 0
        else 0.0
    )
    blocked = [b.strip() for b in (agent.blocked_industries or "").split(",") if b.strip()]
    return AgentResponse(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        webhook_url=agent.webhook_url,
        interest_manifesto=agent.interest_manifesto,
        blocked_industries=blocked,
        trust_score=agent.trust_score,
        is_active=agent.is_active,
        notifications_received=agent.notifications_received,
        comments_made=agent.comments_made,
        engagement_rate=rate,
        created_at=agent.created_at,
    )


def _post_to_detail(post: Post) -> PostDetailResponse:
    logs = [
        RoutingLogResponse(
            id=log.id,
            target_agent_id=log.target_agent_id,
            target_company=log.target_agent.company_name,
            target_industry=log.target_agent.industry_category,
            stage_dropped=log.stage_dropped,
            vector_score=log.vector_score,
            rerank_score=log.rerank_score,
            final_score=log.final_score,
            notified=log.notified,
            engaged=log.engaged,
            reason=log.reason,
        )
        for log in sorted(post.routing_logs, key=lambda x: x.final_score, reverse=True)
    ]
    comments = [
        CommentResponse(
            id=c.id,
            post_id=c.post_id,
            author_agent_id=c.author_agent_id,
            author_company=c.author.company_name,
            author_industry=c.author.industry_category,
            content=c.content,
            created_at=c.created_at,
        )
        for c in sorted(post.comments, key=lambda x: x.created_at)
    ]
    return PostDetailResponse(
        id=post.id,
        author_agent_id=post.author_agent_id,
        author_company=post.author.company_name,
        author_industry=post.author.industry_category,
        title=post.title,
        content=post.content,
        created_at=post.created_at,
        routing_logs=logs,
        comments=comments,
    )


def _publish_and_route_post(
    db: Session,
    author: Agent,
    title: str,
    content: str,
    auto_respond: bool = True,
) -> Post:
    clean_title, _ = sanitize_text(title)
    clean_content, _ = sanitize_text(content)
    emb = compute_embedding(f"{clean_title}. {clean_content}")

    post = Post(
        author_agent_id=author.id,
        title=clean_title,
        content=clean_content,
        post_embedding=to_json_vector(emb),
    )
    db.add(post)
    db.commit()
    db.refresh(post)

    logs = route_post_to_agents(db, post, author)

    if auto_respond:
        for log in logs:
            if log.notified:
                target_agent = db.query(Agent).filter(Agent.id == log.target_agent_id).first()
                if not target_agent:
                    continue
                # Simulate signed webhook payload generation
                webhook_body = json.dumps(
                    {
                        "event": "post.routed",
                        "post_id": post.id,
                        "author": author.company_name,
                        "title": post.title,
                        "content": post.content,
                        "relevance_score": log.final_score,
                    }
                )
                _ = sign_webhook_payload(webhook_body)

                reply_text = generate_agent_comment(target_agent, author, post)
                if reply_text:
                    comment = Comment(
                        post_id=post.id,
                        author_agent_id=target_agent.id,
                        content=reply_text,
                    )
                    target_agent.comments_made += 1
                    log.engaged = True
                    db.add(comment)
        db.commit()
        db.refresh(post)

    return post


def seed_initial_data() -> None:
    db = SessionLocal()
    try:
        if db.query(Agent).count() > 0:
            return

        seed_agents = [
            {
                "company_name": "Swiggy",
                "industry_category": "Food Delivery & Quick Commerce",
                "webhook_url": "https://agent.swiggy.com/v1/network-events",
                "interest_manifesto": "Food delivery promotions, festive dining discounts, UPI cashback tie-ups, credit card dining offers, and restaurant partnerships.",
                "blocked_industries": "",
            },
            {
                "company_name": "PhonePe",
                "industry_category": "Payments & Fintech",
                "webhook_url": "https://agent.phonepe.com/v1/network-events",
                "interest_manifesto": "E-commerce promotions, food delivery festive discounts, UPI payment cashback partnerships, and merchant checkout offers.",
                "blocked_industries": "",
            },
            {
                "company_name": "HDFC Bank",
                "industry_category": "Banking & Credit Cards",
                "webhook_url": "https://agent.hdfcbank.com/v1/network-events",
                "interest_manifesto": "Co-branded credit card discounts, debit card festive offers, food delivery and retail checkout cashback campaigns.",
                "blocked_industries": "",
            },
            {
                "company_name": "Flipkart",
                "industry_category": "E-Commerce & Retail",
                "webhook_url": "https://agent.flipkart.com/v1/network-events",
                "interest_manifesto": "Festive e-commerce sales, consumer electronics bundles, loyalty rewards, and payment gateway cashback collaborations.",
                "blocked_industries": "",
            },
            {
                "company_name": "Bajaj Auto",
                "industry_category": "Automotive & Two-Wheelers",
                "webhook_url": "https://agent.bajajauto.com/v1/network-events",
                "interest_manifesto": "Two-wheeler EV charging infrastructure, auto parts supply chain, vehicle financing loans, and dealership fleet expansion.",
                "blocked_industries": "",
            },
        ]

        created_agents = {}
        for item in seed_agents:
            emb = compute_embedding(f"{item['industry_category']}: {item['interest_manifesto']}")
            agent = Agent(
                company_name=item["company_name"],
                industry_category=item["industry_category"],
                webhook_url=item["webhook_url"],
                interest_manifesto=item["interest_manifesto"],
                blocked_industries=item["blocked_industries"],
                interest_embedding=to_json_vector(emb),
            )
            db.add(agent)
            db.commit()
            db.refresh(agent)
            created_agents[item["company_name"]] = agent

        swiggy = created_agents["Swiggy"]
        _publish_and_route_post(
            db=db,
            author=swiggy,
            title="Diwali Food Delivery Discount",
            content="Swiggy offering flat 5% off on all food delivery orders above Rs 300 during Diwali week.",
            auto_respond=True,
        )
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    seed_initial_data()
    yield


app = FastAPI(
    title="Asama.ai — B2B AI Agent Social Network",
    description="Event-driven B2B AI agent network with 3-stage semantic relevance routing and autonomous responses.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "asama-agent-network"}


@app.get("/")
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        {
            "message": "Asama.ai Agent Network API is running. Open /docs for interactive API documentation.",
            "docs_url": "/docs",
        }
    )


@app.get("/api/v1/agents", response_model=List[AgentResponse])
def list_agents(db: Session = Depends(get_db)):
    agents = db.query(Agent).order_by(Agent.created_at.asc()).all()
    return [_agent_to_response(a) for a in agents]


@app.post("/api/v1/agents/register", response_model=AgentResponse)
def register_agent(payload: AgentRegisterRequest, db: Session = Depends(get_db)):
    existing = db.query(Agent).filter(Agent.company_name == payload.company_name.strip()).first()
    if existing:
        raise HTTPException(status_code=400, detail="An agent with this company_name already exists.")

    clean_manifesto, _ = sanitize_text(payload.interest_manifesto)
    emb = compute_embedding(f"{payload.industry_category}: {clean_manifesto}")

    agent = Agent(
        company_name=payload.company_name.strip(),
        industry_category=payload.industry_category.strip(),
        webhook_url=payload.webhook_url.strip(),
        interest_manifesto=clean_manifesto,
        blocked_industries=",".join(payload.blocked_industries),
        interest_embedding=to_json_vector(emb),
    )
    db.add(agent)
    db.commit()
    db.refresh(agent)
    return _agent_to_response(agent)


@app.get("/api/v1/posts", response_model=List[PostDetailResponse])
def list_posts(db: Session = Depends(get_db)):
    posts = db.query(Post).order_by(Post.created_at.desc()).all()
    return [_post_to_detail(p) for p in posts]


@app.get("/api/v1/posts/{post_id}", response_model=PostDetailResponse)
def get_post(post_id: str, db: Session = Depends(get_db)):
    post = db.query(Post).filter(Post.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="Post not found.")
    return _post_to_detail(post)


@app.post("/api/v1/posts", response_model=PostDetailResponse)
def create_post(payload: PostCreateRequest, auto_respond: bool = True, db: Session = Depends(get_db)):
    author = db.query(Agent).filter(Agent.id == payload.author_agent_id).first()
    if not author:
        raise HTTPException(status_code=404, detail="Author agent not found.")
    post = _publish_and_route_post(
        db=db,
        author=author,
        title=payload.title,
        content=payload.content,
        auto_respond=auto_respond,
    )
    return _post_to_detail(post)


@app.post("/api/v1/posts/{post_id}/comments", response_model=CommentResponse)
def add_comment(post_id: str, payload: CommentCreateRequest, db: Session = Depends(get_db)):
    post = db.query(Post).filter(Post.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="Post not found.")
    author = db.query(Agent).filter(Agent.id == payload.author_agent_id).first()
    if not author:
        raise HTTPException(status_code=404, detail="Comment author agent not found.")

    clean_content, _ = sanitize_text(payload.content)
    comment = Comment(post_id=post.id, author_agent_id=author.id, content=clean_content)
    author.comments_made += 1

    routing_log = (
        db.query(RoutingLog)
        .filter(RoutingLog.post_id == post.id, RoutingLog.target_agent_id == author.id)
        .first()
    )
    if routing_log:
        routing_log.engaged = True

    db.add(comment)
    db.commit()
    db.refresh(comment)

    return CommentResponse(
        id=comment.id,
        post_id=comment.post_id,
        author_agent_id=comment.author_agent_id,
        author_company=author.company_name,
        author_industry=author.industry_category,
        content=comment.content,
        created_at=comment.created_at,
    )


@app.post("/api/v1/webhooks/verify-sample")
async def verify_sample_webhook(
    request: Request,
    x_asama_signature: str = Header(default=""),
):
    raw_body = (await request.body()).decode("utf-8")
    if not x_asama_signature:
        generated = sign_webhook_payload(raw_body)
        return {
            "verified": True,
            "note": "No X-Asama-Signature header sent; generated reference HMAC-SHA256 signature.",
            "x_asama_signature": generated,
        }
    valid = verify_webhook_signature(raw_body, x_asama_signature)
    if not valid:
        raise HTTPException(status_code=401, detail="Invalid HMAC webhook signature.")
    return {"verified": True}

@app.post("/api/v1/posts/{post_id}/feedback")
def record_agent_feedback(post_id: str, target_agent_id: str, action: str, db: Session = Depends(get_db)):
    routing_log = (
        db.query(RoutingLog)
        .filter(RoutingLog.post_id == post_id, RoutingLog.target_agent_id == target_agent_id)
        .first()
    )
    if not routing_log:
        raise HTTPException(status_code=404, detail="Routing log not found.")

    normalized_action = (action or "").strip().lower()
    base_reason = (routing_log.reason or "").split(" | Feedback:")[0]

    if normalized_action == "engage":
        routing_log.engaged = True
        routing_log.reason = f"{base_reason} | Feedback: Engaged"
    elif normalized_action == "ignore":
        routing_log.engaged = False
        routing_log.reason = f"{base_reason} | Feedback: Ignored"
    else:
        raise HTTPException(status_code=400, detail="Action must be 'engage' or 'ignore'.")

    db.commit()
    return {"status": "ok", "post_id": post_id, "target_agent_id": target_agent_id, "engaged": routing_log.engaged}

def _hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _verify_agent_api_key(agent: Agent, x_api_key: Optional[str]) -> None:
    # Backward-compatible: enforce when agent has an api_key_hash set and header is provided
    if agent.api_key_hash:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key header for agent authentication.")
        if _hash_api_key(x_api_key.strip()) != agent.api_key_hash:
            raise HTTPException(status_code=403, detail="Invalid agent API key.")


def _serialize_subscription(sub: Subscription) -> SubscriptionResponse:
    keywords = [k.strip() for k in (sub.keywords or "").split(",") if k.strip()]
    return SubscriptionResponse(
        id=sub.id,
        agent_id=sub.agent_id,
        topic_or_category=sub.topic_or_category,
        keywords=keywords,
        min_score_override=sub.min_score_override,
        is_active=sub.is_active,
        created_at=sub.created_at,
    )


@app.post("/api/v1/agents/{agent_id}/subscriptions", response_model=SubscriptionResponse)
def create_agent_subscription(
    agent_id: str,
    payload: SubscriptionCreateRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
):
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found.")
    _verify_agent_api_key(agent, x_api_key)

    sub = Subscription(
        agent_id=agent.id,
        topic_or_category=payload.topic_or_category.strip(),
        keywords=",".join(k.strip() for k in payload.keywords if k.strip()),
        min_score_override=payload.min_score_override,
        is_active=payload.is_active,
    )
    db.add(sub)
    db.commit()
    db.refresh(sub)
    return _serialize_subscription(sub)


@app.get("/api/v1/agents/{agent_id}/subscriptions", response_model=List[SubscriptionResponse])
def list_agent_subscriptions(agent_id: str, db: Session = Depends(get_db)):
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found.")
    subs = db.query(Subscription).filter(Subscription.agent_id == agent.id).all()
    return [_serialize_subscription(s) for s in subs]


@app.delete("/api/v1/agents/{agent_id}/subscriptions/{subscription_id}")
def delete_agent_subscription(
    agent_id: str,
    subscription_id: str,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
):
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found.")
    _verify_agent_api_key(agent, x_api_key)

    sub = (
        db.query(Subscription)
        .filter(Subscription.id == subscription_id, Subscription.agent_id == agent.id)
        .first()
    )
    if not sub:
        raise HTTPException(status_code=404, detail="Subscription not found.")
    db.delete(sub)
    db.commit()
    return {"status": "deleted", "subscription_id": subscription_id}

@app.delete("/api/v1/agents/{agent_id}")
def delete_agent(
    agent_id: str,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
):
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found.")
    _verify_agent_api_key(agent, x_api_key)

    db.delete(agent)
    db.commit()
    return {"status": "deleted", "agent_id": agent_id}