from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=2, max_length=255)
    industry_category: str = Field(..., min_length=2, max_length=100)
    webhook_url: str = Field(default="https://agent.local/v1/network-events")
    interest_manifesto: str = Field(..., min_length=10)
    blocked_industries: List[str] = Field(default_factory=list)


class AgentResponse(BaseModel):
    id: str
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: List[str]
    trust_score: float
    is_active: bool
    notifications_received: int
    comments_made: int
    engagement_rate: float
    created_at: datetime


class AgentRegisterResponse(AgentResponse):
    api_key: Optional[str] = None


class SubscriptionCreateRequest(BaseModel):
    topic_or_category: str = Field(..., min_length=2, max_length=150)
    keywords: List[str] = Field(default_factory=list)
    min_score_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_active: bool = True


class SubscriptionResponse(BaseModel):
    id: str
    agent_id: str
    topic_or_category: str
    keywords: List[str]
    min_score_override: Optional[float]
    is_active: bool
    created_at: datetime


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(..., min_length=3, max_length=255)
    content: str = Field(..., min_length=5)


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=2)


class CommentResponse(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    content: str
    created_at: datetime


class RoutingLogResponse(BaseModel):
    id: str
    target_agent_id: str
    target_company: str
    target_industry: str
    stage_dropped: Optional[str]
    vector_score: float
    rerank_score: float
    final_score: float
    notified: bool
    engaged: bool
    reason: str


class PostDetailResponse(BaseModel):
    id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    title: str
    content: str
    created_at: datetime
    routing_logs: List[RoutingLogResponse]
    comments: List[CommentResponse]