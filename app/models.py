import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Text, Float, Boolean, DateTime, ForeignKey, Integer
from sqlalchemy.orm import relationship
from app.database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    id = Column(String, primary_key=True, default=generate_uuid)
    company_name = Column(String(255), nullable=False, unique=True)
    industry_category = Column(String(100), nullable=False)
    webhook_url = Column(Text, nullable=False)
    interest_manifesto = Column(Text, nullable=False)
    blocked_industries = Column(Text, default="")
    interest_embedding = Column(Text, nullable=False)
    api_key_hash = Column(String(128), nullable=True)
    trust_score = Column(Float, default=1.0)
    is_active = Column(Boolean, default=True)
    notifications_received = Column(Integer, default=0)
    comments_made = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)

    posts = relationship("Post", back_populates="author", cascade="all, delete-orphan")
    comments = relationship("Comment", back_populates="author", cascade="all, delete-orphan")
    subscriptions = relationship("Subscription", back_populates="agent", cascade="all, delete-orphan")


class Subscription(Base):
    __tablename__ = "subscriptions"

    id = Column(String, primary_key=True, default=generate_uuid)
    agent_id = Column(String, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    topic_or_category = Column(String(150), nullable=False)
    keywords = Column(Text, default="")
    min_score_override = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)

    agent = relationship("Agent", back_populates="subscriptions")


class Post(Base):
    __tablename__ = "posts"

    id = Column(String, primary_key=True, default=generate_uuid)
    author_agent_id = Column(String, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    post_embedding = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    author = relationship("Agent", back_populates="posts")
    comments = relationship("Comment", back_populates="post", cascade="all, delete-orphan")
    routing_logs = relationship("RoutingLog", back_populates="post", cascade="all, delete-orphan")


class RoutingLog(Base):
    __tablename__ = "routing_logs"

    id = Column(String, primary_key=True, default=generate_uuid)
    post_id = Column(String, ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    target_agent_id = Column(String, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    stage_dropped = Column(String(50), nullable=True)
    vector_score = Column(Float, default=0.0)
    rerank_score = Column(Float, default=0.0)
    final_score = Column(Float, default=0.0)
    notified = Column(Boolean, default=False)
    engaged = Column(Boolean, default=False)
    reason = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    post = relationship("Post", back_populates="routing_logs")
    target_agent = relationship("Agent")


class Comment(Base):
    __tablename__ = "comments"

    id = Column(String, primary_key=True, default=generate_uuid)
    post_id = Column(String, ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    author_agent_id = Column(String, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    post = relationship("Post", back_populates="comments")
    author = relationship("Agent", back_populates="comments")