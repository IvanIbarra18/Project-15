from __future__ import annotations
import uuid
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class Complexity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class SpecialistName(str, Enum):
    research = "research"
    data_analysis = "data_analysis"
    writing = "writing"
    code_execution = "code_execution"


class SubTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    assigned_specialist: SpecialistName
    required_inputs: List[str]
    depends_on: List[str] = Field(default_factory=list)
    expected_output_format: str
    estimated_complexity: Complexity


class ExecutionPlan(BaseModel):
    original_request: str
    subtasks: List[SubTask]
    confidence: float
    rationale: str


class ReviewResult(BaseModel):
    subtask_id: str
    approved: bool
    feedback: str
    quality_score: float

    # Separate axis from `approved`: approved is about writing quality/
    # format; this is about whether the output makes specific factual
    # claims (prices, specs, dates, stats) that aren't backed by a
    # cited source. A well-written output can still need verification.
    needs_human_verification: bool = False


class AgentState(BaseModel):
    """
    The shared state that flows through every node of the LangGraph
    state machine (src/graph/graph.py). Each node reads what it needs
    from here and returns a partial update that gets merged back in.
    """
    request: str
    plan: Optional[ExecutionPlan] = None
    outputs: Dict[str, str] = Field(default_factory=dict)
    review: Optional[ReviewResult] = None

    # Scoping for the memory system (src/memory/): task_id keys the
    # short-term working memory record for this run; user_id keys which
    # long-term memories get retrieved for planning / shown on the
    # dashboard / deleted on request. No auth system exists yet, so
    # user_id defaults to a single shared user.
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "default_user"

    # Set by escalate_node (src/graph/graph.py) so callers/logs know
    # WHY a run got escalated -- low plan confidence vs. the reviewer
    # flagging unverified factual claims are different situations.
    escalation_reason: Optional[str] = None

    # Support for the conditional edges in src/graph/graph.py:
    # retries: per key (a subtask id, or "review") how many times we've
    # looped back. error: set by a specialist node when it caught an
    # exception, cleared on success. escalated: set by the human
    # escalation stub node.
    retries: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
    escalated: bool = False