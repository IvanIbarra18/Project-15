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

    # Support for the conditional edges in src/graph/graph.py:
    # retries: per key (a subtask id, or "review") how many times we've
    # looped back. error: set by a specialist node when it caught an
    # exception, cleared on success. escalated: set by the human
    # escalation stub node.
    retries: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
    escalated: bool = False