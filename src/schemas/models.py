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


class ApprovalLevel(str, Enum):
    """
    Phase 3's granular approval levels. Assigned by whichever node sets
    escalation_reason (src/graph/graph.py), based on which of the 5
    triggers fired -- see AgentState.approval_level and each trigger's
    default mapping there. escalate_node's behavior actually differs by
    level, this isn't just a label:
      - notify: don't pause at all -- log and continue automatically.
        None of today's 5 triggers default to this (all 5 are treated
        as real blocking concerns); implemented so the level exists for
        whatever future trigger needs it (e.g. "used more tokens than
        usual" -- worth knowing, not worth stopping for).
      - approve_action: pause, human looks at ONE output/decision.
      - approve_plan: pause, human looks at the WHOLE plan before
        anything runs.
      - take_over: pause, human supplies the missing output directly --
        and unlike the other levels, the run actually CONTINUES
        afterward instead of ending (see route_after_escalate).
    """
    notify = "notify"
    approve_action = "approve_action"
    approve_plan = "approve_plan"
    take_over = "take_over"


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

    # Field(description=...) isn't just documentation here -- with
    # with_structured_output, Pydantic field descriptions get included
    # in the schema/tool-call definition sent TO the LLM, so this is
    # actually the mechanism that tells a real model what scale to use.
    # Before this, confidence was a bare `float` with zero guidance --
    # nothing stopped a model from returning e.g. 85 instead of 0.85.
    confidence: float = Field(
        description="0.0 (no confidence) to 1.0 (fully confident) that this plan will satisfy the request."
    )
    rationale: str

    # Set by the Supervisor itself (Phase 3 escalation trigger #2 --
    # see Supervisor.SENSITIVE_OPS_INSTRUCTION), not inferred after the
    # fact by graph.py -- deciding whether a request is "sensitive"
    # needs to understand what the request actually asks for, which
    # only the planning LLM has looked at.
    involves_sensitive_operations: bool = False
    sensitivity_reason: Optional[str] = None


class ReviewResult(BaseModel):
    subtask_id: str
    approved: bool
    feedback: str

    # Same 0.0-1.0 convention as ExecutionPlan.confidence, deliberately
    # -- both scores meant the same kind of thing (how sure are we
    # about this) and having two different scales (this used to be
    # 0-10) invited exactly the kind of mismatch that made picking
    # QUALITY_SCORE_ESCALATION_THRESHOLD confusing. Communicated to a
    # real LLM via this Field description, same mechanism as confidence
    # above; MockLLM's placeholders (src/llm/mock.py) match it too.
    quality_score: float = Field(description="0.0 (unusable) to 1.0 (perfect) quality rating.")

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

    # Set by whichever graph node (src/graph/graph.py) first detects an
    # escalation trigger -- plan_node (low confidence, sensitive
    # operation), a specialist node (gave up after MAX_SPECIALIST_RETRIES),
    # or review_node (unverified claims, quality_score too low, or
    # force_human_review echoed back). escalate_node just reads this
    # rather than re-deriving it, so the *specific* trigger that fired
    # is always what gets reported, not a generic guess.
    #
    # TRANSIENT, unlike escalation_history below: escalate_node clears
    # this back to None whenever a resume continues the run (see
    # _escalate_continues), specifically so the next node doesn't
    # mistake old, already-resolved state for a brand new trigger and
    # re-escalate for no reason -- confirmed live as a real bug before
    # that clearing was added (one pause turned into three). So this
    # field only answers "is there a trigger active RIGHT NOW", not
    # "did this run ever escalate" -- for that, see escalation_history.
    escalation_reason: Optional[str] = None

    # Append-only, NEVER cleared, NEVER read by any routing function --
    # exists purely so a run that escalates, gets resumed, and then
    # finishes normally still has something to show for it (run_demo.py's
    # final "*** NEEDED HUMAN INPUT ***" summary). escalation_reason
    # alone can't serve this purpose once it's cleared on continuation.
    escalation_history: List[str] = Field(default_factory=list)

    # Set alongside escalation_reason, by the same node -- which of the
    # 4 ApprovalLevel values this specific trigger calls for. Read by
    # escalate_node to decide HOW to pause (or not pause at all, for
    # "notify"), and by route_after_escalate to decide what happens
    # after a human resumes it.
    approval_level: Optional[str] = None

    # Only meaningful when approval_level == take_over (i.e. trigger #3,
    # a specialist gave up): which subtask needs a human-supplied
    # output. escalate_node uses this to know WHERE to fold the human's
    # answer into state.outputs once they resume.
    escalated_subtask_id: Optional[str] = None

    # Deterministic trigger, NOT LLM-inferred: set by whoever invokes
    # the graph (e.g. run_demo.py's --review flag) when a human wants
    # to sign off on this run regardless of what the Reviewer decides.
    # Checked in review_node so the human still sees a finished draft,
    # not an empty plan -- "review this" implies there's something to
    # review.
    force_human_review: bool = False

    # Whatever a human passed to Command(resume=...) after escalate_node's
    # interrupt() paused the run (src/graph/graph.py). None until a
    # paused run actually gets resumed. At approve_action/approve_plan
    # this is just a recorded string (doesn't branch anything yet); at
    # take_over it's the actual replacement output text, and DOES drive
    # what happens next -- see route_after_escalate.
    human_decision: Optional[str] = None

    # Support for the conditional edges in src/graph/graph.py:
    # retries: per key (a subtask id, or "review") how many times we've
    # looped back. error: set by a specialist node when it caught an
    # exception, cleared on success. escalated: set by the human
    # escalation stub node.
    retries: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
    escalated: bool = False