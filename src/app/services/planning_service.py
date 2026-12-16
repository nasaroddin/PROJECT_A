"""
Autonomous Planning Service for Alfred Pennyworth
Enables multi-step reasoning, goal management, and automated task execution.
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid
import json


class ActionStep(BaseModel):
    """A single action step in a plan"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str
    status: str = "pending"  # pending, in_progress, completed, failed, blocked
    dependencies: List[str] = []
    result: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class Plan(BaseModel):
    """A complete autonomous plan with multiple steps"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str
    goal: str
    steps: List[ActionStep] = []
    status: str = "draft"  # draft, active, paused, completed, cancelled
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    context: Optional[str] = None
    estimated_completion: Optional[str] = None


class PlanningService:
    """Manages autonomous plans and reasoning capabilities for Alfred"""

    def __init__(self):
        self.active_plans: Dict[str, Plan] = {}
        self.completed_plans: List[Plan] = []

    def create_plan(
        self,
        name: str,
        goal: str,
        steps: List[Dict[str, Any]],
        context: Optional[str] = None,
        auto_activate: bool = False
    ) -> Plan:
        """Create a new autonomous plan"""
        step_objs = []
        for step_data in steps:
            step = ActionStep(
                description=step_data.get("description", ""),
                dependencies=step_data.get("dependencies", []),
                context=step_data.get("context")
            )
            step_objs.append(step)

        plan = Plan(
            name=name,
            goal=goal,
            steps=step_objs,
            context=context
        )

        # Set initial status based on complexity
        if len(steps) <= 3:
            plan.status = "active" if auto_activate else "draft"
        else:
            plan.status = "draft"

        self.active_plans[plan.id] = plan
        return plan

    def create_plan_from_structured_data(
        self,
        name: str,
        goal: str,
        step_descriptions: List[str],
        context: Optional[str] = None
    ) -> Plan:
        """Create a plan from a list of step descriptions (used by AI-generated plans)"""
        steps = [{"description": desc} for desc in step_descriptions]
        return self.create_plan(name, goal, steps, context, auto_activate=True)

    def activate_plan(self, plan_id: str) -> bool:
        """Activate a draft plan for autonomous execution"""
        if plan_id not in self.active_plans:
            return False

        plan = self.active_plans[plan_id]
        if plan.status == "draft":
            plan.status = "active"
            plan.updated_at = datetime.utcnow().isoformat()
            return True
        return False

    def get_next_action(self, plan_id: str) -> Optional[ActionStep]:
        """Get the next pending action that has all dependencies satisfied"""
        if plan_id not in self.active_plans:
            return None

        plan = self.active_plans[plan_id]
        completed_ids = {s.id for s in plan.steps if s.status == "completed"}

        for step in plan.steps:
            if step.status == "pending":
                # Check if all dependencies are completed
                if all(dep in completed_ids for dep in step.dependencies):
                    return step

        return None

    def execute_step(self, plan_id: str) -> Optional[ActionStep]:
        """Mark next pending step as in progress"""
        next_step = self.get_next_action(plan_id)
        if next_step:
            next_step.status = "in_progress"
            return next_step
        return None

    def complete_step(self, plan_id: str, step_id: str, result: Optional[str] = None) -> bool:
        """Mark a step as completed with optional result"""
        if plan_id not in self.active_plans:
            return False

        plan = self.active_plans[plan_id]
        for step in plan.steps:
            if step.id == step_id:
                step.status = "completed"
                step.result = result
                plan.updated_at = datetime.utcnow().isoformat()

                # Check if plan is complete
                if all(s.status == "completed" for s in plan.steps):
                    plan.status = "completed"
                    self.completed_plans.append(plan)
                    del self.active_plans[plan_id]

                return True
        return False

    def fail_step(self, plan_id: str, step_id: str, error: str) -> bool:
        """Mark a step as failed"""
        if plan_id not in self.active_plans:
            return False

        plan = self.active_plans[plan_id]
        for step in plan.steps:
            if step.id == step_id:
                step.status = "failed"
                step.result = f"Failed: {error}"
                plan.status = "cancelled"
                return True
        return False

    def pause_plan(self, plan_id: str) -> bool:
        """Pause an active plan"""
        if plan_id not in self.active_plans or self.active_plans[plan_id].status != "active":
            return False

        self.active_plans[plan_id].status = "paused"
        return True

    def list_plans(self) -> List[Dict[str, Any]]:
        """List all active plans with status summary"""
        result = []
        for plan in self.active_plans.values():
            pending = sum(1 for s in plan.steps if s.status == "pending")
            in_progress = sum(1 for s in plan.steps if s.status == "in_progress")
            completed = sum(1 for s in plan.steps if s.status == "completed")

            result.append({
                "id": plan.id,
                "name": plan.name,
                "goal": plan.goal,
                "status": plan.status,
                "steps": len(plan.steps),
                "completed_steps": completed,
                "pending_steps": pending,
                "in_progress_steps": in_progress,
                "created_at": plan.created_at
            })
        return result

    def get_plan(self, plan_id: str) -> Optional[Plan]:
        """Get a plan by ID"""
        return self.active_plans.get(plan_id)

    def cancel_plan(self, plan_id: str) -> bool:
        """Cancel an active plan"""
        if plan_id not in self.active_plans:
            return False

        del self.active_plans[plan_id]
        return True

    def generate_plan_from_chat(
        self,
        prompt: str,
        ai_analysis: dict
    ) -> Optional[Plan]:
        """
        Create an autonomous plan from AI analysis of user's chat.
        This is the bridge between LLM plan generation and the planning service.
        """
        if not ai_analysis or not ai_analysis.get("name"):
            return None

        name = ai_analysis.get("name", "Untitled Plan")
        goal = ai_analysis.get("goal", "")
        steps = ai_analysis.get("steps", [])

        if not steps:
            return None

        # Create plan with auto-activation for simpler plans
        return self.create_plan_from_structured_data(name, goal, [s.get("description", "") for s in steps])


# Instantiate for use across the app
planning_service = PlanningService()