from contextlib import asynccontextmanager
import logging
import uuid
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.app.core.config import settings
from src.app.services.llm_service import llm_service
from src.app.memory.database import LEGACY_SESSION_ID, init_db
from src.app.memory.memory_service import memory_service
from src.app.memory.privacy import PrivacyViolationError
import sqlite3
import time
import json
import asyncio
from typing import List, Optional
from datetime import datetime

logger = logging.getLogger("alfred")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="Alfred - Batcave Neural Interface", lifespan=lifespan)

# Serve static UI files
app.mount("/static", StaticFiles(directory="src/app/static"), name="static")

# WebSocket Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_text(json.dumps(message))

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_text(json.dumps(message))
            except:
                pass

manager = ConnectionManager()

@app.get("/")
async def root():
    return FileResponse("src/app/static/index.html")

@app.get("/api/status")
async def api_status():
    return {
        "status": "online",
        "latency_ms": 0,
        "timestamp": time.time(),
        "version": "2.0.0",
        "model": settings.LLM_MODEL,
    }

from pydantic import BaseModel
from src.app.services.planning_service import planning_service

class ChatRequest(BaseModel):
    prompt: str
    session_id: Optional[str] = None

class SessionCreateRequest(BaseModel):
    title: str = "New Chat"

class MemoryFactCreateRequest(BaseModel):
    key: str
    value: str
    importance: int = 1
    category: str = "general"

class MemoryFactUpdateRequest(BaseModel):
    key: Optional[str] = None
    value: Optional[str] = None
    importance: Optional[int] = None
    category: Optional[str] = None

class MemoryCorrectRequest(BaseModel):
    value: str
    key: Optional[str] = None
    importance: Optional[int] = None
    category: Optional[str] = None

class PurgeRequest(BaseModel):
    confirm: bool = False

class PlanRequest(BaseModel):
    name: str
    goal: str
    steps: list = []
    context: Optional[str] = None

@app.post("/chat")
async def chat(request: ChatRequest):
    active_session = llm_service._resolve_session_id(request.session_id)
    response = await llm_service.generate_response(request.prompt, session_id=active_session)
    llm_service.schedule_memory_extraction(request.prompt, response, session_id=active_session)
    return {"prompt": request.prompt, "response": response, "session_id": active_session}

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await manager.connect(websocket)
    ws_default_session = f"ws-{uuid.uuid4().hex[:12]}"
    try:
        # Send connection established message
        await manager.send_personal_message({
            "type": "connected",
            "message": "Neural link established. Alfred is standing by, sir.",
            "session_id": ws_default_session,
        }, websocket)

        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("type") == "chat":
                prompt = message.get("prompt", "")
                session_id = (message.get("session_id") or "").strip() or ws_default_session
                if not prompt:
                    await manager.send_personal_message({
                        "type": "error",
                        "message": "Empty prompt received."
                    }, websocket)
                    continue

                # Send typing indicator
                await manager.send_personal_message({
                    "type": "typing",
                    "status": True
                }, websocket)

                try:
                    # Stream the response
                    await stream_llm_response(prompt, websocket, session_id=session_id)
                except Exception as e:
                    logger.exception("WebSocket chat transmission failed")
                    detail = getattr(e, "detail", None) or str(e) or type(e).__name__
                    await manager.send_personal_message({
                        "type": "error",
                        "message": f"Transmission failed: {detail}"
                    }, websocket)
                finally:
                    try:
                        await manager.send_personal_message({
                            "type": "typing",
                            "status": False
                        }, websocket)
                    except Exception:
                        pass

            elif message.get("type") == "ping":
                await manager.send_personal_message({
                    "type": "pong",
                    "timestamp": time.time()
                }, websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        manager.disconnect(websocket)

async def stream_llm_response(prompt: str, websocket: WebSocket, session_id: str):
    """Stream LLM response token by token via WebSocket."""
    full_reply = ""
    async for token in llm_service.stream_response(prompt, session_id=session_id):
        full_reply += token
        await manager.send_personal_message({
            "type": "token",
            "text": token
        }, websocket)

    llm_service.schedule_memory_extraction(prompt, full_reply, session_id=session_id)
    await manager.send_personal_message({
        "type": "complete",
        "full_response": full_reply,
        "session_id": session_id,
    }, websocket)

@app.post("/memory/session")
async def create_session(payload: Optional[SessionCreateRequest] = Body(default=None)):
    title = payload.title if payload else "New Chat"
    session = memory_service.create_session(title=title)
    return {"session": session}

@app.get("/memory/sessions")
async def list_sessions(limit: int = Query(default=50, ge=1, le=200)):
    return {"sessions": memory_service.list_sessions(limit=limit)}

@app.get("/memory/history")
async def get_history(
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
):
    target_session = (session_id or "").strip() or LEGACY_SESSION_ID
    messages = memory_service.get_session_history(target_session, limit=limit)
    return {"session_id": target_session, "messages": messages}

@app.post("/memory/fact")
async def store_fact(
    key: Optional[str] = Query(default=None),
    value: Optional[str] = Query(default=None),
    importance: int = Query(default=1),
    category: str = Query(default="general"),
    payload: Optional[MemoryFactCreateRequest] = Body(default=None),
):
    final_key = payload.key if payload is not None else key
    final_value = payload.value if payload is not None else value
    final_importance = payload.importance if payload is not None else importance
    final_category = payload.category if payload is not None else category

    if not final_key or not final_value:
        raise HTTPException(status_code=400, detail="Both 'key' and 'value' are required.")

    try:
        stored = memory_service.upsert_fact(
            key=final_key,
            value=final_value,
            importance=final_importance,
            category=final_category,
            source="manual",
        )
    except (PrivacyViolationError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {"status": "success", "stored": {stored["key"]: stored["value"]}, "fact": stored}

@app.get("/memory/facts")
async def get_facts():
    return {"facts": memory_service.recall_facts()}

@app.get("/memory/list")
async def list_memories(
    category: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    verification_status: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    include_conflicted: bool = Query(default=False),
    include_inactive: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
):
    return {
        "facts": memory_service.list_memory_items(
            category=category,
            query=q,
            verification_status=verification_status,
            state=state,
            include_conflicted=include_conflicted,
            include_inactive=include_inactive,
            limit=limit,
        )
    }

@app.get("/memory/{fact_id}/evidence")
async def get_memory_evidence(
    fact_id: int,
    context_window: int = Query(default=1, ge=0, le=3),
):
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Memory ID must be a positive integer.")
    bundle = memory_service.get_memory_evidence(fact_id, context_window=context_window)
    if not bundle:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return bundle

@app.post("/memory/{fact_id}/correct")
async def correct_memory(fact_id: int, payload: MemoryCorrectRequest):
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Memory ID must be a positive integer.")
    try:
        corrected = memory_service.correct_memory_item(
            memory_id=fact_id,
            value=payload.value,
            key=payload.key,
            importance=payload.importance,
            category=payload.category,
        )
    except (PrivacyViolationError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An active memory with that canonical key already exists.")

    if not corrected:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "corrected", "fact": corrected}

@app.post("/memory/{fact_id}/retract")
async def retract_memory(
    fact_id: int,
    confirm: bool = Query(default=False),
    payload: Optional[PurgeRequest] = Body(default=None),
):
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Memory ID must be a positive integer.")
    confirmed = confirm or (payload.confirm if payload is not None else False)
    if not confirmed:
        raise HTTPException(
            status_code=400,
            detail="Confirmation required: pass confirm=true to retract a memory.",
        )
    retracted = memory_service.retract_memory_item(fact_id)
    if not retracted:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "retracted", "fact": retracted}

@app.patch("/memory/{fact_id}")
async def update_memory(fact_id: int, payload: MemoryFactUpdateRequest):
    try:
        updated = memory_service.update_fact(
            fact_id=fact_id,
            key=payload.key,
            value=payload.value,
            importance=payload.importance,
            category=payload.category,
        )
    except (PrivacyViolationError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="A memory with that canonical key already exists.")

    if not updated:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "success", "fact": updated}

@app.delete("/memory/{fact_id}")
async def delete_memory(fact_id: int):
    if not memory_service.delete_fact(fact_id):
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "deleted", "id": fact_id}

@app.get("/memory/stats")
async def memory_stats(session_id: Optional[str] = Query(default=None)):
    return memory_service.get_stats(session_id=session_id)

@app.post("/memory/purge")
async def purge_memory(
    confirm: bool = Query(default=False),
    payload: Optional[PurgeRequest] = Body(default=None),
):
    confirmed = confirm or (payload.confirm if payload is not None else False)
    if not confirmed:
        raise HTTPException(
            status_code=400,
            detail="Confirmation required: pass confirm=true to purge all memory.",
        )
    memory_service.purge_all(confirm=True)
    return {"status": "success", "message": "Memory purged"}

# --- Autonomous Planning Endpoints ---

from pydantic import BaseModel as PydanticBaseModel

class PlanCreateRequest(PydanticBaseModel):
    title: str
    description: str = ""
    steps: Optional[list] = None


@app.post("/api/plan", response_model=dict, summary="Create a new autonomous plan")
async def create_plan_api(request: PlanCreateRequest):
    """Create a new planning task for Alfred to execute"""
    steps = request.steps or []

    plan = planning_service.create_plan(
        name=request.title,
        goal=request.description,
        steps=steps,
        context=None
    )

    # Build the response with steps included
    response_plan = {
        "id": plan.id,
        "title": plan.name,
        "description": plan.goal,
        "status": plan.status,
        "steps": [
            {
                "id": step.id,
                "description": step.description,
                "status": step.status,
                "completed": step.status == "completed",
                "created_at": step.created_at
            }
            for step in plan.steps
        ],
        "active": plan.status == "active",
        "completed": plan.status == "completed",
        "paused": plan.status == "paused",
        "created_at": plan.created_at
    }

    return {
        "plan": response_plan,
        "plans": list_plans_cache()
    }


def list_plans_cache():
    """Return list of plans with full step details"""
    result = []
    for plan in planning_service.active_plans.values():
        result.append({
            "id": plan.id,
            "title": plan.name,
            "description": plan.goal,
            "status": plan.status,
            "active": plan.status == "active",
            "completed": plan.status == "completed",
            "paused": plan.status == "paused",
            "steps": [
                {
                    "id": step.id,
                    "description": step.description,
                    "status": step.status,
                    "completed": step.status == "completed",
                    "completed_at": datetime.utcnow().isoformat() if step.status == "completed" else None,
                    "created_at": step.created_at
                }
                for step in plan.steps
            ],
            "activeStep": next((s.id for s in plan.steps if s.status == "in_progress"), None),
            "created_at": plan.created_at
        })

    # Include completed plans
    for plan in planning_service.completed_plans[-10:]:
        result.append({
            "id": plan.id,
            "title": plan.name,
            "description": plan.goal,
            "status": "completed",
            "active": False,
            "completed": True,
            "paused": False,
            "steps": [
                {
                    "id": step.id,
                    "description": step.description,
                    "status": step.status,
                    "completed": step.status == "completed",
                    "completed_at": datetime.utcnow().isoformat() if step.status == "completed" else None,
                    "created_at": step.created_at
                }
                for step in plan.steps
            ],
            "activeStep": None,
            "created_at": plan.created_at
        })

    return result


@app.get("/api/plans", summary="List all active plans")
async def list_plans():
    """List all active autonomous plans"""
    return {"plans": list_plans_cache()}


@app.post("/api/plan/{plan_id}/activate", summary="Activate a plan")
async def activate_plan(plan_id: str):
    """Activate a draft plan for autonomous execution"""
    if planning_service.activate_plan(plan_id):
        plan = planning_service.get_plan(plan_id)
        return {"status": "activated", "plan_id": plan_id, "plan": {
            "id": plan.id,
            "title": plan.name,
            "description": plan.goal,
            "status": plan.status,
            "active": True,
            "completed": False,
            "paused": False,
            "steps": [{"id": s.id, "description": s.description, "status": s.status, "completed": s.status == "completed"} for s in plan.steps]
        }}
    return {"error": "Plan not found or cannot be activated"}, 404


@app.post("/api/plan/{plan_id}/step/{step_id}/execute", summary="Execute next step in a plan")
async def execute_plan_step_endpoint(plan_id: str, step_id: str):
    """Execute the next pending step in a plan"""
    step = planning_service.execute_step(plan_id)
    if step:
        return {
            "step_id": step.id,
            "description": step.description,
            "status": step.status
        }
    return {"status": "plan_complete_or_not_found"}


@app.post("/api/plan/{plan_id}/step/{step_id}/complete", summary="Mark step as completed")
async def complete_step(plan_id: str, step_id: str, result: Optional[str] = None):
    """Mark a step as completed"""
    if planning_service.complete_step(plan_id, step_id, result):
        return {"status": "completed", "step_id": step_id}
    return {"error": "Step not found"}, 404

@app.delete("/api/plan/{plan_id}", summary="Cancel a plan")
async def cancel_plan(plan_id: str):
    """Cancel an active plan"""
    if planning_service.cancel_plan(plan_id):
        return {"status": "cancelled", "plan_id": plan_id}
    return {"error": "Plan not found"}, 404


# --- AI-Driven Plan Generation ---

class PlanGenerateRequest(PydanticBaseModel):
    prompt: str
    auto_activate: bool = True  # Whether to auto-activate generated plans


@app.post("/api/plan/generate", summary="AI-generate a plan from user prompt")
async def generate_plan(request: PlanGenerateRequest):
    """
    Analyze user prompt and automatically generate an autonomous execution plan.
    Alfred will interpret the request and create a multi-step checklist.
    """
    try:
        # Get AI analysis of how to break down the request into a plan
        ai_analysis = await llm_service.generate_plan_from_prompt(request.prompt)

        if not ai_analysis or not ai_analysis.get("name"):
            return {
                "status": "no_plan_needed",
                "message": "The request appears to be conversational and doesn't require automated planning.",
                "plan": None
            }

        # Create the plan from AI analysis
        plan = planning_service.generate_plan_from_chat(request.prompt, ai_analysis)

        if not plan:
            return {
                "status": "error",
                "message": "Failed to create plan from AI analysis",
                "plan": None
            }

        # Auto-activate if requested and plan is simple
        if request.auto_activate and plan.status == "draft":
            planning_service.activate_plan(plan.id)

        # Build response
        response_plan = {
            "id": plan.id,
            "title": plan.name,
            "description": plan.goal,
            "status": plan.status,
            "steps": [
                {
                    "id": step.id,
                    "description": step.description,
                    "status": step.status,
                    "completed": step.status == "completed",
                    "created_at": step.created_at
                }
                for step in plan.steps
            ],
            "active": plan.status == "active",
            "completed": plan.status == "completed",
            "paused": plan.status == "paused",
            "created_at": plan.created_at
        }

        return {
            "status": "generated",
            "plan": response_plan,
            "plans": list_plans_cache()
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}, 500


@app.post("/api/chat/plan", summary="Chat with AI plan generation")
async def chat_with_planning(request: ChatRequest):
    """
    Process a chat message and potentially generate an autonomous plan.
    This endpoint combines regular chat with AI-driven plan creation.
    """
    # Get regular response first
    response = await llm_service.generate_response(request.prompt)

    # Try to generate a plan
    try:
        ai_analysis = await llm_service.generate_plan_from_prompt(request.prompt)
        generated_plan = None

        if ai_analysis and ai_analysis.get("name"):
            plan = planning_service.generate_plan_from_chat(request.prompt, ai_analysis)
            if plan:
                generated_plan = {
                    "id": plan.id,
                    "title": plan.name,
                    "description": plan.goal,
                    "steps": [s.description for s in plan.steps]
                }
    except Exception:
        pass  # Plan generation failed, but we still return the response

    return {
        "prompt": request.prompt,
        "response": response,
        "generated_plan": generated_plan
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
