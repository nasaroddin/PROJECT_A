from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.app.core.config import settings
from src.app.services.llm_service import llm_service
from src.app.memory.memory_service import memory_service
import sqlite3
import time
import json
import asyncio
import httpx
from typing import List, Optional
from datetime import datetime

app = FastAPI(title="Alfred - Batcave Neural Interface")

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
        "version": "2.0.0"
    }

from pydantic import BaseModel
from src.app.services.planning_service import planning_service

class ChatRequest(BaseModel):
    prompt: str

class PlanRequest(BaseModel):
    name: str
    goal: str
    steps: list = []
    context: Optional[str] = None

@app.post("/chat")
async def chat(request: ChatRequest):
    response = await llm_service.generate_response(request.prompt)
    return {"prompt": request.prompt, "response": response}

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Send connection established message
        await manager.send_personal_message({
            "type": "connected",
            "message": "Neural link established. Alfred is standing by, sir."
        }, websocket)

        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message.get("type") == "chat":
                prompt = message.get("prompt", "")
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
                    await stream_llm_response(prompt, websocket)
                except Exception as e:
                    await manager.send_personal_message({
                        "type": "error",
                        "message": f"Transmission failed: {str(e)}"
                    }, websocket)
                finally:
                    await manager.send_personal_message({
                        "type": "typing",
                        "status": False
                    }, websocket)

            elif message.get("type") == "ping":
                await manager.send_personal_message({
                    "type": "pong",
                    "timestamp": time.time()
                }, websocket)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        manager.disconnect(websocket)
        await manager.send_personal_message({
            "type": "error",
            "message": f"Connection error: {str(e)}"
        }, websocket)

async def stream_llm_response(prompt: str, websocket: WebSocket):
    """Stream LLM response token by token via WebSocket"""
    if not llm_service.api_key or llm_service.api_key == "your_api_key_here":
        await manager.send_personal_message({
            "type": "error",
            "message": "API Key not configured."
        }, websocket)
        return

    # 1. Save user message to memory
    memory_service.add_message("user", prompt)

    # 2. Fetch recent conversation history & long-term facts
    history = memory_service.get_recent_history(limit=6)
    facts = memory_service.recall_facts()

    # 3. Build contents payload for Gemini including context
    contents = []

    # Add system context/facts if present
    if facts:
        facts_str = "Known facts about user/project:\n" + "\n".join([f"- {k}: {v}" for k, v in facts.items()])
        contents.append({"role": "user", "parts": [{"text": facts_str}]})
        contents.append({"role": "model", "parts": [{"text": "Understood. I will keep these facts in mind."}]})

    # Add recent conversation history
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    headers = {"Content-Type": "application/json"}
    params = {"key": llm_service.api_key}
    payload = {
        "contents": contents,
        "systemInstruction": {
            "parts": [{"text": llm_service.system_instruction}]
        },
        "generationConfig": {
            "temperature": 0.7,
            "topP": 0.8,
            "topK": 40,
            "maxOutputTokens": 2048,
        }
    }

    # Stream response from Gemini
    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    "POST",
                    llm_service.api_url.replace(":generateContent", ":streamGenerateContent"),
                    json=payload,
                    params=params,
                    headers=headers,
                    timeout=60.0
                ) as response:
                    response.raise_for_status()

                    full_reply = ""
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            try:
                                data = json.loads(line[6:])
                                if "candidates" in data and data["candidates"]:
                                    candidate = data["candidates"][0]
                                    if "content" in candidate and "parts" in candidate["content"]:
                                        for part in candidate["content"]["parts"]:
                                            if "text" in part:
                                                token = part["text"]
                                                full_reply += token
                                                await manager.send_personal_message({
                                                    "type": "token",
                                                    "text": token
                                                }, websocket)
                            except json.JSONDecodeError:
                                continue

                    # Save complete response to memory
                    if full_reply.strip():
                        memory_service.add_message("model", full_reply)

                    # Send completion signal
                    await manager.send_personal_message({
                        "type": "complete",
                        "full_response": full_reply
                    }, websocket)
                    return

        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            raise HTTPException(status_code=502, detail="Service temporarily unavailable. Please try again.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e)}")

@app.post("/memory/fact")
async def store_fact(key: str, value: str, importance: int = 1):
    memory_service.store_fact(key, value, importance)
    return {"status": "success", "stored": {key: value}}

@app.get("/memory/facts")
async def get_facts():
    return {"facts": memory_service.recall_facts()}

@app.get("/memory/stats")
async def memory_stats():
    from src.app.memory.database import DB_PATH
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM conversations")
        messages = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM long_term_memory")
        facts = cur.fetchone()[0]
    return {"messages": messages, "facts": facts}

@app.post("/memory/purge")
async def purge_memory():
    from src.app.memory.database import DB_PATH
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM conversations")
        cur.execute("DELETE FROM long_term_memory")
        conn.commit()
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
