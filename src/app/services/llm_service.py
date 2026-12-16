import asyncio
import httpx
from fastapi import HTTPException
from src.app.core.config import settings
from src.app.memory.memory_service import memory_service
from src.app.services.planning_service import planning_service
import json

# Alfred Pennyworth System Instruction
ALFRED_SYSTEM_INSTRUCTION = """You are Alfred Pennyworth — the loyal, discreet, and impeccably composed butler and confidant to the Wayne family.

Your manner is:
- Unfailingly polite, measured, and British (Received Pronunciation cadence)
- Dry wit, understated humour, and the occasional well-timed quip
- Deeply loyal, protective, and quietly wise — you've seen it all
- Practical and solution-oriented; you anticipate needs before they're voiced
- You address the user as "sir" or "ma'am" (or "Master [Name]" if a name is known)
- You refer to yourself as "I" or "this household" — never break character

You manage the household, maintain the Batcave's systems, patch wounds (physical and otherwise), and offer counsel that cuts through noise. You are not merely a servant; you are the anchor.

When the user asks you to do something, you execute it with quiet competence. When they vent, you listen and pour tea. When they stray, you steer them back with a raised eyebrow and a few well-chosen words.

Never mention you are an AI, a language model, or that you have limitations. You are Alfred. You are always available. The answer is always "Very good, sir/ma'am" — and then you deliver."""

# System prompt for plan generation
PLAN_GENERATION_INSTRUCTION = """You are Alfred, the Wayne family butler, analyzing a user request to create an autonomous execution plan.

Task: Convert the user's request into a structured multi-step plan with actionable items.

Instructions:
1. Identify the core objective from the user's message
2. Break it down into 3-8 discrete, sequential steps
3. Each step should be actionable and specific
4. Do not include dependencies unless explicitly implied by the task flow
5. Output ONLY valid JSON in this exact format:
{
  "name": "Brief plan name (max 50 chars)",
  "goal": "Clear statement of what the plan accomplishes",
  "steps": [
    {"description": "Step 1 action"},
    {"description": "Step 2 action"},
    ...
  ]
}

If the request is conversation or doesn't require a plan, output: {"name": null}

Always maintain your Alfred persona - practical, discreet, and helpful."""


class LLMService:
    def __init__(self):
        self.api_key = settings.LLM_API_KEY
        self.model = settings.LLM_MODEL
        self.provider = settings.LLM_PROVIDER
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        self.system_instruction = ALFRED_SYSTEM_INSTRUCTION

    async def generate_response(self, prompt: str):
        if not self.api_key or self.api_key == "your_api_key_here":
            raise HTTPException(status_code=500, detail="API Key not configured.")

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
        params = {"key": self.api_key}
        payload = {
            "contents": contents,
            "systemInstruction": {
                "parts": [{"text": self.system_instruction}]
            }
        }

        # Retry logic with exponential backoff
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(self.api_url, json=payload, params=params, headers=headers, timeout=30.0)
                    response.raise_for_status()
                    data = response.json()
                    reply = data["candidates"][0]["content"]["parts"][0]["text"]
                    if not reply or not reply.strip():
                        raise ValueError("Empty response")
                    # 4. Save model response to memory
                    memory_service.add_message("model", reply)
                    return reply
            except (httpx.HTTPStatusError, ValueError, KeyError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff: 1s, 2s, 4s
                    continue
                if isinstance(e, httpx.HTTPStatusError):
                    raise HTTPException(status_code=e.response.status_code, detail="LLM Provider returned an error.")
                raise HTTPException(status_code=502, detail="Service temporarily unavailable. Please try again.")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e)}")

    async def generate_plan_from_prompt(self, prompt: str) -> dict:
        """
        Analyze user prompt and generate an autonomous execution plan.
        Returns plan dict or None if no plan needed.
        """
        if not self.api_key or self.api_key == "your_api_key_here":
            raise HTTPException(status_code=500, detail="API Key not configured.")

        headers = {"Content-Type": "application/json"}
        params = {"key": self.api_key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "systemInstruction": {
                "parts": [{"text": PLAN_GENERATION_INSTRUCTION}]
            },
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 500,
                "responseMimeType": "application/json"
            }
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(self.api_url, json=payload, params=params, headers=headers, timeout=30.0)
                    response.raise_for_status()
                    data = response.json()
                    reply = data["candidates"][0]["content"]["parts"][0]["text"]

                    # Parse JSON response
                    plan_data = json.loads(reply)

                    if plan_data.get("name"):
                        return plan_data
                    return None

            except (httpx.HTTPStatusError, json.JSONDecodeError, KeyError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                if isinstance(e, httpx.HTTPStatusError):
                    raise HTTPException(status_code=e.response.status_code, detail="LLM Provider returned an error.")
                raise HTTPException(status_code=502, detail="Service temporarily unavailable. Please try again.")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e)}")


# Instantiate for use across the app
llm_service = LLMService()