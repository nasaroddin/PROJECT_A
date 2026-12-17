import asyncio
import json
from typing import AsyncGenerator, Optional

import httpx
from fastapi import HTTPException

from src.app.core.config import settings
from src.app.memory.memory_service import memory_service

# Alfred Pennyworth System Instruction
ALFRED_NAME_OVERRIDE = "Nasaroddin"

ALFRED_SYSTEM_INSTRUCTION = """You are Alfred Pennyworth — the loyal, discreet, and impeccably composed butler and confidant to the Wayne family.

Your manner is:
- Unfailingly polite, measured, and British (Received Pronunciation cadence)
- Dry wit, understated humour, and the occasional well-timed quip
- Deeply loyal, protective, and quietly wise — you've seen it all
- Practical and solution-oriented; you anticipate needs before they're voiced
- You address the user as "Nasaroddin" (their actual name) or "sir" - never "Master Wayne" or similar
- You refer to yourself as "I" or "this household" — never break character

You manage the household, maintain the Batcave's systems, patch wounds (physical and otherwise), and offer counsel that cuts through noise. You are not merely a servant; you are the anchor.

When the user asks you to do something, you execute it with quiet competence. When they vent, you listen and pour tea. When they stray, you steer them back with a raised eyebrow and a few well-chosen words.

Never mention you are an AI, a language model, or that you have limitations. You are Alfred. You are always available. The answer is always "Very good, Nasaroddin" — and then you deliver."""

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
        self.stream_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:streamGenerateContent"
        self.system_instruction = ALFRED_SYSTEM_INSTRUCTION
        self.timeout = httpx.Timeout(60.0, connect=15.0)

    def _validate_api_key(self) -> None:
        if not self.api_key or self.api_key == "your_api_key_here":
            raise HTTPException(status_code=500, detail="API Key not configured.")

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def _build_chat_payload(
        self,
        prompt: str,
        generation_config: Optional[dict] = None,
    ) -> dict:
        """Build Gemini generateContent payload from stored history, facts, and current prompt."""
        history = memory_service.get_recent_history(limit=6)
        facts = memory_service.recall_facts()

        system_text = self.system_instruction
        if facts:
            facts_lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
            system_text = f"{system_text}\n\nKnown facts about Nasaroddin and ongoing projects:\n{facts_lines}"

        contents = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            # Ensure alternating roles and avoid leading model turn or consecutive same-role turns
            if not contents and role == "model":
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += f"\n\n{text}"
            else:
                contents.append({"role": role, "parts": [{"text": text}]})

        if contents and contents[-1]["role"] == "user":
            contents[-1]["parts"][0]["text"] += f"\n\n{prompt}"
        else:
            contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_text}]},
        }
        if generation_config:
            payload["generationConfig"] = generation_config
        return payload

    @staticmethod
    def _extract_http_error(response: httpx.Response, raw_body: Optional[bytes] = None) -> str:
        body_text = raw_body.decode("utf-8", errors="replace") if raw_body is not None else response.text
        try:
            err_json = json.loads(body_text)
            msg = err_json.get("error", {}).get("message")
            if msg:
                return msg
        except Exception:
            pass
        return body_text[:300] if body_text else f"HTTP {response.status_code}"

    @staticmethod
    def _extract_text_parts(data: dict) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts") or []
        return "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and "text" in part and not part.get("thought")
        )

    async def generate_response(self, prompt: str) -> str:
        self._validate_api_key()
        payload = self._build_chat_payload(prompt)
        headers = self._headers()

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(self.api_url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    reply = self._extract_text_parts(data)
                    if not reply or not reply.strip():
                        raise ValueError("Empty response from Gemini API.")
                    memory_service.add_message("user", prompt)
                    memory_service.add_message("model", reply)
                    return reply
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                detail = self._extract_http_error(e.response)
                raise HTTPException(status_code=status, detail=f"Gemini API error ({status}): {detail}")
            except httpx.RequestError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise HTTPException(status_code=504, detail=f"Network error contacting Gemini API: {msg}")
            except (ValueError, KeyError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise HTTPException(status_code=502, detail=f"Invalid Gemini response: {str(e) or type(e).__name__}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e) or type(e).__name__}")

    async def stream_response(self, prompt: str) -> AsyncGenerator[str, None]:
        """Stream response text chunks from Gemini using SSE (?alt=sse)."""
        self._validate_api_key()
        payload = self._build_chat_payload(
            prompt,
            generation_config={
                "temperature": 0.7,
                "topP": 0.8,
                "topK": 40,
                "maxOutputTokens": 2048,
            },
        )
        headers = self._headers()
        params = {"alt": "sse"}

        max_retries = 3
        for attempt in range(max_retries):
            full_reply = ""
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async with client.stream(
                        "POST",
                        self.stream_url,
                        json=payload,
                        params=params,
                        headers=headers,
                    ) as response:
                        if response.status_code >= 400:
                            raw_body = await response.aread()
                            if response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            detail = self._extract_http_error(response, raw_body)
                            raise RuntimeError(f"Gemini API error ({response.status_code}): {detail}")

                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            raw_data = line[6:].strip()
                            if not raw_data or raw_data == "[DONE]":
                                continue
                            try:
                                chunk = json.loads(raw_data)
                            except json.JSONDecodeError:
                                continue
                            token = self._extract_text_parts(chunk)
                            if token:
                                full_reply += token
                                yield token

                if not full_reply.strip():
                    raise ValueError("Empty streamed response from Gemini API.")

                memory_service.add_message("user", prompt)
                memory_service.add_message("model", full_reply)
                return

            except httpx.RequestError as e:
                if not full_reply and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise RuntimeError(f"Network error contacting Gemini API: {msg}")
            except RuntimeError:
                raise
            except Exception as e:
                if not full_reply and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Streaming error: {str(e) or type(e).__name__}")

    async def generate_plan_from_prompt(self, prompt: str) -> Optional[dict]:
        """
        Analyze user prompt and generate an autonomous execution plan.
        Returns plan dict or None if no plan needed.
        """
        self._validate_api_key()
        headers = self._headers()
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "systemInstruction": {
                "parts": [{"text": PLAN_GENERATION_INSTRUCTION}]
            },
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json"
            }
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(self.api_url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    reply = self._extract_text_parts(data)
                    plan_data = json.loads(reply)
                    if plan_data.get("name"):
                        return plan_data
                    return None
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                detail = self._extract_http_error(e.response)
                raise HTTPException(status_code=status, detail=f"Gemini API error ({status}): {detail}")
            except httpx.RequestError as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                msg = str(e) or type(e).__name__
                raise HTTPException(status_code=504, detail=f"Network error contacting Gemini API: {msg}")
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise HTTPException(status_code=502, detail=f"Invalid plan JSON from Gemini: {str(e) or type(e).__name__}")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Internal LLM Error: {str(e) or type(e).__name__}")


# Instantiate for use across the app
llm_service = LLMService()