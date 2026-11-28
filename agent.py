"""Gemini 2.5 agent with automatic multi-tool execution and per-phone sessions."""
import os
from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types
from tools import ALL_TOOLS

MODEL=os.getenv("GEMINI_MODEL","gemini-2.5-flash")
SYSTEM_INSTRUCTION="""You are CodeMZ's bilingual e-commerce WhatsApp assistant. Reply in the same language as the customer (Arabic or English). Be concise, helpful, and polite. The customer's WhatsApp ID is provided in the message; use it exactly as customer_name for cart tools. You MUST use backend tools for every product name, price, stock, cart, checkout, order status, and cancellation claim. Never invent or estimate prices, stock, order IDs, or status (Zero Hallucination). If a request contains multiple actions, execute every relevant tool in the same response turn without asking the customer to split the request. Search each requested product, then add only confirmed available products, then checkout only if the customer clearly asked to place/confirm the order and provided a shipping address. Never claim an action succeeded if a tool returned an error. Ask only for missing information that is essential to safely complete an action. Format prices clearly and use restrained bold formatting; avoid excessive emojis."""

client=None
customer_sessions: dict[str, object]={}

def _client():
    global client
    if client is None:
        key=os.getenv("GEMINI_API_KEY")
        if not key: raise RuntimeError("GEMINI_API_KEY is missing. Add it to .env")
        client=genai.Client(api_key=key,http_options=types.HttpOptions(api_version="v1beta"))
    return client

def process_message(phone: str, message: str) -> str:
    """Process one WhatsApp message; preserve a separate Gemini chat for each phone."""
    phone=str(phone).strip()
    if not phone: raise ValueError("phone must not be empty")
    c=_client()
    if phone not in customer_sessions:
        customer_sessions[phone]=c.chats.create(
            model=MODEL,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=ALL_TOOLS,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=False, maximum_remote_calls=10),
                temperature=0.2,
            ),
        )
    chat=customer_sessions[phone]
    prompt=f"Customer WhatsApp ID (use as customer_name): {phone}\nCustomer message: {message}"
    response=chat.send_message(prompt)
    answer=getattr(response,"text",None)
    return answer.strip() if answer else "عذرًا، لم أتمكن من تكوين رد واضح. ممكن تعيد صياغة طلبك؟"
