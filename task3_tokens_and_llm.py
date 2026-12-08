import os
import tiktoken
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# 1. Token Counting with tiktoken
enc = tiktoken.get_encoding("cl100k_base")
texts = [
    "Hello, how can I help you today?",
    "Artificial intelligence transforms unstructured customer support tickets into actionable insights.",
    "def cosine_similarity(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))",
    "GST @ 18% on INR 45,250.00 = INR 8,145.00 (Invoice #INV-2026-0891)."
]

print("=== 1. TOKEN COUNT & WORDS PER TOKEN ===")
print("| Text Type | Words | Tokens | Words/Token |")
print("| :--- | :--- | :--- | :--- |")
labels = ["Short Greeting", "Standard English", "Python Code", "Numbers & Symbols"]
for label, t in zip(labels, texts):
    words = len(t.split())
    tokens = len(enc.encode(t))
    print(f"| {label} | {words} | {tokens} | {words/tokens:.2f} |")

# 2. Monthly Cost Estimation
chats_per_day = 300
days = 30
in_tokens_per_chat = 1200
out_tokens_per_chat = 300

total_in_tokens = chats_per_day * days * in_tokens_per_chat
total_out_tokens = chats_per_day * days * out_tokens_per_chat

# Reference rates (adjust to trainer's sheet if different)
input_price_per_1m = 0.10
output_price_per_1m = 0.40

monthly_in_cost = (total_in_tokens / 1_000_000) * input_price_per_1m
monthly_out_cost = (total_out_tokens / 1_000_000) * output_price_per_1m
total_monthly_cost = monthly_in_cost + monthly_out_cost

print("\n=== 2. MONTHLY COST ESTIMATE (30 DAYS) ===")
print(f"Total Input Tokens:  {total_in_tokens:,} (${monthly_in_cost:.2f})")
print(f"Total Output Tokens: {total_out_tokens:,} (${monthly_out_cost:.2f})")
print(f"Total Monthly Cost:  ${total_monthly_cost:.2f}")

# 3 & 4. Temperature & Hallucination Experiments
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

print("\n=== 3. TEMPERATURE COMPARISON (5 RUNS) ===")
prompt = "Write a one-sentence tagline for an AI billing assistant."
for temp in [0.0, 1.0]:
    print(f"\nTemperature = {temp}:")
    for i in range(5):
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temp,
                max_output_tokens=50,
            ),
        )
        print(f"  Run {i+1}: {resp.text.strip()}")

print("\n=== 4. HALLUCINATION TEST ===")
fake_fact_q = "What was the revenue of Yoho Technologies' Mars colony division in 2024?"
for guard in [False, True]:
    sys_msg = "Say 'I don't know' if you are unsure." if guard else "Answer concisely."
    resp = client.models.generate_content(
        model=MODEL,
        contents=fake_fact_q,
        config=types.GenerateContentConfig(
            system_instruction=sys_msg,
            temperature=0.0,
        ),
    )
    print(f"Guardrail={guard}: {resp.text.strip()}")