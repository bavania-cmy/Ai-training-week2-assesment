import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Create 12 FAQ questions (HR, IT, Payroll)
faqs = [
    # HR
    {"dept": "HR", "question": "What is the company policy on remote work and hybrid schedules?"},
    {"dept": "HR", "question": "How many days of paid annual leave and sick leave do employees receive?"},
    {"dept": "HR", "question": "What is the procedure for submitting a resignation and serving notice period?"},
    {"dept": "HR", "question": "How can I add my spouse and children to the corporate health insurance plan?"},
    # IT
    {"dept": "IT", "question": "Steps to reset my Windows password or unlock my corporate SSO account"},
    {"dept": "IT", "question": "How do I install and configure the Cisco VPN client on my laptop?"},
    {"dept": "IT", "question": "Who do I contact to request a replacement charger or monitor hardware?"},
    {"dept": "IT", "question": "How to set up multi-factor authentication on a new mobile phone"},
    # Payroll
    {"dept": "Payroll", "question": "On which date of the month are employee wages and paychecks disbursed?"},
    {"dept": "Payroll", "question": "Where can I download my monthly payslip and annual Form 16 tax statement?"},
    {"dept": "Payroll", "question": "How do I submit travel and meal receipts for expense reimbursement?"},
    {"dept": "Payroll", "question": "How to update my bank account number for direct deposit?"},
]

# Load lightweight embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
faq_texts = [item["question"] for item in faqs]
faq_embeddings = model.encode(faq_texts)

# 2. Implement cosine_similarity(a, b) with NumPy
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

# 3. Semantic Search & Keyword Search
def semantic_search(query: str, top_k: int = 3):
    query_emb = model.encode([query])[0]
    scored = []
    for idx, emb in enumerate(faq_embeddings):
        score = cosine_similarity(query_emb, emb)
        scored.append((score, faqs[idx]["dept"], faqs[idx]["question"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def keyword_search(query: str, top_k: int = 3):
    stop_words = {"i", "is", "the", "a", "an", "to", "from", "on", "in", "when", "what", "how"}
    q_words = set(query.lower().split()) - stop_words
    scored = []
    for idx, item in enumerate(faqs):
        doc_words = set(item["question"].lower().replace("?", "").split()) - stop_words
        overlap = len(q_words.intersection(doc_words))
        scored.append((overlap, item["dept"], item["question"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for r in scored if r[0] > 0][:top_k]

# 4. Test Required Queries + 2 Extra Queries Where Semantic Wins
test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules",
    "my laptop screen broke",          # Semantic win #1
    "money back for client dinner",     # Semantic win #2
]

print("| Query | Top Keyword Result | Top Semantic Result (Score) |")
print("| :--- | :--- | :--- |")
for q in test_queries:
    kw_res = keyword_search(q, top_k=1)
    sem_res = semantic_search(q, top_k=1)
    kw_str = f"[{kw_res[0][1]}] {kw_res[0][2]}" if kw_res else "No match found"
    sem_str = f"[{sem_res[0][1]}] {sem_res[0][2]} ({sem_res[0][0]:.2f})"
    print(f"| {q} | {kw_str} | {sem_str} |")