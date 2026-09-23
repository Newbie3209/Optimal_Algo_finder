from fastapi import FastAPI
from src.query import retrieve
from src.aggregator import aggregate, get_context
import os
from dotenv import load_dotenv
import requests
from fastapi.middleware.cors import CORSMiddleware
load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
# -------------------------------
# LLM CALL WITH FALLBACK MODELS
# -------------------------------
def get_llm_answer(query, context):
    prompt = f"""
You are a competitive programming coach.

User Query:
{query}

Context Problems:
{context}

IMPORTANT RULES:
- DO NOT solve completely
- DO NOT compute final numeric answer
- ONLY describe the approach
- Keep explanation short (max 4–5 lines)
- No step-by-step derivations

Output STRICTLY:

OPTIMAL METHOD:
TIME COMPLEXITY:
WHY:
"""

    MODELS = [
        "deepseek/deepseek-v4-flash",   # cheaper than pro
        "qwen/qwen3.6-27b",
        "openai/gpt-5-mini"
    ]

    for model in MODELS:
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "RAG Project"
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 800,
                    "reasoning": {"effort": "low"}
                }
            )

            data = response.json()
            print(f"DEBUG ({model}):", data)

            if "choices" in data:
                return data["choices"][0]["message"]["content"]

        except Exception as e:
            print(f"Model {model} failed:", e)
            continue

    return "ERROR: All models failed"


# -------------------------------
# PARSE LLM OUTPUT
# -------------------------------
def parse_llm_output(llm_answer):
    # ✅ Handle empty response FIRST
    if not llm_answer:
        return {
            "method": "No response from model",
            "complexity": "",
            "explanation": ""
        }

    result = {
        "method": "",
        "complexity": "",
        "explanation": ""
    }

    try:
        lines = llm_answer.split("\n")
        current_section = None

        for line in lines:
            line = line.strip()

            # Case 1: Single-line format
            if line.startswith("OPTIMAL METHOD:"):
                result["method"] = line.replace("OPTIMAL METHOD:", "").strip()
                current_section = "method"
                continue

            elif line.startswith("TIME COMPLEXITY:"):
                result["complexity"] = line.replace("TIME COMPLEXITY:", "").strip()
                current_section = "complexity"
                continue

            elif line.startswith("WHY:"):
                result["explanation"] = line.replace("WHY:", "").strip()
                current_section = "explanation"
                continue

            # Case 2: Multiline format
            elif "OPTIMAL METHOD" in line:
                current_section = "method"
                continue

            elif "TIME COMPLEXITY" in line:
                current_section = "complexity"
                continue

            elif "WHY" in line:
                current_section = "explanation"
                continue

            # Append content
            if current_section and line:
                result[current_section] += " " + line

        # Clean spaces
        for key in result:
            result[key] = result[key].strip()

    except Exception as e:
        print("Parsing error:", e)

    return result

    
def sanity_check_complexity(query, parsed_output):
    q = query.lower()
    complexity = parsed_output.get("complexity")

    if not complexity:
        return parsed_output

    # Normalize string
    complexity = complexity.replace(" ", "")

    # Rule-based corrections
    if "max" in q or "maximum" in q:
        parsed_output["complexity"] = "O(N)"

    elif "min" in q or "minimum" in q:
        parsed_output["complexity"] = "O(N)"

    elif "sum" in q and "array" in q:
        parsed_output["complexity"] = "O(N)"

    elif "linear search" in parsed_output.get("method", "").lower():
        parsed_output["complexity"] = "O(N)"

    return parsed_output
def compute_confidence(matches, parsed_output):
    if not matches or not parsed_output.get("complexity"):
        return "Low"

    complexities = []
    for m in matches:
        comp = m.get("metadata", {}).get("complexity")
        if comp and comp != "Unknown":
            complexities.append(comp)

    if not complexities:
        return "Low"

    match_count = sum(1 for c in complexities if c == parsed_output["complexity"])

    ratio = match_count / len(complexities)

    if ratio > 0.6:
        return "High"
    elif ratio > 0.3:
        return "Medium"
    else:
        return "Low"


# -------------------------------
# MAIN API ENDPOINT
# -------------------------------
@app.post("/predict")
def predict(problem_description: str):
    from src.cache import semantic_cache

    # 0. Semantic Cache
    cached_response = semantic_cache.check(problem_description)
    if cached_response:
        return cached_response

    # 1. Retrieval
    matches = retrieve(problem_description)

    # 2. Context
    context = get_context(matches)

    # 3. LLM reasoning
    llm_answer = get_llm_answer(problem_description, context)

    # 4. Parse structured output
    parsed_output = parse_llm_output(llm_answer)
    parsed_output = sanity_check_complexity(problem_description, parsed_output)

    confidence = compute_confidence(matches, parsed_output)

    # 5. Topics ONLY (ignore complexity from retrieval)
    topics, _ = aggregate(matches)

    response_data = {
        "structured_data": {
            "topics": topics
        },
        "prediction": parsed_output,
        "raw_llm_answer": llm_answer
    }

    # 6. Cache
    semantic_cache.store(problem_description, response_data)

    return response_data