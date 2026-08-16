import json
import re

# Import the official Groq SDK
from groq import Groq
from config import GROQ_API_KEY

# Initialize the Groq client
client = Groq(api_key=GROQ_API_KEY)

# Llama 3.3 70B is fast and great at executing structured evaluations
MODEL_NAME = "llama-3.3-70b-versatile"


def generate_interview_followup(answer):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Generate one interview follow-up question based on: {answer}. "
                    f"The response must be exactly 2 lines long."
                )
            }
        ]
    )
    # Extract the text response
    return response.choices[0].message.content.strip()


def answer_candidate_question(question):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    f"You are an HR interviewer. The candidate asked: {question}\n"
                    f"Reply naturally in 2-3 short sentences like a real interviewer."
                )
            }
        ]
    )
    return response.choices[0].message.content.strip()


def generate_programming_question(language):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    f"You are an experienced technical interviewer.\n\n"
                    f"Generate ONE {language} coding interview question.\n\n"
                    f"Rules:\n"
                    f"- Ask the candidate to write a program.\n"
                    f"- Difficulty should be Easy or Medium.\n"
                    f"- Do not give the solution.\n"
                    f"- Return only the question."
                )
            }
        ]
    )
    return response.choices[0].message.content.strip()


def _safe_json_parse(raw_text):
    if not raw_text:
        return None

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None


def evaluate_programming_answer(question, code, language):
    """Evaluate a candidate's programming answer without executing the code."""
    prompt = f"""
You are a senior technical interviewer evaluating a candidate's coding answer.
Do NOT execute the code. Evaluate only the submitted code based on the prompt, language, and code quality.

Return valid JSON only with the following structure:
{{
  "overall_score": 0-10,
  "correctness": "short explanation",
  "logic": "short explanation",
  "code_quality": "short explanation",
  "complexity": "short explanation",
  "readability": "short explanation",
  "edge_cases": "short explanation",
  "suggestions": ["suggestion 1", "suggestion 2"],
  "final_verdict": "short verdict",
  "time_complexity": "short explanation",
  "space_complexity": "short explanation",
  "would_pass_interview": true/false
}}

Question:
{question}

Programming Language:
{language}

Candidate Code:
{code}
"""

    # We use response_format for structured JSON generation
    response = client.chat.completions.create(
        model=MODEL_NAME,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    
    raw_text = response.choices[0].message.content
    payload = _safe_json_parse(raw_text or "")

    if isinstance(payload, dict):
        return {
            "overall_score": payload.get("overall_score", 0),
            "correctness": payload.get("correctness", "Unable to evaluate accurately."),
            "logic": payload.get("logic", "Unable to evaluate accurately."),
            "code_quality": payload.get("code_quality", "Unable to evaluate accurately."),
            "complexity": payload.get("complexity", "Unable to evaluate accurately."),
            "readability": payload.get("readability", "Unable to evaluate accurately."),
            "edge_cases": payload.get("edge_cases", "Unable to evaluate accurately."),
            "suggestions": payload.get("suggestions", ["Improve structure and clarity."]),
            "final_verdict": payload.get("final_verdict", "Needs improvement."),
            "time_complexity": payload.get("time_complexity", "Not provided."),
            "space_complexity": payload.get("space_complexity", "Not provided."),
            "would_pass_interview": payload.get("would_pass_interview", False),
        }

    return {
        "overall_score": 0,
        "correctness": "Unable to parse the evaluation response.",
        "logic": "Unable to parse the evaluation response.",
        "code_quality": "Unable to parse the evaluation response.",
        "complexity": "Unable to parse the evaluation response.",
        "readability": "Unable to parse the evaluation response.",
        "edge_cases": "Unable to parse the evaluation response.",
        "suggestions": ["Try again or provide more complete code."],
        "final_verdict": "Needs improvement.",
        "time_complexity": "Not provided.",
        "space_complexity": "Not provided.",
        "would_pass_interview": False,
    }