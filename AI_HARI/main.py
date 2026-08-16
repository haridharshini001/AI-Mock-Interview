import asyncio
import edge_tts
import speech_recognition as sr
import pygame
import os
import time
import torch
import random
import warnings
import tkinter as tk
from tkinter import scrolledtext
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from gemini_helper import (
    generate_interview_followup,
    answer_candidate_question,
    generate_programming_question,
    evaluate_programming_answer
)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════

MAX_QUESTIONS = 6
PHRASE_TIME_LIMIT = 20
TIMEOUT = 20
ENERGY_THRESHOLD = 300
PAUSE_THRESHOLD = 0.6
TTS_VOICE = "en-US-JennyNeural"
TTS_RATE = "+10%"
EMBEDDING_DIM = 384

# ═══════════════════════════════════════════════════════════
# AUDIO SYSTEM (One-shot init)
# ═══════════════════════════════════════════════════════════

_pygame_initialized = False

def _init_audio():
    global _pygame_initialized
    if not _pygame_initialized:
        pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=512)
        _pygame_initialized = True

async def speak(text):
    """Non-blocking TTS with cooperative yield"""
    _init_audio()
    filename = f"tts_{int(time.time() * 1000)}.mp3"

    try:
        communicate = edge_tts.Communicate(
            text=text,
            voice=TTS_VOICE,
            rate=TTS_RATE
        )
        await communicate.save(filename)

        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.03)
    except asyncio.CancelledError:
        raise
    finally:
        try:
            os.remove(filename)
        except Exception:
            pass

# ═══════════════════════════════════════════════════════════
# MIC DISCOVERY (Cached)
# ═══════════════════════════════════════════════════════════

_cached_mic_index = None

def get_microphone():
    global _cached_mic_index
    if _cached_mic_index is not None:
        return _cached_mic_index
        
    for i, name in enumerate(sr.Microphone.list_microphone_names()):
        name_lower = name.lower()
        if any(bad in name_lower for bad in ['sound mapper', 'output', 'speaker', 'stereo mix']):
            continue
        if any(good in name_lower for good in ['microphone', 'mic', 'array', 'input']):
            _cached_mic_index = i
            return i
    return None

# ═══════════════════════════════════════════════════════════
# SPEECH RECOGNITION (Async wrapper)
# ═══════════════════════════════════════════════════════════

_recognizer = None

def get_recognizer():
    global _recognizer
    if _recognizer is None:
        _recognizer = sr.Recognizer()
        _recognizer.energy_threshold = ENERGY_THRESHOLD
        _recognizer.dynamic_energy_threshold = False
        _recognizer.pause_threshold = PAUSE_THRESHOLD
        _recognizer.phrase_threshold = 0.3
        _recognizer.non_speaking_duration = 0.5
    return _recognizer

def _listen_sync():
    """Synchronous listen — runs in thread pool"""
    recognizer = get_recognizer()
    mic_index = get_microphone()
    
    try:
        with sr.Microphone(device_index=mic_index) as source:
            print("\n🎤 [Listening...]", end="", flush=True)
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=TIMEOUT, phrase_time_limit=PHRASE_TIME_LIMIT)
            print(" ✓", flush=True)
            
        print("🔊 [Processing...]", end="", flush=True)
        text = recognizer.recognize_google(audio, language="en-US")
        print(f" ✓\nYou: {text}")
        return text
        
    except sr.WaitTimeoutError:
        print(" ⏱️ (no speech)")
        return ""
    except sr.UnknownValueError:
        print(" ❓ (unclear)")
        return ""
    except sr.RequestError as e:
        print(f" 🌐 (API: {e})")
        return ""
    except Exception as e:
        print(f" ⚠️ ({e})")
        return ""

async def listen():
    """Async wrapper — zero event loop blocking"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _listen_sync)

# ═══════════════════════════════════════════════════════════
# QUESTION BANKS — EXPANDED BASIC QUESTIONS
# ═══════════════════════════════════════════════════════════

opening_questions = [
    "Tell me about yourself.",
    "Walk me through your background.",
    "Give me a quick overview of your experience.",
    "What brings you here today?",
    "Describe yourself in a few sentences."
]

basic_questions = [
    "What are your strengths?",
    "What are your weaknesses?",
    "Why do you want this job?",
    "Why should we hire you?",
    "Where do you see yourself in 5 years?",
    "What motivates you?",
    "How do you handle stress or pressure?",
    "Tell me about a time you worked in a team.",
    "What do you know about our company?",
    "What are your salary expectations?",
    "Are you willing to relocate or work remotely?",
    "What is your greatest achievement?",
    "How do you prioritize your work?",
    "Describe your ideal work environment.",
    "What are your hobbies or interests outside of work?"
]

generic_followups = [
    "Can you elaborate on that?",
    "What would you say is your strongest skill?",
    "What kind of projects excite you the most?",
    "Where do you see yourself in two years?",
    "What are you looking for in your next role?",
    "What's a recent challenge you overcame?"
]

project_deep_dive = [
    "Walk me through the system architecture.",
    "What was the most complex algorithm you implemented?",
    "How did you handle data flow between services?",
    "What APIs or third-party services did you integrate?",
    "How would you scale this to 10x users?",
    "What edge cases did you handle?",
    "What trade-offs did you make on performance vs. maintainability?",
    "How did you ensure data consistency?",
    "What monitoring or observability did you add?",
    "If you rebuilt it today, what would you change?"
]

tech_skills = {
    'python': "Python",
    'javascript': "JavaScript",
    'java': "Java",
    'react': "React",
    'node': "Node.js",
    'sql': "SQL",
    'aws': "AWS",
    'docker': "Docker",
    'kubernetes': "Kubernetes",
    'machine learning': "ML",
    'data': "data analysis",
    'web': "web development",
    'mobile': "mobile development",
    'cloud': "cloud computing",
    'go': "Go",
    'rust': "Rust",
    'typescript': "TypeScript"
}

project_keywords = ['built', 'developed', 'project', 'system', 'app', 'platform', 'designed', 'created', 'implemented', 'architected']

question_descriptions = {
    # Opening questions
    "Tell me about yourself.": "Give a short introduction about your education, skills, and background.",
    "Walk me through your background.": "Explain your studies, experience, and journey so far.",
    "Give me a quick overview of your experience.": "Briefly describe what you have worked on.",
    "What brings you here today?": "Explain why you are interested in this opportunity.",
    "Describe yourself in a few sentences.": "Summarize who you are professionally.",
    
    # Basic questions
    "What are your strengths?": "Mention 2-3 key strengths relevant to the role.",
    "What are your weaknesses?": "Mention a real weakness and how you're improving it.",
    "Why do you want this job?": "Explain what attracts you to this specific role.",
    "Why should we hire you?": "Highlight what makes you the best fit.",
    "Where do you see yourself in 5 years?": "Share your career aspirations.",
    "What motivates you?": "Describe what drives you to do your best work.",
    "How do you handle stress or pressure?": "Give an example of how you manage tough situations.",
    "Tell me about a time you worked in a team.": "Describe a teamwork experience and your role.",
    "What do you know about our company?": "Show you've researched the company.",
    "What are your salary expectations?": "Give a reasonable range based on market research.",
    "Are you willing to relocate or work remotely?": "State your flexibility preferences.",
    "What is your greatest achievement?": "Share something you're proud of professionally.",
    "How do you prioritize your work?": "Explain your time management approach.",
    "Describe your ideal work environment.": "Share what helps you thrive at work.",
    "What are your hobbies or interests outside of work?": "Briefly mention personal interests.",
    
    # Generic follow-ups
    "Can you elaborate on that?": "Provide more detail or an example.",
    "What would you say is your strongest skill?": "Mention the skill you are most confident in.",
    "What kind of projects excite you the most?": "Talk about the projects you enjoy working on.",
    "Where do you see yourself in two years?": "Explain your near-term career goals.",
    "What are you looking for in your next role?": "Describe what you expect from your next opportunity.",
    "What's a recent challenge you overcame?": "Share a problem you solved recently."
}

# ═══════════════════════════════════════════════════════════
# RAG SYSTEM (Working retrieval)
# ═══════════════════════════════════════════════════════════

print("Loading embedding model...")
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cuda" if torch.cuda.is_available() else "cpu"
)
print(f"Device: {model.device}")

# Use Inner Product for cosine similarity (normalized vectors)
index = faiss.IndexFlatIP(EMBEDDING_DIM)
stored_texts = []


def store_conversation(question, answer):
    stored_texts.append({"question": question, "answer": answer})
    text = f"Q: {question} A: {answer}"
    embedding = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
    index.add(embedding.astype("float32"))


def retrieve_context(answer, k=2):
    """Find similar past exchanges to avoid repetition"""
    if len(stored_texts) == 0:
        return []
    embedding = model.encode([answer], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(embedding.astype("float32"), k)
    return [stored_texts[i] for i in indices[0] if i != -1 and scores[0][list(indices[0]).index(i)] > 0.5]


# ═══════════════════════════════════════════════════════════
# FOLLOW-UP GENERATOR (Project mode + deduplication)
# ═══════════════════════════════════════════════════════════

_asked_questions = set()

def generate_follow_up(answer):
    answer_lower = answer.lower()
    
    # ── BASIC QUESTION MODE (first 2-3 questions) ──
    available_basic = [q for q in basic_questions if q not in _asked_questions]
    if len(_asked_questions) < 3 and available_basic:
        q = random.choice(available_basic)
        _asked_questions.add(q)
        return q
    
    # ── PROJECT MODE ──
    if any(k in answer_lower for k in project_keywords):
        available = [q for q in project_deep_dive if q not in _asked_questions]
        if available:
            q = random.choice(available)
            _asked_questions.add(q)
            return q
    
    # ── TECH SKILL MODE ──
    topics_found = []
    for keyword, topic in tech_skills.items():
        if keyword in answer_lower and topic not in _asked_questions:
            topics_found.append(topic)
    
    if topics_found:
        topic = random.choice(topics_found)
        _asked_questions.add(topic)
        follow_ups = [
            f"How long have you been working with {topic}?",
            f"Tell me about a recent project using {topic}.",
            f"What's your expertise level with {topic}?",
            f"How do you keep your {topic} skills current?"
        ]
        return random.choice(follow_ups)
    
    # ── CONTEXTUAL CUES ──
    if any(w in answer_lower for w in ['year', 'years', 'experience']):
        q = "What has been your biggest learning in those years?"
        if q not in _asked_questions:
            _asked_questions.add(q)
            return q
    
    if any(w in answer_lower for w in ['degree', 'university', 'college', 'graduated']):
        q = "How has your education prepared you for this role?"
        if q not in _asked_questions:
            _asked_questions.add(q)
            return q
    
    # ── RAG AWARENESS ──
    contexts = retrieve_context(answer)
    if contexts:
        past_topics = set()
        for ctx in contexts:
            past_topics.update([t for t in tech_skills.values() if t.lower() in ctx['answer'].lower()])
        # Avoid repeating topics from similar past answers
        
    # ── GENERIC FALLBACK ──
    available = [q for q in generic_followups if q not in _asked_questions]
    if available:
        q = random.choice(available)
        _asked_questions.add(q)
        return q
    
    return generate_interview_followup(answer)
# ═══════════════════════════════════════════════════════════
# CODE EDITOR
# ═══════════════════════════════════════════════════════════

def open_code_editor(language, question):

    submitted_code = ""

    root = tk.Tk()
    root.title(f"{language} Coding Question")
    root.geometry("900x600")

    label = tk.Label(
        root,
        text=question,
        font=("Arial", 12),
        wraplength=850,
        justify="left"
    )

    label.pack(pady=10)

    editor = scrolledtext.ScrolledText(
        root,
        width=100,
        height=25,
        font=("Consolas", 11)
    )

    editor.pack(padx=10, pady=10)

    def submit():
        nonlocal submitted_code

        submitted_code = editor.get(
            "1.0",
            tk.END
        )

        root.destroy()

    # ---------------- Timer ----------------
    time_left = 60   # 1 minute
    timer_label = tk.Label(
        root,
        text="Time Left: 01:00",
        font=("Arial", 12),
        fg="red"
    )
    timer_label.pack()

    def countdown():
        nonlocal time_left

        if not root.winfo_exists():
            return

        mins = time_left // 60
        secs = time_left % 60

        timer_label.config(
            text=f"Time Left: {mins:02d}:{secs:02d}"
        )

        if time_left > 0:
            time_left -= 1
            root.after(1000, countdown)
        else:
            submit()   # Auto submit when time is over

    countdown()

    # ---------------------------------------

    button = tk.Button(
        root,
        text="Submit Code",
        command=submit,
        font=("Arial", 12)
    )

    button.pack(pady=10)

    root.mainloop()

    return submitted_code
# ═══════════════════════════════════════════════════════════
# INTERVIEW FLOW
# ═══════════════════════════════════════════════════════════

def format_programming_evaluation(evaluation):
    score = evaluation.get("overall_score", 0)
    verdict = evaluation.get("final_verdict", "Needs improvement.")
    correctness = evaluation.get("correctness", "Not available")
    logic = evaluation.get("logic", "Not available")
    code_quality = evaluation.get("code_quality", "Not available")
    complexity = evaluation.get("complexity", "Not available")
    readability = evaluation.get("readability", "Not available")
    suggestions = evaluation.get("suggestions", [])
    suggestions_text = "; ".join(suggestions[:3]) if suggestions else "No major suggestions."

    return (
        f"Programming Evaluation\n"
        f"Overall Score: {score}/10\n"
        f"Correctness: {correctness}\n"
        f"Logic: {logic}\n"
        f"Code Quality: {code_quality}\n"
        f"Complexity: {complexity}\n"
        f"Readability: {readability}\n"
        f"Suggestions: {suggestions_text}\n"
        f"Final Verdict: {verdict}"
    )


async def run_interview():

    conversation_history = []
    programming_evaluations = []
    question_count = 0
    is_programming_question = False
    greeting = "Hello! Thanks for coming in. Let's get started — tell me a bit about yourself."
    
    print("\n" + "=" * 60)
    print("AI INTERVIEWER")
    print("=" * 60)
    print(f"\nAI: {greeting}")
    await speak(greeting)
# --------------------------
# Programming Language Selection
# --------------------------

    print("\nAI: Which programming language would you like to be interviewed in? Python or Java?")
    await speak("Which programming language would you like to be interviewed in? Python or Java?")

    language = (await listen()).lower()

    if "java" in language:
        language = "Java"
    else:
        language = "Python"

    print(f"\nAI: Great! I will ask {language} programming questions later in the interview.")
    await speak(f"Great! I will ask {language} programming questions later in the interview.")
    current_question = random.choice(opening_questions)
    _asked_questions.add(current_question)
    
    while True:
        print(f"\n{'─' * 60}")
        
        print(f"\nAI: {current_question}")
        if question_count == 3 and is_programming_question:
            description = (
                "Write a complete working program in the code editor. "
                "Click 'Submit Code' before the timer ends."
            )
        else:
            description = question_descriptions.get(
        current_question,
        "Please answer based on your experience.")

        print(f"💡 Meaning: {description}")

        await speak(current_question)
        await speak(f"This question means {description}")
        if is_programming_question:
            await speak(
            "You have 1 minute to write your program. "
            "A code editor will open now."
            )
            answer = open_code_editor(language, current_question)

            if answer.strip():
                evaluation = evaluate_programming_answer(current_question, answer, language)
                evaluation_text = format_programming_evaluation(evaluation)
                print(f"\n{evaluation_text}")

                score = evaluation.get("overall_score", 0)
                verdict = evaluation.get("final_verdict", "Needs improvement.")
                await speak(
                    f"Programming evaluation complete. Overall score {score} out of 10. {verdict}."
                )

                programming_evaluations.append({
                    "question": current_question,
                    "language": language,
                    "evaluation": evaluation
                })
            else:
                evaluation = {
                    "overall_score": 0,
                    "final_verdict": "No code was submitted.",
                    "correctness": "No code was submitted.",
                    "logic": "No code was submitted.",
                    "code_quality": "No code was submitted.",
                    "complexity": "No code was submitted.",
                    "suggestions": ["Please provide a solution next time."],
                }
                print("\nProgramming Evaluation\nNo code was submitted.")
                programming_evaluations.append({
                    "question": current_question,
                    "language": language,
                    "evaluation": evaluation
                })
        else:
            answer = await listen()

        question_count += 1


        if answer.strip().lower() in [
            "i don't understand",
            "i dont understand",
            "can't understand",
            "cannot understand",
            "repeat",
            "repeat the question",
            "what",
            "pardon"
        ]:
            explanation = question_descriptions.get(
                current_question,
                "Please answer based on your experience.")
            repeat_text = (
                f"Sure. The question is: {current_question}. "
                f"This means: {explanation}"
            )
            print(f"\nAI: {repeat_text}")
            await speak(repeat_text)

            answer = await listen()
        if is_programming_question and not answer.strip():
            print("\n❌ No code was submitted.")
            break
        if not answer.strip():
            retry = "Sorry, I didn't catch that. Could you say that again?"
            print(f"AI: {retry}")
            await speak(retry)
            question_count -= 1
            continue
        
        conversation_history.append({
            "question":current_question,
            "answer":answer
        })
        store_conversation(current_question,answer)
        
        if question_count >= MAX_QUESTIONS:
            break
        if question_count < 4:
            current_question = generate_interview_followup(answer)
            is_programming_question = False
        else:
            current_question = generate_programming_question(language)
            is_programming_question = True
        
    closing = (
        "Thank you for your time today. I've enjoyed learning about your background. "
        "We'll review and get back to you soon. Any questions for me before we wrap up?"
    )

    print(f"\n{'=' * 60}")
    print(f"AI: {closing}")
    await speak(closing)

    final_response = await listen()

    if final_response.strip():

        final_reply = answer_candidate_question(final_response)
    else:
        final_reply = "No problem. Thanks again, and have a wonderful day!"

    print(f"\nAI: {final_reply}")
    await speak(final_reply)

    save_conversation(conversation_history, evaluations=programming_evaluations)

    print("\n" + "=" * 60)
    print("INTERVIEW REPORT")
    print("=" * 60)
    if programming_evaluations:

        scores = [
            e["evaluation"]["overall_score"]
            for e in programming_evaluations
        ]
        average_score = sum(scores) / len(scores)
    else:
        average_score = 0

    print(f"Overall Score: {average_score}/10")
    if average_score >= 4.5:
        print("Excellent Performance 🎉")
    elif average_score >= 3.5:
        print("Good Performance 👍")
    elif average_score >= 2.5:
        print("Average Performance 🙂")
    else:
        print("Needs Improvement 📚")
        
def save_conversation(history, evaluations=None):
    with open("Interview_Transcript.txt", "w", encoding="utf-8") as f:
        f.write("AI MOCK INTERVIEW — TRANSCRIPT\n")
        f.write("=" * 50 + "\n\n")
        for item in history:
            f.write(f"Interviewer: {item['question']}\n")
            f.write(f"Candidate:   {item['answer']}\n")

        if evaluations:
            f.write("\n" + "=" * 50 + "\n")
            f.write("PROGRAMMING EVALUATIONS\n")
            f.write("=" * 50 + "\n")
            for entry in evaluations:
                f.write(f"\nQuestion: {entry['question']}\n")
                f.write(f"Language: {entry['language']}\n")
                eval_data = entry['evaluation']
                f.write(f"Overall Score: {eval_data.get('overall_score', 'N/A')}/10\n")
                f.write(f"Verdict: {eval_data.get('final_verdict', 'N/A')}\n")
                f.write(f"Correctness: {eval_data.get('correctness', 'N/A')}\n")
                f.write(f"Logic: {eval_data.get('logic', 'N/A')}\n")
                f.write(f"Code Quality: {eval_data.get('code_quality', 'N/A')}\n")
                f.write(f"Suggestions: {', '.join(eval_data.get('suggestions', []))}\n")
    print("\n💾 Saved to Interview_Transcript.txt")


# ═══════════════════════════════════════════════════════════
# CLEANUP
# ═══════════════════════════════════════════════════════════

def cleanup():
    if _pygame_initialized:
        pygame.mixer.quit()


# ═══════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        asyncio.run(run_interview())
    except KeyboardInterrupt:
        print("\nInterview interrupted. Goodbye!")
    finally:
        cleanup()