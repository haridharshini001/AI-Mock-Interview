# AI Mock Interview Assistant
Developed a Python-based AI Mock Interview application for technical and HR interview practice using Speech Recognition, Groq LLM and AI-generated follow-up questions.
Integrated Edge TTS, Pygame, FAISS, PyTorch and NumPy to support voice interaction, interview processing, transcript logging and automated evaluation.

An interactive AI-driven mock interview application built with Python that simulates real-time technical and HR interview scenarios. Powered by **Groq** and **Llama 3.1 (70B Versatile)**, it dynamically generates contextual follow-up questions, supports voice/audio output (TTS), and saves interview transcripts for review.

## Features
* **Dynamic Follow-Up Questions:** Generates tailored, concise interview follow-up questions based on your answers using Llama 3.1 70B via the Groq API.
* **Audio / Text-to-Speech (TTS):** Converts interview questions into `.mp3` audio for a realistic interview experience.
* **Transcript Logging:** Automatically records the session in `interview_transcript.txt` so you can review your responses afterward.

## Project Structure
```text
AI_HARI/
├── main.py                  # Main application entry point
├── gemini_helper.py         # Groq API integration & Llama 3.1 prompt logic
├── config.py                # Environment variable & API key loader
├── .env                     # API keys (ignored by Git)
└── interview_transcript.txt # Saved interview session log

Setup & Installation
 1. Clone the repository
   git clone [https://github.com/haridharshini001/AI-Mock-Interview.git](https://github.com/haridharshini001/AI-Mock-Interview.git)
cd AI-Mock-Interview/AI_HARI

 2. Install dependencies
   pip install groq python-dotenv

   (Install any additional TTS/audio libraries used in main.py, such as gtts or pygame.)
 3. Configure your API key
   Create a .env file in the AI_HARI folder and add your Groq API key:
   GROQ_API_KEY=your_groq_api_key_here

 4. Run the application
   python main.py

Tech Stack
 * Language: Python 3
 * AI Model: Llama 3.1 70B Versatile (llama-3.1-70b-versatile)
 * Inference API: Groq SDK

