import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MAX_QUESTIONS = 6
PHRASE_TIME_LIMIT = 20
TIMEOUT = 20
ENERGY_THRESHOLD = 300
PAUSE_THRESHOLD = 0.6

TTS_VOICE = "en-US-JennyNeural"
TTS_RATE = "+10%"

EMBEDDING_DIM = 384