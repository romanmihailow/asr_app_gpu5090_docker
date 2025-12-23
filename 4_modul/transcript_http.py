from fastapi import FastAPI
from pydantic import BaseModel
import whisper
import logging

app = FastAPI()

# Логирование
logging.basicConfig(level=logging.INFO)

# Модель запроса
class TranscriptionRequest(BaseModel):
    audio_path: str
    model_name: str

@app.post("/transcribe")
async def transcribe(request: TranscriptionRequest):
    audio_path = request.audio_path
    model_name = request.model_name

    # Логика загрузки модели
    if model_name == "whisper-base":
        model = whisper.load_model("base")
    elif model_name == "whisper-large-v3":
        model = whisper.load_model("large-v3")
    elif model_name == "whisper-large-v3-turbo":
        model = whisper.load_model("large-v3-turbo")  # Добавлена поддержка whisper-large-v3-turbo
    else:
        return {"error": "Unsupported model name"}

    # Транскрибация аудио
    logging.info(f"Transcribing audio: {audio_path} using model {model_name}")
    result = model.transcribe(audio_path)
    return {"transcription": result["text"]}
