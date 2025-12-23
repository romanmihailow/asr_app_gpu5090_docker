import requests
import os

# URL сервера FastAPI
url = "http://192.168.1.48:8000/transcribe"  # Убедитесь, что сервер работает по этому адресу

# Путь к аудиофайлу для транскрибации
audio_path = "/home/adminprofteh/projects/asr-pipeline/data/audio_preprocessing/mix_13003_16e001__2025_11_25__07_01_05_700.wav"

# Название модели для транскрибации
model_name = "whisper-large-v3-turbo"

# Параметры запроса
payload = {
    "audio_path": audio_path,
    "model_name": model_name
}

# Отправка POST запроса на сервер FastAPI
try:
    response = requests.post(url, json=payload)
    response.raise_for_status()  # Проверка на ошибки в ответе
    
    # Выводим полный ответ для диагностики
    print("Ответ от сервера:", response.text)
    
    # Извлечение транскрибированного текста из ответа
    result = response.json()
    transcription = result.get("transcription", "")
    
    if transcription:
        print("Транскрипция:")
        print(transcription)
    else:
        print("Не удалось получить транскрипцию.")
except requests.exceptions.RequestException as e:
    print(f"Ошибка при отправке запроса: {e}")
