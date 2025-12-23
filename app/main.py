import logging
import tempfile
from pathlib import Path
from threading import Lock
from typing import Dict

import anyio
import torch
import whisper
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from asr_pipeline.audio_preproc import AudioPreprocessConfig, process_audio_file

app = FastAPI()

logging.info("Torch: cuda_available=%s cuda_version=%s torch_version=%s",
             torch.cuda.is_available(), torch.version.cuda, torch.__version__)
if torch.cuda.is_available():
    logging.info("CUDA devices: %s", torch.cuda.device_count())
    logging.info("CUDA device[0]: %s", torch.cuda.get_device_name(0))


_MODEL_CACHE: Dict[str, "whisper.Whisper"] = {}
_MODEL_LOCK = Lock()

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



class TranscriptionRequest(BaseModel):
    audio_path: str
    model_name: str


def _resolve_whisper_model_name(model_name: str) -> str:
    if model_name == "whisper-base":
        return "base"
    if model_name == "whisper-large-v3":
        return "large-v3"
    if model_name == "whisper-large-v3-turbo":
        return "large-v3-turbo"
    raise ValueError(f"Unsupported model name: {model_name}")


def _get_device() -> str:
    return _DEVICE



def _get_model(model_name: str) -> "whisper.Whisper":
    whisper_name = _resolve_whisper_model_name(model_name)
    device = _get_device()

    cache_key = f"{whisper_name}::{device}"

    model = _MODEL_CACHE.get(cache_key)
    if model is not None:
        return model

    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(cache_key)
        if model is not None:
            return model

        logging.info("Loading Whisper model: %s on device=%s", whisper_name, device)
        model = whisper.load_model(whisper_name, device=device)
        _MODEL_CACHE[cache_key] = model
        return model


def _preprocess_to_temp_wav(src_path: Path) -> Path:
    if not src_path.exists():
        raise FileNotFoundError(f"Audio file not found: {src_path}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="asr_preproc_"))
    cfg = AudioPreprocessConfig(
        audio_out_dir=tmp_dir,
        target_sample_rate=16000,
        target_dbfs=-20.0,
        use_noise_reduction=False,
        trim_silence=False,
    )

    out_path, audio_meta, duration_seconds = process_audio_file(
        src_path=src_path,
        cfg=cfg,
    )

    logging.info(
        "Preprocessing done: src=%s out=%s duration=%s sec",
        src_path.as_posix(),
        out_path.as_posix(),
        duration_seconds,
    )

    return out_path


def _transcribe_blocking(audio_path: str, model_name: str) -> dict:
    src_path = Path(audio_path)

    if not src_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {audio_path}")

    tmp_wav_path: Path = _preprocess_to_temp_wav(src_path)

    try:
        model = _get_model(model_name)
        device = _get_device()

        logging.info("Transcribing: %s model=%s device=%s", tmp_wav_path.as_posix(), model_name, device)

        # fp16 имеет смысл только на CUDA
        use_fp16 = (device == "cuda")
        result = model.transcribe(
            tmp_wav_path.as_posix(),
            fp16=use_fp16,
            task="transcribe",
            language="ru",
            temperature=0.0,
            condition_on_previous_text=False,
        )


        text = result.get("text", "")

        return {"transcription": text}

    finally:
        try:
            tmp_dir = tmp_wav_path.parent
            if tmp_wav_path.exists():
                tmp_wav_path.unlink()
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
        except Exception:
            logging.exception("Failed to cleanup temp preprocessing files")

@app.on_event("startup")
async def _startup() -> None:
    # Прогреваем модель при старте контейнера (можешь поменять на base для быстрого старта)
    try:
        _get_model("whisper-large-v3-turbo")
        logging.info("Warmup OK (model loaded on %s)", _get_device())
    except Exception:
        logging.exception("Warmup failed")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe(request: TranscriptionRequest) -> dict:
    audio_path = request.audio_path
    model_name = request.model_name

    if not audio_path or not isinstance(audio_path, str):
        raise HTTPException(status_code=400, detail="audio_path is required")

    try:
        return await anyio.to_thread.run_sync(_transcribe_blocking, audio_path, model_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
