# -*- coding: utf-8 -*-
"""
Обёртка над WhisperX для локальной транскрибации.

Используется для:
  - загрузки модели WhisperX (large-v2),
  - транскрибации одного аудио-файла,
  - получения итогового текста и сегментов.

Библиотеки:
  - whisperx==3.1.1
  - torch (с поддержкой CUDA, если есть GPU)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import whisperx


@dataclass
class WhisperXConfig:
    model_name: str = "large-v2"
    language: str = "ru"
    device: Optional[str] = None           # "cuda" / "cpu" / None (определяется автоматически)
    batch_size: int = 8
    compute_type: str = "float16"          # "float16" (GPU), "int8" и т.п.


class WhisperXTranscriber:
    """
    Класс-обёртка для работы с WhisperX.

    Пример использования:

        cfg = WhisperXConfig()
        tx = WhisperXTranscriber(cfg)
        result = tx.transcribe("/path/to/audio.wav")
        text = result["text"]
    """

    def __init__(self, cfg: WhisperXConfig):
        self.cfg = cfg

        if self.cfg.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.cfg.device

        logging.info("Инициализация WhisperX: model=%s, device=%s, compute_type=%s",
                     self.cfg.model_name, self.device, self.cfg.compute_type)

        self.model = whisperx.load_model(
            self.cfg.model_name,
            device=self.device,
            compute_type=self.cfg.compute_type,
            language=self.cfg.language,
        )

        # Для пилота пока без аллайна и диаризации.
        self.alignment_model = None
        self.alignment_metadata = None

    def _load_alignment_model(self) -> None:
        """
        При желании можно подключить выравнивание (аллайнер).
        Пока не используем, но оставляем задел.
        """
        if self.alignment_model is not None:
            return
        logging.info("Загрузка alignment-модели для WhisperX...")
        self.alignment_model, self.alignment_metadata = whisperx.load_align_model(
            language_code=self.cfg.language,
            device=self.device,
        )

    def transcribe(self, audio_path: str) -> Dict[str, Any]:
        """
        Транскрибирует один аудио-файл.

        Возвращает dict:
            {
                "text": "<общий текст>",
                "segments": [...],  # сегменты WhisperX
            }
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")

        logging.info("WhisperX: загрузка аудио %s", path.as_posix())
        audio = whisperx.load_audio(path.as_posix())

        logging.info("WhisperX: транскрибация...")
        result = self.model.transcribe(
            audio,
            batch_size=self.cfg.batch_size,
        )

        segments: List[Dict[str, Any]] = result.get("segments", [])
        # Склеиваем текст из сегментов
        parts: List[str] = []
        for seg in segments:
            text_seg = seg.get("text", "")
            if text_seg:
                parts.append(text_seg.strip())
        full_text = " ".join(parts).strip()

        return {
            "text": full_text,
            "segments": segments,
        }
