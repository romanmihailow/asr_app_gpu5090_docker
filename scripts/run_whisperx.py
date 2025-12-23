# -*- coding: utf-8 -*-
"""
Модуль локальной транскрибации WhisperX large-v2.

Задача:
  - брать предобработанные .wav файлы из calls_raw.file_path
  - прогонять через WhisperX large-v2
  - сохранять результат в таблицу asr_experiments
  - считать WER и CER относительно baseline_transcript
  - ничего не менять в calls_raw

Запуск:
    python -m scripts.run_whisperx
    python -m scripts.run_whisperx --limit 10
    python -m scripts.run_whisperx --id 123
    python -m scripts.run_whisperx --overwrite

Требования:
    pip install git+https://github.com/m-bain/whisperx.git
    pip install jiwer
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, List, Tuple

import torch
import whisperx
from jiwer import wer, cer

from asr_pipeline.db import get_connection


ENGINE_NAME = "whisperx"
MODEL_NAME = "large-v2"
MODEL_VERSION = "2024-12-06"


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


# ------------------------------------------------------------
# Выбор звонков для транскрибации
# ------------------------------------------------------------
def fetch_calls_to_transcribe(
    call_id_filter: Optional[List[int]],
    limit: Optional[int],
    overwrite: bool
) -> List[Tuple[int, str, str, str]]:
    """
    Возвращает список:
        (call_id, file_name, file_path(.wav), baseline_transcript)

    Фильтры:
        - если call_id_filter указан → только эти id
        - если overwrite=False → исключать записи, которые уже транскрибированы этой моделью
    """

    conn = get_connection()
    try:
        with conn.cursor() as cur:

            base_sql = """
                SELECT c.id,
                       c.file_name,
                       c.file_path,
                       c.baseline_transcript
                FROM calls_raw c
                WHERE c.file_path IS NOT NULL
                  AND c.file_path <> ''
            """

            params = []

            # фильтр по id
            if call_id_filter:
                placeholders = ",".join(["%s"] * len(call_id_filter))
                base_sql += f" AND c.id IN ({placeholders})"
                params.extend(call_id_filter)

            # исключаем уже существующие эксперименты этой модели
            if not overwrite:
                base_sql += """
                    AND NOT EXISTS (
                        SELECT 1
                        FROM asr_experiments e
                        WHERE e.call_id = c.id
                          AND e.engine = %s
                          AND e.model_name = %s
                    )
                """
                params.append(ENGINE_NAME)
                params.append(MODEL_NAME)

            base_sql += " ORDER BY c.id"

            if limit is not None:
                base_sql += " LIMIT %s"
                params.append(limit)

            cur.execute(base_sql, params)
            rows = cur.fetchall()

            return rows

    finally:
        conn.close()


# ------------------------------------------------------------
# Вставка результата модели
# ------------------------------------------------------------
def insert_asr_experiment(
    call_id: int,
    hypothesis: str,
    wer_value: float,
    cer_value: float,
) -> None:

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            sql = """
                INSERT INTO asr_experiments (
                    call_id,
                    engine,
                    model_name,
                    model_version,
                    hypothesis,
                    wer_vs_baseline,
                    cer_vs_baseline,
                    notes
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, NULL)
            """

            cur.execute(
                sql,
                (
                    call_id,
                    ENGINE_NAME,
                    MODEL_NAME,
                    MODEL_VERSION,
                    hypothesis,
                    wer_value,
                    cer_value,
                ),
            )

        conn.commit()
        logging.info("ASR experiment inserted: call_id=%s", call_id)

    finally:
        conn.close()


# ------------------------------------------------------------
# Локальная транскрибация WhisperX large-v2
# ------------------------------------------------------------
def load_whisperx_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.info("Loading WhisperX model large-v2 on device=%s ...", device)

    model = whisperx.load_model(
        MODEL_NAME,
        device=device,
        compute_type="float16" if device == "cuda" else "int8"
    )

    return model, device


def run_whisperx_transcription(model, device: str, audio_path: str) -> str:
    """
    Возвращает простой текст (без alignments).
    """

    logging.info("Transcribing audio: %s", audio_path)

    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=16)

    # результат Whisper X:
    # result = {"segments": [...], "text": "..."}
    text = result.get("text", "").strip()

    return text


# ------------------------------------------------------------
# Основная логика запуска
# ------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Локальная транскрибация WhisperX large-v2"
    )

    parser.add_argument("--id", type=int, action="append",
                        help="call_id для транскрибации (можно несколько раз).")
    parser.add_argument("--limit", type=int, default=None,
                        help="лимит количества обработанных записей.")
    parser.add_argument("--overwrite", action="store_true",
                        help="перезаписывать существующие эксперименты этой модели.")

    args = parser.parse_args()

    call_ids = args.id if args.id else None
    limit = args.limit if (args.limit is None or args.limit > 0) else None
    overwrite = bool(args.overwrite)

    setup_logging()

    logging.info("=== WhisperX transcription started ===")
    logging.info("Filter call_ids: %s", call_ids)
    logging.info("limit=%s overwrite=%s", limit, overwrite)

    rows = fetch_calls_to_transcribe(call_ids, limit, overwrite)

    if not rows:
        logging.info("Нет записей для транскрибации.")
        return

    logging.info("Found %d records for transcription", len(rows))

    # Загружаем модель один раз
    model, device = load_whisperx_model()

    # Проходим по звонкам
    for call_id, file_name, file_path, baseline_text in rows:
        logging.info("=== call_id=%s file=%s ===", call_id, file_name)

        wav_path = Path(file_path)
        if not wav_path.exists():
            logging.error("Файл не найден: %s", file_path)
            continue

        try:
            hypothesis = run_whisperx_transcription(model, device, str(wav_path))

            # baseline может быть пустым — тогда WER/CER ставим NULL
            if baseline_text:
                wer_value = round(wer(baseline_text, hypothesis), 3)
                cer_value = round(cer(baseline_text, hypothesis), 3)
            else:
                wer_value = None
                cer_value = None

            logging.info(
                "call_id=%s | WER=%s | CER=%s",
                call_id, wer_value, cer_value
            )

            insert_asr_experiment(
                call_id=call_id,
                hypothesis=hypothesis,
                wer_value=wer_value,
                cer_value=cer_value,
            )

        except Exception as exc:
            logging.exception("Ошибка при транскрибации call_id=%s: %s", call_id, exc)

    logging.info("=== WhisperX transcription finished ===")


if __name__ == "__main__":
    main()
