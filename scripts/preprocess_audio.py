# -*- coding: utf-8 -*-
"""
Модуль предобработки аудио для asr-pipeline.

Задача:
  - взять исходные локальные пути к аудио из calls_raw.file_path
    (там сейчас лежит путь из data/audio_incoming),
  - сделать предобработку (моно, 16 kHz, нормализация, и т.д.),
  - сохранить .wav в /home/adminprofteh/projects/asr-pipeline/data/audio_preprocessing,
  - переписать calls_raw.file_path на новый путь к .wav.

Запуск из корня проекта:
    python -m scripts.preprocess_audio

Опционально:
    python -m scripts.preprocess_audio --limit 100
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, List, Tuple

from asr_pipeline.db import get_connection
from asr_pipeline.audio_preproc import AudioPreprocessConfig, process_audio_file


# Жёстко фиксируем путь, как ты просил
AUDIO_PREPROCESSING_DIR = Path(
    "/home/adminprofteh/projects/asr-pipeline/data/audio_preprocessing"
)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def fetch_calls_to_process(limit: Optional[int] = None) -> List[Tuple[int, str, str]]:
    """
    Достаём из calls_raw те записи, у которых:
      - file_path не NULL и не пустой,
      - file_path ещё не указывает на audio_preprocessing.

    Возвращаем список кортежей (id, file_name, file_path).
    """
    sql = """
        SELECT id, file_name, file_path
        FROM calls_raw
        WHERE file_path IS NOT NULL
          AND file_path <> ''
          AND file_path NOT LIKE %s
        ORDER BY id
    """

    params = ["%/data/audio_preprocessing/%"]

    if limit is not None:
        sql = sql + " LIMIT %s"
        params.append(limit)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return rows
    finally:
        conn.close()


def update_file_path(call_id: int, new_path: Path) -> None:
    """
    Обновляем поле file_path в calls_raw на путь к предобработанному .wav.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE calls_raw
                SET file_path = %s
                WHERE id = %s
                """,
                (new_path.as_posix(), call_id),
            )
        conn.commit()
        logging.info("Обновлён file_path для id=%s -> %s", call_id, new_path.as_posix())
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Предобработка аудио и переписывание calls_raw.file_path на путь к .wav."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить количество обрабатываемых записей из calls_raw.",
    )

    args = parser.parse_args()
    limit: Optional[int] = args.limit if (args.limit is None or args.limit > 0) else None

    setup_logging()

    cfg = AudioPreprocessConfig(
        audio_out_dir=AUDIO_PREPROCESSING_DIR,
        target_sample_rate=16000,
        target_dbfs=-20.0,
        use_noise_reduction=False,
        trim_silence=False,
    )

    rows = fetch_calls_to_process(limit=limit)
    if not rows:
        logging.info("Нет записей для предобработки (все file_path уже указывают на audio_preprocessing).")
        return

    logging.info("Найдено записей для предобработки: %d", len(rows))

    for call_id, file_name, file_path in rows:
        src_path = Path(file_path)
        if not src_path.exists():
            logging.warning(
                "id=%s: файл не найден по пути file_path=%s, пропускаю.",
                call_id,
                file_path,
            )
            continue

        try:
            logging.info("=== Обработка id=%s, файл=%s ===", call_id, src_path.name)
            out_path, audio_meta, duration_seconds = process_audio_file(
                src_path=src_path,
                cfg=cfg,
            )
            logging.info(
                "id=%s: предобработка завершена, duration=%s сек, out=%s",
                call_id,
                duration_seconds,
                out_path.as_posix(),
            )

            # Переписываем путь в БД на новый .wav
            update_file_path(call_id=call_id, new_path=out_path)

        except Exception as exc:
            logging.exception(
                "id=%s: ошибка при предобработке файла %s: %s",
                call_id,
                src_path,
                exc,
            )


if __name__ == "__main__":
    main()
