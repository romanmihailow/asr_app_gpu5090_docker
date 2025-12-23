# -*- coding: utf-8 -*-
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent

try:
    import noisereduce as nr

    NOISEREDUCE_AVAILABLE = True
except Exception:
    NOISEREDUCE_AVAILABLE = False


@dataclass
class AudioPreprocessConfig:
    """
    Конфиг для предобработки аудио.

    audio_out_dir:
        Куда складываем предобработанные .wav.

    target_sample_rate:
        Целевая частота дискретизации.

    target_dbfs:
        Целевой уровень громкости, dBFS.

    use_noise_reduction:
        Использовать ли шумоподавление (noisereduce).

    trim_silence:
        Удалять ли тишину в начале/конце.
    """
    audio_out_dir: Path
    target_sample_rate: int = 16000
    target_dbfs: float = -20.0
    use_noise_reduction: bool = False
    trim_silence: bool = False


def ensure_ffmpeg_available() -> None:
    """
    Лёгкая проверка, что ffmpeg доступен (pydub без него не работает).
    """
    try:
        _ = AudioSegment.silent(duration=1000).set_frame_rate(16000)
    except Exception as exc:
        logging.warning(
            "Проверьте, что ffmpeg установлен и доступен в PATH. Ошибка: %s",
            exc,
        )


def _segment_dbfs(segment: AudioSegment) -> float:
    try:
        return segment.dBFS
    except Exception:
        # Очень тихий или пустой сегмент
        return -90.0


def normalize_to_target_dbfs(segment: AudioSegment, target_dbfs: float) -> AudioSegment:
    current_dbfs = _segment_dbfs(segment)
    if current_dbfs == float("-inf"):
        return segment
    change_in_dbfs = target_dbfs - current_dbfs
    return segment.apply_gain(change_in_dbfs)


def audiosegment_to_float_np(segment: AudioSegment) -> Tuple[np.ndarray, int]:
    """
    Конвертирует МОНО AudioSegment в float32 [-1.0, 1.0] + sr.
    """
    if segment.channels != 1:
        raise ValueError("Ожидался моно-сегмент для конвертации в numpy.")
    sample_width = segment.sample_width
    frame_rate = segment.frame_rate
    raw = segment.raw_data

    if sample_width == 1:
        data_u8 = np.frombuffer(raw, dtype=np.uint8)
        data = (data_u8.astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data_i16 = np.frombuffer(raw, dtype=np.int16)
        data = data_i16.astype(np.float32) / 32768.0
    elif sample_width == 4:
        data_i32 = np.frombuffer(raw, dtype=np.int32)
        data = data_i32.astype(np.float32) / 2147483648.0
    else:
        data_i16 = np.frombuffer(raw, dtype=np.int16)
        data = data_i16.astype(np.float32) / 32768.0

    return data.astype(np.float32), frame_rate


def float_np_to_audiosegment(data: np.ndarray, sr: int, template: AudioSegment) -> AudioSegment:
    """
    Конвертирует float32 [-1..1] в AudioSegment (моно), копируя формат из template.
    """
    data = np.clip(data, -1.0, 1.0)
    sample_width = template.sample_width
    frame_rate = sr

    if sample_width == 1:
        u8 = ((data * 128.0) + 128.0).round().astype(np.uint8)
        raw = u8.tobytes()
    elif sample_width == 2:
        i16 = (data * 32767.0).round().astype(np.int16)
        raw = i16.tobytes()
    elif sample_width == 4:
        i32 = (data * 2147483647.0).round().astype(np.int32)
        raw = i32.tobytes()
    else:
        i16 = (data * 32767.0).round().astype(np.int16)
        raw = i16.tobytes()

    seg = AudioSegment(
        data=raw,
        sample_width=sample_width,
        frame_rate=frame_rate,
        channels=1,
    )
    return seg


def apply_noise_reduction_mono(segment: AudioSegment, cfg: AudioPreprocessConfig) -> AudioSegment:
    """
    Применяет шумоподавление noisereduce, если включено в конфиге и библиотека доступна.
    """
    if not cfg.use_noise_reduction:
        return segment
    if not NOISEREDUCE_AVAILABLE:
        logging.warning("noisereduce не установлен, шумоподавление отключено.")
        return segment
    try:
        y, sr = audiosegment_to_float_np(segment)
        reduced = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=0.9)
        out = float_np_to_audiosegment(reduced, sr, template=segment)
        return out
    except Exception as exc:
        logging.warning("Ошибка шумоподавления: %s. Пропускаем для данного файла.", exc)
        return segment


def trim_silence_mono(segment: AudioSegment) -> AudioSegment:
    """
    Подрезка тишины в начале/конце на основе амплитуды.
    """
    if len(segment) == 0:
        return segment
    silence_thresh = _segment_dbfs(segment) - 16.0
    intervals = detect_nonsilent(
        segment,
        min_silence_len=500,
        silence_thresh=silence_thresh,
    )
    if not intervals:
        return segment

    chunks = []
    for start, end in intervals:
        chunks.append(segment[max(0, start - 200): min(len(segment), end + 200)])

    if not chunks:
        return segment
    merged = chunks[0]
    for ch in chunks[1:]:
        merged += ch
    return merged


def process_audio_file(
    src_path: Path,
    cfg: AudioPreprocessConfig,
) -> Tuple[Path, Dict[str, Any], int]:
    """
    Основная функция предобработки:
      - читает исходник
      - приводит к моно, target_sample_rate, PCM 16 bit
      - нормализует громкость
      - опционально шумодав
      - опционально подрезает тишину
      - сохраняет в cfg.audio_out_dir с тем же stem, но .wav
      - возвращает: путь к wav, audio_meta, duration_seconds
    """
    ensure_ffmpeg_available()
    logging.info("Обработка аудио: %s", src_path)

    audio = AudioSegment.from_file(src_path.as_posix())
    source_duration_sec = int(round(len(audio) / 1000))

    # Привести к моно и нужной частоте
    processed = audio.set_channels(1)
    processed = processed.set_frame_rate(cfg.target_sample_rate)
    processed = processed.set_sample_width(2)  # PCM 16 bit

    # Шумодав
    processed = apply_noise_reduction_mono(processed, cfg)

    # Нормализация
    processed = normalize_to_target_dbfs(processed, cfg.target_dbfs)

    # Подрезка тишины (по желанию)
    if cfg.trim_silence:
        processed = trim_silence_mono(processed)

    processed_duration_sec = int(round(len(processed) / 1000))

    out_dir = cfg.audio_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src_path.stem}.wav"
    processed.export(out_path.as_posix(), format="wav", parameters=["-acodec", "pcm_s16le"])

    audio_meta: Dict[str, Any] = {
        "source": {
            "file_name": src_path.name,
            "full_path": str(src_path.resolve()),
            "format": src_path.suffix.lower().lstrip("."),
            "channels": audio.channels,
            "frame_rate": audio.frame_rate,
            "sample_width": audio.sample_width,
            "duration_seconds": source_duration_sec,
        },
        "processed": {
            "file_name": out_path.name,
            "full_path": str(out_path.resolve()),
            "format": "wav",
            "channels": processed.channels,
            "frame_rate": processed.frame_rate,
            "sample_width": processed.sample_width,
            "duration_seconds": processed_duration_sec,
        },
        "processing_params": {
            "target_dbfs": cfg.target_dbfs,
            "use_noise_reduction": cfg.use_noise_reduction,
            "trim_silence": cfg.trim_silence,
            "target_sample_rate": cfg.target_sample_rate,
        },
    }

    return out_path, audio_meta, processed_duration_sec
