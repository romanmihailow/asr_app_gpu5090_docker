# -*- coding: utf-8 -*-
"""
Модуль с расчётом метрик качества ASR (WER, CER).
"""

from dataclasses import dataclass
from typing import Tuple

from jiwer import wer as jiwer_wer
from jiwer import cer as jiwer_cer


@dataclass
class AsrMetrics:
    wer: float
    cer: float
    ref_tokens: int
    hyp_tokens: int
    ref_chars: int
    hyp_chars: int


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(text.strip().split())


def _count_chars(text: str) -> int:
    if not text:
        return 0
    # можно фильтровать пробелы, но сейчас считаем всё
    return len(text)


def compute_wer_cer(reference: str, hypothesis: str) -> AsrMetrics:
    """
    Считает WER / CER и базовые счётчики.

    reference  - эталонная расшифровка (baseline_transcript)
    hypothesis - гипотеза от ASR (WhisperX)
    """
    ref = reference or ""
    hyp = hypothesis or ""

    try:
        wer_value = float(jiwer_wer(ref, hyp))
    except Exception:
        wer_value = 1.0

    try:
        cer_value = float(jiwer_cer(ref, hyp))
    except Exception:
        cer_value = 1.0

    ref_tokens = _count_tokens(ref)
    hyp_tokens = _count_tokens(hyp)
    ref_chars = _count_chars(ref)
    hyp_chars = _count_chars(hyp)

    return AsrMetrics(
        wer=wer_value,
        cer=cer_value,
        ref_tokens=ref_tokens,
        hyp_tokens=hyp_tokens,
        ref_chars=ref_chars,
        hyp_chars=hyp_chars,
    )
