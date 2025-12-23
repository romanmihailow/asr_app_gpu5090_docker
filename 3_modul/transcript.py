import logging
from pathlib import Path
from datetime import datetime
from argparse import ArgumentParser
import os
from typing import Any, Tuple
import whisper  # добавляем импорт библиотеки whisper


def _ensure_cudnn_in_ld_library_path():
    try:
        import site
        sp = Path(site.getsitepackages()[0])

        # Важно: faster-whisper/ctranslate2 может требовать не только cudnn,
        # но и cublas + cuda runtime из wheel-пакетов nvidia.
        candidates = [
            sp / "nvidia" / "cudnn" / "lib",
            sp / "nvidia" / "cublas" / "lib",
            sp / "nvidia" / "cuda_runtime" / "lib",
        ]

        cur = os.environ.get("LD_LIBRARY_PATH", "")
        cur_list = [p for p in cur.split(":") if p]

        added = []
        for p in candidates:
            if p.exists() and str(p) not in cur_list:
                cur_list.insert(0, str(p))
                added.append(str(p))

        os.environ["LD_LIBRARY_PATH"] = ":".join(cur_list)

        if added:
            logging.info(f"Added NVIDIA libs to LD_LIBRARY_PATH: {', '.join(added)}")

    except Exception as e:
        logging.warning(f"Cannot auto-add NVIDIA libs to LD_LIBRARY_PATH: {e}")

#_ensure_cudnn_in_ld_library_path()
#print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))

def _debug_ldd_cudnn():
    try:
        import site
        import subprocess
        sp = Path(site.getsitepackages()[0])
        cudnn_lib = sp / "nvidia" / "cudnn" / "lib"
        target = cudnn_lib / "libcudnn_ops.so.9"

        print("DEBUG: cudnn target:", target)
        if not target.exists():
            print("DEBUG: cudnn target does not exist")
            return

        out = subprocess.check_output(["ldd", str(target)], text=True, stderr=subprocess.STDOUT)
        print("DEBUG: ldd libcudnn_ops.so.9:\n" + out)

    except Exception as e:
        print("DEBUG: _debug_ldd_cudnn failed:", e)

_debug_ldd_cudnn()


def _ensure_cudnn_soname_symlinks():
    try:
        import site
        sp = Path(site.getsitepackages()[0])
        cudnn_lib = sp / "nvidia" / "cudnn" / "lib"
        if not cudnn_lib.exists():
            logging.warning(f"cuDNN lib dir not found: {cudnn_lib}")
            return

        pairs = [
            ("libcudnn_ops.so.9", "libcudnn_ops.so.9.1"),
            ("libcudnn_ops.so.9", "libcudnn_ops.so.9.1.0"),

            ("libcudnn_cnn.so.9", "libcudnn_cnn.so.9.1"),
            ("libcudnn_cnn.so.9", "libcudnn_cnn.so.9.1.0"),

            ("libcudnn_adv.so.9", "libcudnn_adv.so.9.1"),
            ("libcudnn_adv.so.9", "libcudnn_adv.so.9.1.0"),

            ("libcudnn.so.9", "libcudnn.so.9.1"),
            ("libcudnn.so.9", "libcudnn.so.9.1.0"),
        ]

        created = []
        skipped = []
        for src, dst in pairs:
            src_p = cudnn_lib / src
            dst_p = cudnn_lib / dst

            if not src_p.exists():
                skipped.append(f"missing src {src}")
                continue

            if dst_p.exists():
                continue

            try:
                dst_p.symlink_to(src)
                created.append(dst)
            except Exception as e:
                logging.warning(f"Cannot create symlink {dst_p} -> {src}: {e}")

        if created:
            logging.info(f"Created cuDNN SONAME symlinks: {', '.join(created)}")
        if skipped:
            logging.info(f"Skipped cuDNN symlinks: {', '.join(skipped)}")

    except Exception as e:
        logging.warning(f"Cannot ensure cuDNN SONAME symlinks: {e}")

_ensure_cudnn_soname_symlinks()


import psycopg2
import whisper
import jiwer
from tone import StreamingCTCPipeline, read_audio
import importlib

def _debug_ldd_ctranslate2():
    try:
        import ctranslate2
        import subprocess
        so_dir = Path(ctranslate2.__file__).parent
        cands = sorted(so_dir.glob("*.so"))
        print("DEBUG: ctranslate2 dir:", so_dir)
        print("DEBUG: ctranslate2 so files:", [p.name for p in cands])

        if not cands:
            return

        target = cands[0]
        out = subprocess.check_output(["ldd", str(target)], text=True, stderr=subprocess.STDOUT)
        print(f"DEBUG: ldd {target.name}:\n" + out)

    except Exception as e:
        print("DEBUG: _debug_ldd_ctranslate2 failed:", e)

_debug_ldd_ctranslate2()




# ==========================
# КЭШ МОДЕЛЕЙ (чтобы не грузить на каждый файл)
# ==========================
# Явно задаём пути кэша (чтобы всё грузилось в домашку пользователя, под которым запускаем)
MODEL_CACHE = {}

os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
#os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"] + "/transformers")
os.environ.setdefault("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
os.environ.setdefault("CTRANSLATE2_CACHE", str(Path.home() / ".cache" / "ctranslate2"))

        
def _report_runtime(model_name: str, engine: str, runtime: str) -> None:
    msg = f"MODEL_RUNTIME: model={model_name} engine={engine} runtime={runtime}"
    logging.info(msg)
    print(msg)
          
def _get_tone_pipeline_factory():
    """
    Пытаемся найти в tone.pipeline то, чем реально создаётся пайплайн.
    В разных версиях могут отличаться имена.
    """
    m = importlib.import_module("tone.pipeline")

    # 1) Класс с разными возможными именами
    for name in (
        "StreamingCTCPipeline",
        "Pipeline",
        "ASRPipeline",
        "TonePipeline",
        "TOnePipeline",
        "TOneASRPipeline",
    ):
        if hasattr(m, name):
            return getattr(m, name)


    # 2) Иногда вместо класса может быть функция-конструктор
    for name in (
        "create_pipeline",
        "build_pipeline",
        "make_pipeline",
        "get_pipeline",
    ):
        if hasattr(m, name):
            return getattr(m, name)

    raise RuntimeError(
        "Не нашёл Pipeline в tone.pipeline. Доступные атрибуты: "
        + ", ".join(sorted([x for x in dir(m) if not x.startswith('_')]))
    )


def _init_tone_pipeline() -> Any:
    """
    Инициализация T-one Pipeline.
    Под разные версии библиотеки пробуем разные аргументы конструктора.
    """
    factory = _get_tone_pipeline_factory()

    # Для StreamingCTCPipeline в твоей версии чаще всего параметры языка не нужны на конструкторе.
    try:
        return factory()
    except TypeError:
        pass

    # Если всё-таки ждёт язык позиционно:
    try:
        return factory("ru")
    except TypeError:
        pass

    # Если вдруг поддерживает именованный параметр:
    try:
        return factory(language="ru")
    except TypeError:
        pass
    try:
        return factory(lang="ru")
    except TypeError:
        pass

    return factory()




def _tone_transcribe(pipeline: Any, audio_path: str) -> str:
    """
    Универсальный вызов распознавания для T-one Pipeline. 
    Пробуем несколько возможных API, чтобы не зависеть от версии пакета.
    """
    # 1) Самый вероятный вариант: pipeline.transcribe(path)
    if hasattr(pipeline, "transcribe"):
        out = pipeline.transcribe(audio_path)
        if isinstance(out, str):
            return out.strip()
        if isinstance(out, dict):
            # часто бывает {"text": "..."}
            return str(out.get("text", "")).strip()
        return str(out).strip()
    
    
    # 1.5) Частый вариант для streaming/ctc пайплайнов: pipeline.process(path) / pipeline.predict(path)
    for meth_name in ("process", "predict", "run", "infer"):
        if hasattr(pipeline, meth_name):
            meth = getattr(pipeline, meth_name)
            out = meth(audio_path)
            if isinstance(out, str):
                return out.strip()
            if isinstance(out, dict):
                return str(out.get("text", "")).strip()
            return str(out).strip()


    # 2) Вариант: pipeline(audio_path)
    if callable(pipeline):
        out = pipeline(audio_path)
        if isinstance(out, str):
            return out.strip()
        if isinstance(out, dict):
            return str(out.get("text", "")).strip()
        return str(out).strip()

    raise RuntimeError("T-one Pipeline: не найден метод transcribe() и объект не вызываемый.")


# ==========================
# Параметры подключения к базе данных
# ==========================
def get_connection():
    """
    Подключение к базе данных PostgreSQL.
    """
    conn = psycopg2.connect(
        host="172.18.0.3",
        port=5432,
        database="callsense_db",
        user="callsense_app",
        password="973544Aa!"
    )
    return conn


# ==========================
# Загрузка моделей ASR
# ==========================
def get_asr_model(model_name: str, use_gpu: bool = False):
    """
    Возвращает кортеж (engine, model) по имени модели.

    engine:
      - "whisper"         -> библиотека openai/whisper
      - "faster-whisper"  -> библиотека faster-whisper
      - "t-one"           -> tone StreamingCTCPipeline (onnxruntime)
    """
    cache_key = (model_name, bool(use_gpu))
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    if model_name == "whisper-base":
        # Обычная модель whisper
        import whisper  # Убедитесь, что импорт выполняется перед использованием

        device = "cuda" if use_gpu else "cpu"
        model = whisper.load_model("base", device=device)
        engine = "whisper"
        _report_runtime(model_name, engine, device)

    elif model_name == "whisper-large-v3":
        # Добавляем модель whisper-large-v3
        import whisper

        device = "cuda" if use_gpu else "cpu"
        model = whisper.load_model("large-v3", device=device)  # Загружаем whisper-large-v3
        engine = "whisper"
        _report_runtime(model_name, engine, device)

    elif model_name == "whisper-large-v3-turbo":
        # Используем стандартную модель whisper от OpenAI
        import whisper

        engine = "whisper"
        device = "cuda" if use_gpu else "cpu"
        model = whisper.load_model("large-v3-turbo", device=device)
        runtime = "cuda" if use_gpu else "cpu"

        _report_runtime(model_name, engine, runtime)
        
    elif model_name == "faster-whisper":
        # Добавляем поддержку faster-whisper
        import faster_whisper  # Импортируем библиотеку faster-whisper

        engine = "faster-whisper"
        device = "cuda" if use_gpu else "cpu"
        model = faster_whisper.WhisperModel("large-v3", device=device)  # Загружаем модель faster-whisper
        _report_runtime(model_name, engine, device)


    elif model_name == "t-one":
        # T-one через ONNXRuntime providers
        engine = "t-one"

        if use_gpu:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        try:
            model = StreamingCTCPipeline.from_hugging_face(providers=providers)
        except TypeError:
            model = StreamingCTCPipeline.from_hugging_face()

        try:
            import onnxruntime as ort
            available = ort.get_available_providers()
            logging.info(f"onnxruntime providers available: {available}")
            logging.info(f"t-one requested providers: {providers}")

            if use_gpu and "CUDAExecutionProvider" in available:
                runtime = f"cuda providers={providers}"
            else:
                runtime = f"cpu providers={providers}"

            if use_gpu and "CUDAExecutionProvider" not in available:
                logging.warning("GPU flag is set for t-one, but CUDAExecutionProvider is not available. t-one will run on CPU.")

            _report_runtime(model_name, engine, runtime)

        except Exception as e:
            logging.warning(f"Cannot query onnxruntime providers: {e}")
            _report_runtime(model_name, engine, f"unknown providers={providers}")

    else:
        raise ValueError(
            f"Неизвестная модель '{model_name}'. "
            f"Поддерживаемые варианты: 'whisper-base', 'whisper-large-v3-turbo', 't-one'."
        )

    MODEL_CACHE[cache_key] = (engine, model)
    return engine, model




# ==========================
# Транскрибация с выбранной моделью
# ==========================
def transcribe_with_model(audio_path: str, model_name: str, use_gpu: bool = False):
    """
    Транскрибация с использованием выбранной модели.
    :param audio_path: Путь к аудио файлу.
    :param model_name: Имя модели для транскрибации
                       ("whisper-base", "whisper-large-v3-turbo", ...)
    :return: кортеж (engine, text)
    """
    engine, model = get_asr_model(model_name, use_gpu=use_gpu)


    if engine == "whisper":
        # Библиотека openai/whisper
        result = model.transcribe(audio_path, language="ru")
        # result - это dict с ключом "text"
        hypothesis = result.get("text", "").strip()

    elif engine == "faster-whisper":
        # Библиотека faster-whisper
        # language="ru" чтобы не тратить время на автоопределение
        segments, info = model.transcribe(
            audio_path,
            language="ru",
            beam_size=5,
        )
        parts = []
        for seg in segments:
            # seg.text уже строка
            text_part = getattr(seg, "text", "")
            if text_part:
                parts.append(text_part.strip())
        hypothesis = " ".join(parts).strip()
    
    elif engine == "t-one":
        audio = read_audio(audio_path)
        result = model.forward_offline(audio)

        if isinstance(result, list):
            hypothesis = " ".join([getattr(p, "text", str(p)).strip() for p in result]).strip()
        elif isinstance(result, str):
            hypothesis = result.strip()
        elif isinstance(result, dict):
            hypothesis = str(result.get("text", "")).strip()
        else:
            hypothesis = str(result).strip()



    else:
        raise RuntimeError(f"Неизвестный движок ASR: {engine}")

    return engine, hypothesis


# ==========================
# Нормализация текста для честного сравнения WER / CER
# ==========================

import re

def normalize_text_for_metrics(text: str) -> str:
    """
    Нормализация текста для честного сравнения WER / CER
    для всех ASR моделей (Whisper, T-one и др.)
    """
    if text is None:
        return ""

    text = str(text)

    # lower
    text = text.lower()

    # ё -> е
    text = text.replace("ё", "е")

    # убрать всё кроме букв, цифр и пробелов
    text = re.sub(r"[^a-zа-я0-9\s]", " ", text)

    # схлопнуть пробелы
    text = re.sub(r"\s+", " ", text)

    return text.strip()



# ==========================
# Расчет метрик WER и CER
# ==========================
def calculate_metrics(ground_truth: str, hypothesis: str):
    """
    Функция для расчета WER и CER с использованием jiwer.
    :param ground_truth: Эталонный транскрипт из Google Sheets.
    :param hypothesis: Транскрибированный текст, полученный от ASR модели.
    :return: кортеж с WER и CER
    """
    if ground_truth is None:
        ground_truth = ""
    if hypothesis is None:
        hypothesis = ""

    ground_truth = normalize_text_for_metrics(ground_truth)
    hypothesis = normalize_text_for_metrics(hypothesis)


    if not ground_truth and not hypothesis:
        wer = 0.0
        cer = 0.0
    else:
        wer = jiwer.wer(ground_truth, hypothesis)  # Используем jiwer для WER
        cer = jiwer.cer(ground_truth, hypothesis)  # Используем jiwer для CER

    return wer, cer


# ==========================
# Сохранение результатов в БД
# ==========================
def save_asr_experiment(call_id, engine, model_name, hypothesis, wer, cer):
    """
    Сохранение результатов транскрибации в таблицу asr_experiments.
    :param call_id: Идентификатор звонка (ссылается на calls_raw)
    :param engine: Движок ASR (например, "whisper", "faster-whisper")
    :param model_name: Название модели ASR (например, "whisper-base")
    :param hypothesis: Транскрибированный текст
    :param wer: Метрика WER
    :param cer: Метрика CER
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pilot.asr_experiments (
                    call_id,
                    engine,
                    model_name,
                    hypothesis,
                    wer_vs_baseline,
                    cer_vs_baseline,
                    created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (call_id, engine, model_name, hypothesis, wer, cer, datetime.now()),
            )
        conn.commit()
    except Exception as e:
        conn.rollback()
        logging.error(f"Error saving ASR experiment: {e}")
    finally:
        conn.close()


def main():
    # Настройка логирования
    logging.basicConfig(level=logging.INFO)
    logging.info(f"RUNNING SCRIPT: {__file__}")

    # Парсер аргументов командной строки
    parser = ArgumentParser(
        description="Transcribe audio using ASR engine and save results to DB."
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        required=True,
        help="Directory with preprocessed audio files.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print transcription to console instead of saving to DB.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of files to process.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="whisper-base",
        choices=["whisper-base", "whisper-large-v3", "whisper-large-v3-turbo", "faster-whisper", "t-one"],
        help=(
            "Model to use for transcription: "
            "whisper-base, whisper-large-v3, whisper-large-v3-turbo, t-one"
        ),
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU (CUDA) for transcription. If not set, CPU is used.",
    )

    args = parser.parse_args()
    
    # ==========================
    # ВАЖНО: для faster-whisper/ctranslate2 лучше НЕ подмешивать cudnn из nvidia/*
    if args.model != "whisper-large-v3-turbo":
        _ensure_cudnn_in_ld_library_path()

    # Проверка наличия CUDA, если флаг GPU установлен
    import torch
    if args.gpu and not torch.cuda.is_available():
        logging.warning("GPU flag is set, but CUDA is not available. Falling back to CPU.")
        use_gpu = False

    # Логирование переменной окружения LD_LIBRARY_PATH
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))
    logging.info(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH')}")

    use_gpu = bool(args.gpu)
    logging.info(f"GPU mode: {use_gpu}")
    print(f"GPU mode: {use_gpu}")




    # Если указан --limit, ограничиваем количество файлов
    if args.limit is None:
        limit = float("inf")
    else:
        limit = args.limit

    # Получаем все аудио файлы из директории
    audio_dir = Path(args.audio_dir)
    if not audio_dir.exists():
        logging.error(f"Audio directory {audio_dir} not found.")
        return

    file_count = 0
    for audio_file in audio_dir.rglob("*.wav"):
        if file_count >= limit:
            break
        file_count += 1

        logging.info(f"Processing file: {audio_file}")

        # Получаем call_id и эталонный транскрипт из базы данных
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, baseline_transcript
                    FROM pilot.calls_raw
                    WHERE file_path = %s
                    """,
                    (str(audio_file),),
                )
                row = cur.fetchone()
                if row is None:
                    logging.warning(
                        f"File {audio_file} not found in database (pilot.calls_raw)."
                    )
                    continue

                call_id, baseline_transcript = row

                # Транскрибация выбранной моделью
                engine, hypothesis = transcribe_with_model(
                    str(audio_file),
                    args.model,
                    use_gpu=use_gpu,
                )


                if args.info:
                    print("====================================================")
                    print(f"FILE: {audio_file}")
                    print(f"ENGINE: {engine}")
                    print(f"MODEL: {args.model}")
                    print("---- BASELINE (Google Sheets) ----")
                    print(baseline_transcript or "")
                    print("---- HYPOTHESIS (ASR) ------------")
                    print(hypothesis or "")
                    print("====================================================")
                else:
                    # Расчет WER и CER
                    wer, cer = calculate_metrics(
                        baseline_transcript,
                        hypothesis,
                    )

                    # Сохранение результатов в БД
                    save_asr_experiment(
                        call_id=call_id,
                        engine=engine,
                        model_name=args.model,
                        hypothesis=hypothesis,
                        wer=wer,
                        cer=cer,
                    )

        except Exception as e:
            logging.error(f"Error fetching data for {audio_file}: {e}")
        finally:
            conn.close()


if __name__ == "__main__":
    main()