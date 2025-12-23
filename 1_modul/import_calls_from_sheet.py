import os
import re
import logging
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
import gspread
from google.oauth2.service_account import Credentials

import psycopg2

def get_connection():
    # Параметры подключения к базе данных
    conn = psycopg2.connect(
        host="127.0.0.1",  # имя контейнера Postgres
        port=5432,        # порт, на котором работает Postgres
        database="callsense_db",  # имя базы данных
        user="callsense_app",     # пользователь для подключения
        password="973544Aa!"       # пароль для подключения
    )
    return conn



# ==========================
# НАСТРОЙКИ
# ==========================

# Куда скачиваем аудио-файлы локально
AUDIO_SAVE_DIR = "/home/adminprofteh/projects/asr-pipeline/data/audio_incoming"

# Таблица в Postgres
TABLE_NAME = "pilot.calls_raw"  # Используем полное имя с указанием схемы

# Маппинг: колонки в БД → колонки в Google Sheets
SHEET_COLUMNS_MAP: Dict[str, str] = {
    # тех. поля
    "file_name": "Имя файла",
    "file_path_gd": "Ссылка на разговор",
    "baseline_transcript": "Расшифровка записи",

    # эталонные бизнес-метки (из Google Sheets)
    "ref_manager_name": "Имя менеджера",
    "ref_call_duration_sec": "Время звонка",
    "ref_call_result": "Успех сделки",

    "ref_score_greeting": "приветствие_и_представление",
    "ref_score_dialog": "ведение_диалога_уточнения",
    "ref_score_answers": "полнота_ответов",
    "ref_score_time_address": "время_адрес_врач",
    "ref_score_price": "стоимость_услуг",
    "ref_score_info": "информирование_о_услугах",
    "ref_score_offer": "предложение_записи",
    "ref_score_listening": "активное_слушание",

    "ref_refusal_reason": "Причина отказа",
}

# ==========================
# LOGGING + ENV
# ==========================

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

GOOGLE_SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
GOOGLE_SHEET_URL = os.getenv("GOOGLE_SHEET_URL")


# ==========================
# ПОЛЕЗНЫЕ ФУНКЦИИ
# ==========================

def int_or_none(value: Any) -> Optional[int]:
    """
    Безопасно конвертирует значение в int.
    Пустые строки, None и некорректные значения → None.
    """
    if value is None:
        return None

    if isinstance(value, int):
        return value

    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        try:
            return int(stripped)
        except Exception:
            return None

    return None


def ensure_audio_dir() -> None:
    """Создаёт директорию для аудио, если её ещё нет."""
    if not os.path.isdir(AUDIO_SAVE_DIR):
        os.makedirs(AUDIO_SAVE_DIR, exist_ok=True)


def get_gspread_client() -> gspread.Client:
    """Создаёт gspread-клиент по сервисному аккаунту."""
    if not GOOGLE_SERVICE_ACCOUNT_FILE or not os.path.exists(GOOGLE_SERVICE_ACCOUNT_FILE):
        raise RuntimeError(
            f"GOOGLE_SERVICE_ACCOUNT_FILE отсутствует или путь неверный: {GOOGLE_SERVICE_ACCOUNT_FILE}"
        )

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets.readonly",
        "https://www.googleapis.com/auth/drive.readonly",
    ]
    creds = Credentials.from_service_account_file(
        GOOGLE_SERVICE_ACCOUNT_FILE,
        scopes=scopes,
    )
    return gspread.authorize(creds)


def load_sheet_rows() -> List[Dict[str, str]]:
    """Загружает все строки Google Sheets первой страницы."""
    if not GOOGLE_SHEET_URL:
        raise RuntimeError("Переменная окружения GOOGLE_SHEET_URL не задана")

    gc = get_gspread_client()
    sh = gc.open_by_url(GOOGLE_SHEET_URL)
    ws = sh.sheet1

    values = ws.get_all_values()
    if not values:
        logging.warning("Google Sheet пустой или не удалось прочитать данные")
        return []

    headers = values[0]
    rows: List[Dict[str, str]] = []

    for row_values in values[1:]:
        row_dict: Dict[str, str] = {}
        for i in range(len(headers)):
            header_name = headers[i]
            cell_value = row_values[i] if i < len(row_values) else ""
            row_dict[header_name] = cell_value
        rows.append(row_dict)

    logging.info("Загружено строк из Google Sheets: %d", len(rows))
    return rows


def extract_drive_file_id(url: str) -> Optional[str]:
    """Извлекает file_id из ссылки Google Drive."""
    if not url:
        return None

    match = re.search(r"/file/d/([^/]+)/", url)
    if match:
        return match.group(1)

    match = re.search(r"[?&]id=([^&]+)", url)
    if match:
        return match.group(1)

    return None


def download_audio_file(file_url: str, file_name_hint: str) -> Optional[str]:
    """
    Скачивает аудио-файл с Google Drive по прямой ссылке.
    Возвращает путь к локальному файлу или None.
    """
    import requests

    if not file_url:
        return None

    file_id = extract_drive_file_id(file_url)
    if not file_id:
        logging.warning("Не удалось извлечь file_id из URL: %s", file_url)
        return None

    ensure_audio_dir()

    base_name = os.path.splitext(file_name_hint)[0] if file_name_hint else file_id
    dest_path = os.path.join(AUDIO_SAVE_DIR, base_name + ".mp3")

    # Не скачиваем повторно
    if os.path.exists(dest_path):
        logging.info("Файл уже скачан, пропускаю загрузку: %s", dest_path)
        return dest_path

    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"

    try:
        logging.info("Скачиваю аудио: %s", dest_path)
        with requests.get(download_url, stream=True) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(8192):
                    if chunk:
                        f.write(chunk)
        return dest_path

    except Exception as e:
        logging.error("Ошибка скачивания (%s): %s", file_url, e)
        return None


def build_insert_sql() -> str:
    sql = f"""
        INSERT INTO {TABLE_NAME} (
            external_call_id,
            file_name,
            file_path_gd,
            file_path,
            baseline_transcript,
            ref_manager_name,
            ref_call_duration_sec,
            ref_call_result,
            ref_score_greeting,
            ref_score_dialog,
            ref_score_answers,
            ref_score_time_address,
            ref_score_price,
            ref_score_info,
            ref_score_offer,
            ref_score_listening,
            ref_refusal_reason
        )
        VALUES (
            %(external_call_id)s,
            %(file_name)s,
            %(file_path_gd)s,
            %(file_path)s,
            %(baseline_transcript)s,
            %(ref_manager_name)s,
            %(ref_call_duration_sec)s,
            %(ref_call_result)s,
            %(ref_score_greeting)s,
            %(ref_score_dialog)s,
            %(ref_score_answers)s,
            %(ref_score_time_address)s,
            %(ref_score_price)s,
            %(ref_score_info)s,
            %(ref_score_offer)s,
            %(ref_score_listening)s,
            %(ref_refusal_reason)s
        )
        ON CONFLICT (file_name) DO UPDATE SET
            file_path_gd          = EXCLUDED.file_path_gd,
            file_path             = EXCLUDED.file_path,
            baseline_transcript   = EXCLUDED.baseline_transcript,
            ref_manager_name      = EXCLUDED.ref_manager_name,
            ref_call_duration_sec = EXCLUDED.ref_call_duration_sec,
            ref_call_result       = EXCLUDED.ref_call_result,
            ref_score_greeting    = EXCLUDED.ref_score_greeting,
            ref_score_dialog      = EXCLUDED.ref_score_dialog,
            ref_score_answers     = EXCLUDED.ref_score_answers,
            ref_score_time_address = EXCLUDED.ref_score_time_address,
            ref_score_price       = EXCLUDED.ref_score_price,
            ref_score_info        = EXCLUDED.ref_score_info,
            ref_score_offer       = EXCLUDED.ref_score_offer,
            ref_score_listening   = EXCLUDED.ref_score_listening,
            ref_refusal_reason    = EXCLUDED.ref_refusal_reason;
    """
    return sql



def row_to_db_params(row: Dict[str, str], local_audio_path: Optional[str]) -> Dict[str, Any]:
    """Формирование строки для БД из одной строки Google Sheets."""
    params: Dict[str, Any] = {}

    # external_call_id = file_name (текущий выбранный вариант)
    file_name_value = row.get("Имя файла", "")
    if file_name_value is None:
        file_name_value = ""
    file_name_value = file_name_value.strip()

    params["external_call_id"] = file_name_value

    # обойдём все поля, которые берём из Google Sheets по маппингу
    for db_col, sheet_col in SHEET_COLUMNS_MAP.items():
        raw_value: Any = row.get(sheet_col, "")

        # приведение типов для числовых полей
        if db_col == "ref_call_duration_sec":
            # "Время звонка" → int или None
            params[db_col] = int_or_none(raw_value)

        elif db_col.startswith("ref_score_"):
            # все скоринговые поля → int или None
            params[db_col] = int_or_none(raw_value)

        else:
            # текстовые поля
            if raw_value is None:
                raw_value = ""
            if isinstance(raw_value, str):
                raw_value = raw_value.strip()
            params[db_col] = raw_value

    # file_name у нас уже есть отдельно, но он также находится в SHEET_COLUMNS_MAP,
    # поэтому убедимся, что он точно не пустой.
    if not params.get("file_name"):
        params["file_name"] = file_name_value

    # file_path = локальный путь
    params["file_path"] = local_audio_path

    return params


def process_sheet_to_db() -> None:
    """Основной процесс."""
    rows = load_sheet_rows()
    if not rows:
        logging.warning("Нет строк для обработки")
        return

    insert_sql = build_insert_sql()

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            batch_params: List[Dict[str, Any]] = []

            for idx, row in enumerate(rows, start=1):
                file_name = row.get("Имя файла", "")
                if file_name is None:
                    file_name = ""
                file_name = file_name.strip()

                file_url = row.get("Ссылка на разговор", "")
                if file_url is None:
                    file_url = ""
                file_url = file_url.strip()

                if not file_name:
                    logging.warning("Строка %d: пустое 'Имя файла', пропускаю", idx)
                    continue

                # Скачиваем аудио → получаем локальный путь
                local_path = download_audio_file(file_url, file_name)

                params = row_to_db_params(row, local_path)
                batch_params.append(params)

                if idx % 50 == 0:
                    logging.info("Обработано строк: %d", idx)

            if not batch_params:
                logging.warning("Нет валидных строк для вставки")
                return

            logging.info("Вставляю/обновляю %d строк в %s", len(batch_params), TABLE_NAME)
            cur.executemany(insert_sql, batch_params)

        conn.commit()
        logging.info("Готово! Все строки вставлены/обновлены.")

    except Exception as e:
        logging.error("Ошибка при работе с БД: %s", e)
        conn.rollback()
        raise

    finally:
        conn.close()


def main() -> None:
    process_sheet_to_db()


if __name__ == "__main__":
    main()



#+++++++++++++===================================================================================