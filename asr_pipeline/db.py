# -*- coding: utf-8 -*-
"""
Простой модуль для подключения к Postgres.

Используется во всех скриптах как:
    from asr_pipeline.db import get_connection
"""

import os
from typing import Optional

from dotenv import load_dotenv
import psycopg


def _load_env() -> None:
    """
    Загружаем .env (сначала из ./secrets/.env, если есть; иначе из ./ .env; иначе стандартный load_dotenv()).
    """
    from pathlib import Path

    base_dir = Path(__file__).resolve().parents[1]  # корень проекта asr-pipeline
    secrets_env = base_dir / "secrets" / ".env"
    root_env = base_dir / ".env"

    if secrets_env.exists():
        load_dotenv(secrets_env)
    elif root_env.exists():
        load_dotenv(root_env)
    else:
        load_dotenv()


def get_connection() -> psycopg.Connection:
    """
    Возвращает подключение к Postgres.

    Приоритет:
      1) DB_DSN
      2) DB_* или PG* переменные окружения.
    """
    _load_env()

    dsn: Optional[str] = os.getenv("DB_DSN")
    if dsn:
        return psycopg.connect(dsn)

    # читаем сначала DB_*, если их нет — используем PG*
    db_name = os.getenv("DB_NAME") or os.getenv("PGDATABASE") or "postgres"
    db_user = os.getenv("DB_USER") or os.getenv("PGUSER") or "postgres"
    db_password = os.getenv("DB_PASSWORD") or os.getenv("PGPASSWORD") or ""
    db_host = os.getenv("DB_HOST") or os.getenv("PGHOST") or "localhost"
    db_port = os.getenv("DB_PORT") or os.getenv("PGPORT") or "5432"

    conn = psycopg.connect(
        dbname=db_name,
        user=db_user,
        password=db_password,
        host=db_host,
        port=db_port,
    )
    return conn
