from __future__ import annotations

import argparse
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, UnidentifiedImageError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)


# ============================================================
# Deepfake Detector Telegram Bot (Trial-Ready Version)
# ------------------------------------------------------------
# Features:
# - English / Russian interface
# - language buttons + /ru + /en commands
# - 3 free checks per user
# - SQLite storage
# - anti-spam cooldown
# - image validation by actual content
# - rotating logs
# - built-in tests: python deepfake_detector.py --test
#
# IMPORTANT:
# This is an MVP screener, not forensic proof.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "bot_users.sqlite3"
LOG_PATH = BASE_DIR / "bot.log"
TOKEN_ENV_NAME = "TELEGRAM_BOT_TOKEN"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE_MB = 10
FREE_CHECKS_LIMIT = 3
REQUEST_COOLDOWN_SECONDS = 3

LANG_EN = "en"
LANG_RU = "ru"
SUPPORTED_LANGS = {LANG_EN, LANG_RU}


# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------
logger = logging.getLogger("deepfake_bot")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    file_handler = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False


TEXTS = {
    "start_title": {
        LANG_EN: "Welcome to Deepfake Detector Bot.",
        LANG_RU: "Добро пожаловать в бот Deepfake Detector.",
    },
    "start_body": {
        LANG_EN: (
            "Send a photo or image file and I will run a first-pass deepfake screening.\n\n"
            f"Free checks: {FREE_CHECKS_LIMIT}\n"
            "Choose your language below."
        ),
        LANG_RU: (
            "Отправьте фото или файл изображения, и я выполню предварительную проверку на дипфейк.\n\n"
            f"Бесплатных проверок: {FREE_CHECKS_LIMIT}\n"
            "Выберите язык ниже."
        ),
    },
    "language_changed": {
        LANG_EN: "Language switched to English.",
        LANG_RU: "Язык переключен на русский.",
    },
    "help": {
        LANG_EN: (
            "How to use the bot:\n"
            "1. Choose a language.\n"
            "2. Send a photo or image file.\n"
            "3. Receive a risk assessment.\n\n"
            f"Free checks: {FREE_CHECKS_LIMIT}\n"
            f"Cooldown between requests: {REQUEST_COOLDOWN_SECONDS} seconds."
        ),
        LANG_RU: (
            "Как пользоваться ботом:\n"
            "1. Выберите язык.\n"
            "2. Отправьте фото или файл изображения.\n"
            "3. Получите оценку риска.\n\n"
            f"Бесплатных проверок: {FREE_CHECKS_LIMIT}\n"
            f"Пауза между запросами: {REQUEST_COOLDOWN_SECONDS} сек."
        ),
    },
    "status": {
        LANG_EN: "Language: {lang_name}\nFree checks left: {left}",
        LANG_RU: "Язык: {lang_name}\nОсталось бесплатных проверок: {left}",
    },
    "free_checks_left": {
        LANG_EN: "Free checks left: {left}",
        LANG_RU: "Осталось бесплатных проверок: {left}",
    },
    "limit_reached": {
        LANG_EN: (
            "Your 3 free checks have been used.\n\n"
            "You can replace this text later with subscription or payment instructions."
        ),
        LANG_RU: (
            "Ваши 3 бесплатные проверки использованы.\n\n"
            "Позже сюда можно добавить подписку или инструкции по оплате."
        ),
    },
    "cooldown": {
        LANG_EN: "Please wait {seconds} more second(s) before sending another file.",
        LANG_RU: "Пожалуйста, подождите ещё {seconds} сек. перед следующим файлом.",
    },
    "send_image": {
        LANG_EN: "Send an image to begin analysis.",
        LANG_RU: "Отправьте изображение для анализа.",
    },
    "unsupported_type": {
        LANG_EN: "Unsupported file type. Please send JPG, JPEG, PNG, WEBP, or BMP.",
        LANG_RU: "Неподдерживаемый тип файла. Отправьте JPG, JPEG, PNG, WEBP или BMP.",
    },
    "invalid_image": {
        LANG_EN: "The file could not be recognized as a valid image.",
        LANG_RU: "Файл не удалось распознать как корректное изображение.",
    },
    "send_photo_or_file": {
        LANG_EN: "Please send a photo or an image file.",
        LANG_RU: "Пожалуйста, отправьте фотографию или файл изображения.",
    },
    "file_too_large": {
        LANG_EN: f"The file is too large. Please send an image smaller than {MAX_FILE_SIZE_MB} MB.",
        LANG_RU: f"Файл слишком большой. Отправьте изображение меньше {MAX_FILE_SIZE_MB} МБ.",
    },
    "analysis_failed": {
        LANG_EN: "Analysis failed. Please try again later.",
        LANG_RU: "Ошибка анализа. Пожалуйста, попробуйте позже.",
    },
    "unknown_text": {
        LANG_EN: "Please send a photo or image file. Use /help for instructions.",
        LANG_RU: "Пожалуйста, отправьте фото или файл изображения. Команда /help покажет подсказку.",
    },
    "result_title": {
        LANG_EN: "Deepfake screening result",
        LANG_RU: "Результат проверки изображения",
    },
    "verdict": {LANG_EN: "Verdict", LANG_RU: "Вердикт"},
    "risk_level": {LANG_EN: "Risk level", LANG_RU: "Уровень риска"},
    "suspicion_score": {LANG_EN: "Suspicion score", LANG_RU: "Индекс подозрения"},
    "resolution": {LANG_EN: "Resolution", LANG_RU: "Разрешение"},
    "face_detected": {LANG_EN: "Face detected", LANG_RU: "Лицо обнаружено"},
    "metadata_found": {LANG_EN: "Metadata found", LANG_RU: "Метаданные"},
    "software_tag": {LANG_EN: "Software tag", LANG_RU: "Software tag"},
    "key_reasons": {LANG_EN: "Key reasons", LANG_RU: "Основные причины"},
    "recommendation": {
        LANG_EN: (
            "Recommended next step: treat this only as a first-pass screening. "
            "If the file matters legally or reputationally, preserve the original and escalate to expert review."
        ),
        LANG_RU: (
            "Рекомендация: воспринимайте это только как предварительный анализ. "
            "Если файл важен юридически или репутационно, сохраните оригинал и передайте его эксперту."
        ),
    },
    "yes": {LANG_EN: "Yes", LANG_RU: "Да"},
    "no": {LANG_EN: "No", LANG_RU: "Нет"},
    "not_found": {LANG_EN: "Not found", LANG_RU: "Не найдено"},
    "english_button": {LANG_EN: "English", LANG_RU: "English"},
    "russian_button": {LANG_EN: "Русский", LANG_RU: "Русский"},
    "verdict_likely_real": {LANG_EN: "LIKELY REAL", LANG_RU: "ВЕРОЯТНО ПОДЛИННОЕ"},
    "verdict_suspicious": {LANG_EN: "SUSPICIOUS", LANG_RU: "ПОДОЗРИТЕЛЬНО"},
    "verdict_high_suspicion": {LANG_EN: "HIGH SUSPICION", LANG_RU: "ВЫСОКАЯ ПОДОЗРИТЕЛЬНОСТЬ"},
}


def tr(key: str, lang: str, **kwargs: Any) -> str:
    chosen_lang = lang if lang in SUPPORTED_LANGS else LANG_EN
    text = TEXTS[key][chosen_lang]
    return text.format(**kwargs) if kwargs else text


@dataclass
class AnalysisResult:
    file_path: str
    width: int
    height: int
    metadata_found: bool
    software_tag: str | None
    face_detected: bool
    blur_score: float
    edge_density: float
    jpeg_blockiness: float
    noise_score: float
    suspicion_score: int
    verdict: str
    reasons: list[str]


class SimpleDeepfakeDetector:
    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("Could not load Haar cascade for face detection.")

    def analyze_image(self, file_path: str | os.PathLike[str]) -> AnalysisResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {path.suffix}")

        try:
            with Image.open(path) as pil_img:
                pil_img.verify()
            with Image.open(path) as pil_img:
                metadata = self._extract_metadata(pil_img)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid image content") from exc

        software_tag = self._extract_software_tag(metadata)
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError("OpenCV could not read the image.")

        height, width = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        face_detected = self._detect_face(gray)
        blur_score = self._variance_of_laplacian(gray)
        edge_density = self._edge_density(gray)
        jpeg_blockiness = self._jpeg_blockiness(gray)
        noise_score = self._noise_estimate(gray)

        suspicion_score, reasons = self._build_score(
            metadata_found=bool(metadata),
            software_tag=software_tag,
            face_detected=face_detected,
            blur_score=blur_score,
            edge_density=edge_density,
            jpeg_blockiness=jpeg_blockiness,
            noise_score=noise_score,
        )
        verdict = self._verdict_from_score(suspicion_score)

        return AnalysisResult(
            file_path=str(path.name),
            width=width,
            height=height,
            metadata_found=bool(metadata),
            software_tag=software_tag,
            face_detected=face_detected,
            blur_score=round(blur_score, 2),
            edge_density=round(edge_density, 4),
            jpeg_blockiness=round(jpeg_blockiness, 4),
            noise_score=round(noise_score, 4),
            suspicion_score=suspicion_score,
            verdict=verdict,
            reasons=reasons,
        )

    def _extract_metadata(self, pil_img: Image.Image) -> dict[str, Any]:
        raw_exif = pil_img.getexif()
        if not raw_exif:
            return {}
        exif_data: dict[str, Any] = {}
        for tag_id, value in raw_exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            exif_data[tag_name] = value
        return exif_data

    def _extract_software_tag(self, metadata: dict[str, Any]) -> str | None:
        for key in ("Software", "ProcessingSoftware", "HostComputer"):
            value = metadata.get(key)
            if value:
                return str(value)
        return None

    def _detect_face(self, gray: np.ndarray) -> bool:
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return len(faces) > 0

    def _variance_of_laplacian(self, gray: np.ndarray) -> float:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _edge_density(self, gray: np.ndarray) -> float:
        edges = cv2.Canny(gray, 100, 200)
        return float(np.count_nonzero(edges) / edges.size)

    def _jpeg_blockiness(self, gray: np.ndarray) -> float:
        h, w = gray.shape
        if h < 16 or w < 16:
            return 0.0
        vertical_scores: list[float] = []
        for x in range(8, w - 1, 8):
            diff = np.abs(gray[:, x].astype(np.int16) - gray[:, x - 1].astype(np.int16))
            vertical_scores.append(float(np.mean(diff)))
        horizontal_scores: list[float] = []
        for y in range(8, h - 1, 8):
            diff = np.abs(gray[y, :].astype(np.int16) - gray[y - 1, :].astype(np.int16))
            horizontal_scores.append(float(np.mean(diff)))
        if not vertical_scores and not horizontal_scores:
            return 0.0
        return float(np.mean(vertical_scores + horizontal_scores) / 255.0)

    def _noise_estimate(self, gray: np.ndarray) -> float:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        residual = cv2.absdiff(gray, blurred)
        return float(np.mean(residual) / 255.0)

    def _build_score(
        self,
        *,
        metadata_found: bool,
        software_tag: str | None,
        face_detected: bool,
        blur_score: float,
        edge_density: float,
        jpeg_blockiness: float,
        noise_score: float,
    ) -> tuple[int, list[str]]:
        score = 0
        reasons: list[str] = []

        if not metadata_found:
            score += 10
            reasons.append("No EXIF metadata found")

        if software_tag:
            lowered = software_tag.lower()
            suspicious_markers = [
                "photoshop",
                "faceapp",
                "midjourney",
                "stable diffusion",
                "comfyui",
                "gimp",
                "canva",
                "remini",
            ]
            if any(marker in lowered for marker in suspicious_markers):
                score += 20
                reasons.append(f"Editing/generation software tag found: {software_tag}")

        if face_detected:
            reasons.append("Face detected: deeper face-specific analysis is relevant")
        else:
            reasons.append("No face detected: results are more limited")

        if blur_score < 60:
            score += 20
            reasons.append("Image appears unusually blurred or over-smoothed")
        elif blur_score < 110:
            score += 10
            reasons.append("Image has moderate blur / smoothing")

        if edge_density < 0.04:
            score += 15
            reasons.append("Low edge density may indicate smoothing or heavy processing")

        if jpeg_blockiness > 0.11:
            score += 15
            reasons.append("Noticeable compression/block artifacts detected")
        elif jpeg_blockiness > 0.08:
            score += 8
            reasons.append("Moderate compression artifacts detected")

        if noise_score < 0.015:
            score += 15
            reasons.append("Very low natural noise may indicate synthetic or heavily processed content")
        elif noise_score < 0.025:
            score += 8
            reasons.append("Lower-than-expected image noise detected")

        return min(score, 100), reasons

    def _verdict_from_score(self, score: int) -> str:
        if score >= 60:
            return "high suspicion"
        if score >= 30:
            return "suspicious"
        return "likely real"


DETECTOR = SimpleDeepfakeDetector()
DB_LOCK = asyncio.Lock()
TEST_DB_PATH = BASE_DIR / "bot_users_test.sqlite3"


def translate_reason(reason: str, lang: str) -> str:
    if lang != LANG_RU:
        return reason

    translations = {
        "No EXIF metadata found": "EXIF-метаданные не найдены",
        "Face detected: deeper face-specific analysis is relevant": "Лицо обнаружено: применён анализ, связанный с лицом",
        "No face detected: results are more limited": "Лицо не обнаружено: результаты анализа более ограничены",
        "Image appears unusually blurred or over-smoothed": "Изображение выглядит слишком размытым или чрезмерно сглаженным",
        "Image has moderate blur / smoothing": "На изображении обнаружено умеренное размытие или сглаживание",
        "Low edge density may indicate smoothing or heavy processing": "Низкая плотность контуров может указывать на сглаживание или сильную обработку",
        "Noticeable compression/block artifacts detected": "Обнаружены заметные артефакты сжатия или блочности",
        "Moderate compression artifacts detected": "Обнаружены умеренные артефакты сжатия",
        "Very low natural noise may indicate synthetic or heavily processed content": "Очень низкий естественный шум может указывать на синтетическое или сильно обработанное изображение",
        "Lower-than-expected image noise detected": "Обнаружен более низкий, чем ожидалось, уровень естественного шума",
    }
    if reason.startswith("Editing/generation software tag found: "):
        value = reason.replace("Editing/generation software tag found: ", "", 1)
        return f"Найден тег ПО для редактирования или генерации: {value}"
    return translations.get(reason, reason)


def risk_label(verdict: str, lang: str) -> str:
    if lang == LANG_RU:
        return {
            "likely real": "Низкий",
            "suspicious": "Средний",
            "high suspicion": "Высокий",
        }.get(verdict, "Неизвестно")
    return {
        "likely real": "Low",
        "suspicious": "Medium",
        "high suspicion": "High",
    }.get(verdict, "Unknown")


def translate_verdict(verdict: str, lang: str) -> str:
    mapping = {
        "likely real": "verdict_likely_real",
        "suspicious": "verdict_suspicious",
        "high suspicion": "verdict_high_suspicion",
    }
    key = mapping.get(verdict, "verdict_suspicious")
    return tr(key, lang)


def get_db_connection(path: Path | None = None) -> sqlite3.Connection:
    db_path = path or DB_PATH
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def open_db(path: Path | None = None):
    conn = get_db_connection(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with open_db(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                lang TEXT NOT NULL DEFAULT 'en',
                free_checks_used INTEGER NOT NULL DEFAULT 0 CHECK (free_checks_used >= 0),
                last_request_at REAL NOT NULL DEFAULT 0
            )
            """
        )


async def ensure_user_exists(user_id: int, path: Path | None = None) -> None:
    async with DB_LOCK:
        with open_db(path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, lang, free_checks_used, last_request_at) VALUES (?, ?, 0, 0)",
                (user_id, LANG_EN),
            )


async def get_user_lang(user_id: int, path: Path | None = None) -> str:
    await ensure_user_exists(user_id, path)
    async with DB_LOCK:
        with open_db(path) as conn:
            row = conn.execute("SELECT lang FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                return LANG_EN
            lang = row["lang"]
            return lang if lang in SUPPORTED_LANGS else LANG_EN


async def set_user_lang(user_id: int, lang: str, path: Path | None = None) -> None:
    chosen_lang = lang if lang in SUPPORTED_LANGS else LANG_EN
    await ensure_user_exists(user_id, path)
    async with DB_LOCK:
        with open_db(path) as conn:
            conn.execute("UPDATE users SET lang = ? WHERE user_id = ?", (chosen_lang, user_id))


async def get_free_checks_left(user_id: int, path: Path | None = None) -> int:
    await ensure_user_exists(user_id, path)
    async with DB_LOCK:
        with open_db(path) as conn:
            row = conn.execute("SELECT free_checks_used FROM users WHERE user_id = ?", (user_id,)).fetchone()
            used = int(row["free_checks_used"]) if row is not None else 0
            return max(0, FREE_CHECKS_LIMIT - used)


async def check_and_mark_request_time(user_id: int, path: Path | None = None) -> tuple[bool, int]:
    await ensure_user_exists(user_id, path)
    now = time.time()
    async with DB_LOCK:
        with open_db(path) as conn:
            row = conn.execute("SELECT last_request_at FROM users WHERE user_id = ?", (user_id,)).fetchone()
            last_request_at = float(row["last_request_at"]) if row is not None else 0.0
            elapsed = now - last_request_at
            if elapsed < REQUEST_COOLDOWN_SECONDS:
                wait_seconds = max(1, int(round(REQUEST_COOLDOWN_SECONDS - elapsed)))
                return False, wait_seconds
            conn.execute("UPDATE users SET last_request_at = ? WHERE user_id = ?", (now, user_id))
            return True, 0


async def reserve_free_check(user_id: int, path: Path | None = None) -> tuple[bool, int]:
    await ensure_user_exists(user_id, path)
    async with DB_LOCK:
        with open_db(path) as conn:
            row = conn.execute("SELECT free_checks_used FROM users WHERE user_id = ?", (user_id,)).fetchone()
            used = int(row["free_checks_used"]) if row is not None else 0
            if used >= FREE_CHECKS_LIMIT:
                return False, 0
            used += 1
            conn.execute("UPDATE users SET free_checks_used = ? WHERE user_id = ?", (used, user_id))
            return True, max(0, FREE_CHECKS_LIMIT - used)


async def refund_free_check(user_id: int, path: Path | None = None) -> int:
    await ensure_user_exists(user_id, path)
    async with DB_LOCK:
        with open_db(path) as conn:
            row = conn.execute("SELECT free_checks_used FROM users WHERE user_id = ?", (user_id,)).fetchone()
            used = int(row["free_checks_used"]) if row is not None else 0
            used = max(0, used - 1)
            conn.execute("UPDATE users SET free_checks_used = ? WHERE user_id = ?", (used, user_id))
            return max(0, FREE_CHECKS_LIMIT - used)


async def get_user_status(user_id: int, path: Path | None = None) -> tuple[str, int]:
    lang = await get_user_lang(user_id, path)
    left = await get_free_checks_left(user_id, path)
    return lang, left


def language_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[
            InlineKeyboardButton(TEXTS["english_button"][LANG_EN], callback_data="set_lang_en"),
            InlineKeyboardButton(TEXTS["russian_button"][LANG_RU], callback_data="set_lang_ru"),
        ]]
    )


def format_result_message(result: AnalysisResult, lang: str) -> str:
    reasons_text = "\n".join(f"• {translate_reason(reason, lang)}" for reason in result.reasons[:4])
    software_line = result.software_tag if result.software_tag else tr("not_found", lang)
    return (
        f"{tr('result_title', lang)}\n\n"
        f"{tr('verdict', lang)}: {translate_verdict(result.verdict, lang)}\n"
        f"{tr('risk_level', lang)}: {risk_label(result.verdict, lang)}\n"
        f"{tr('suspicion_score', lang)}: {result.suspicion_score}/100\n"
        f"{tr('resolution', lang)}: {result.width}x{result.height}\n"
        f"{tr('face_detected', lang)}: {tr('yes', lang) if result.face_detected else tr('no', lang)}\n"
        f"{tr('metadata_found', lang)}: {tr('yes', lang) if result.metadata_found else tr('no', lang)}\n"
        f"{tr('software_tag', lang)}: {software_line}\n\n"
        f"{tr('key_reasons', lang)}:\n{reasons_text}\n\n"
        f"{tr('recommendation', lang)}"
    )


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    user_id = update.effective_user.id
    lang, left = await get_user_status(user_id)
    await update.message.reply_text(
        f"{tr('start_title', lang)}\n\n{tr('start_body', lang)}\n\n{tr('free_checks_left', lang, left=left)}",
        reply_markup=language_keyboard(),
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    user_id = update.effective_user.id
    lang, left = await get_user_status(user_id)
    await update.message.reply_text(f"{tr('help', lang)}\n\n{tr('free_checks_left', lang, left=left)}")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    user_id = update.effective_user.id
    lang, left = await get_user_status(user_id)
    language_name = "Русский" if lang == LANG_RU else "English"
    await update.message.reply_text(tr("status", lang, lang_name=language_name, left=left))


async def language_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or update.effective_user is None:
        return

    user_id = update.effective_user.id
    lang = LANG_RU if query.data == "set_lang_ru" else LANG_EN
    await set_user_lang(user_id, lang)
    left = await get_free_checks_left(user_id)

    await query.answer()
    if query.message is not None:
        await query.message.reply_text(
            f"{tr('language_changed', lang)}\n{tr('free_checks_left', lang, left=left)}\n{tr('send_image', lang)}"
        )


async def set_ru_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    user_id = update.effective_user.id
    await set_user_lang(user_id, LANG_RU)
    left = await get_free_checks_left(user_id)
    await update.message.reply_text(f"{tr('language_changed', LANG_RU)}\n{tr('free_checks_left', LANG_RU, left=left)}")


async def set_en_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    user_id = update.effective_user.id
    await set_user_lang(user_id, LANG_EN)
    left = await get_free_checks_left(user_id)
    await update.message.reply_text(f"{tr('language_changed', LANG_EN)}\n{tr('free_checks_left', LANG_EN, left=left)}")


async def analyze_telegram_file(update: Update, context: ContextTypes.DEFAULT_TYPE, *, is_photo: bool) -> None:
    message = update.message
    if message is None or update.effective_user is None:
        return

    user_id = update.effective_user.id
    lang = await get_user_lang(user_id)

    allowed_now, wait_seconds = await check_and_mark_request_time(user_id)
    if not allowed_now:
        await message.reply_text(tr("cooldown", lang, seconds=wait_seconds))
        return

    reserved, left_after_reservation = await reserve_free_check(user_id)
    if not reserved:
        await message.reply_text(tr("limit_reached", lang))
        return

    await context.bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)

    telegram_file = None
    original_name = "telegram_image.jpg"
    size_bytes = None
    delivered = False

    if is_photo and message.photo:
        photo = message.photo[-1]
        telegram_file = await photo.get_file()
        size_bytes = photo.file_size
        original_name = f"telegram_photo_{photo.file_unique_id}.jpg"
    elif message.document:
        document = message.document
        original_name = document.file_name or "telegram_upload"
        size_bytes = document.file_size
        if Path(original_name).suffix.lower() not in IMAGE_EXTENSIONS:
            await refund_free_check(user_id)
            await message.reply_text(tr("unsupported_type", lang))
            return
        telegram_file = await document.get_file()
    else:
        await refund_free_check(user_id)
        await message.reply_text(tr("send_photo_or_file", lang))
        return

    if size_bytes and size_bytes > MAX_FILE_SIZE_MB * 1024 * 1024:
        await refund_free_check(user_id)
        await message.reply_text(tr("file_too_large", lang))
        return

    suffix = Path(original_name).suffix.lower() or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_path = temp_file.name

    try:
        await telegram_file.download_to_drive(custom_path=temp_path)
        try:
            result = DETECTOR.analyze_image(temp_path)
        except ValueError as exc:
            if str(exc) == "Invalid image content":
                await refund_free_check(user_id)
                await message.reply_text(tr("invalid_image", lang))
                return
            raise

        result.file_path = original_name
        reply = (
            format_result_message(result, lang)
            + "\n\n"
            + tr("free_checks_left", lang, left=left_after_reservation)
        )
        await message.reply_text(reply)
        delivered = True
        logger.info(
            "Analysis completed | user_id=%s | file=%s | verdict=%s | score=%s",
            user_id,
            original_name,
            result.verdict,
            result.suspicion_score,
        )
    except Exception:
        if not delivered:
            await refund_free_check(user_id)
        logger.exception("Analysis failed | user_id=%s | file=%s", user_id, original_name)
        await message.reply_text(tr("analysis_failed", lang))
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            logger.warning("Temporary file could not be removed: %s", temp_path)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await analyze_telegram_file(update, context, is_photo=True)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await analyze_telegram_file(update, context, is_photo=False)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.message is None:
        return
    lang = await get_user_lang(update.effective_user.id)
    await update.message.reply_text(tr("unknown_text", lang), reply_markup=language_keyboard())


async def application_error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception("Unhandled application error", exc_info=context.error)
    try:
        telegram_update = update if isinstance(update, Update) else None
        if telegram_update is not None and telegram_update.effective_message is not None and telegram_update.effective_user is not None:
            lang = await get_user_lang(telegram_update.effective_user.id)
            await telegram_update.effective_message.reply_text(tr("analysis_failed", lang))
    except Exception:
        logger.exception("Failed to send fallback error message")


class BotStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        if TEST_DB_PATH.exists():
            TEST_DB_PATH.unlink()
        init_db(TEST_DB_PATH)

    async def asyncTearDown(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(TEST_DB_PATH) + suffix)
            if path.exists():
                path.unlink()

    async def test_user_lang_roundtrip(self) -> None:
        await set_user_lang(1001, LANG_RU, TEST_DB_PATH)
        lang = await get_user_lang(1001, TEST_DB_PATH)
        self.assertEqual(lang, LANG_RU)

    async def test_reserve_and_refund(self) -> None:
        ok, left = await reserve_free_check(1002, TEST_DB_PATH)
        self.assertTrue(ok)
        self.assertEqual(left, FREE_CHECKS_LIMIT - 1)
        left_after_refund = await refund_free_check(1002, TEST_DB_PATH)
        self.assertEqual(left_after_refund, FREE_CHECKS_LIMIT)

    async def test_limit_enforced(self) -> None:
        for _ in range(FREE_CHECKS_LIMIT):
            ok, _ = await reserve_free_check(1003, TEST_DB_PATH)
            self.assertTrue(ok)
        ok, left = await reserve_free_check(1003, TEST_DB_PATH)
        self.assertFalse(ok)
        self.assertEqual(left, 0)

    async def test_cooldown_enforced(self) -> None:
        allowed, wait = await check_and_mark_request_time(1004, TEST_DB_PATH)
        self.assertTrue(allowed)
        self.assertEqual(wait, 0)
        allowed_again, wait_again = await check_and_mark_request_time(1004, TEST_DB_PATH)
        self.assertFalse(allowed_again)
        self.assertGreaterEqual(wait_again, 1)

    async def test_get_user_status_uses_test_db(self) -> None:
        await set_user_lang(1005, LANG_RU, TEST_DB_PATH)
        for _ in range(2):
            ok, _ = await reserve_free_check(1005, TEST_DB_PATH)
            self.assertTrue(ok)
        lang, left = await get_user_status(1005, TEST_DB_PATH)
        self.assertEqual(lang, LANG_RU)
        self.assertEqual(left, FREE_CHECKS_LIMIT - 2)


class FormattingTests(unittest.TestCase):
    def test_translate_verdict_ru(self) -> None:
        self.assertEqual(translate_verdict("high suspicion", LANG_RU), "ВЫСОКАЯ ПОДОЗРИТЕЛЬНОСТЬ")

    def test_translate_reason_ru(self) -> None:
        self.assertEqual(translate_reason("No EXIF metadata found", LANG_RU), "EXIF-метаданные не найдены")

    def test_format_result_message_ru(self) -> None:
        result = AnalysisResult(
            file_path="sample.jpg",
            width=800,
            height=600,
            metadata_found=False,
            software_tag=None,
            face_detected=True,
            blur_score=45.1,
            edge_density=0.032,
            jpeg_blockiness=0.12,
            noise_score=0.01,
            suspicion_score=71,
            verdict="high suspicion",
            reasons=["No EXIF metadata found", "Image appears unusually blurred or over-smoothed"],
        )
        message = format_result_message(result, LANG_RU)
        self.assertIn("Результат проверки изображения", message)
        self.assertIn("ВЫСОКАЯ ПОДОЗРИТЕЛЬНОСТЬ", message)
        self.assertIn("EXIF-метаданные не найдены", message)


class DetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.detector = SimpleDeepfakeDetector()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_invalid_image_content_raises(self) -> None:
        fake_image = self.temp_path / "fake.jpg"
        fake_image.write_text("not really an image", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.detector.analyze_image(fake_image)
        self.assertEqual(str(ctx.exception), "Invalid image content")


def build_application(token: str) -> Application:
    application = Application.builder().token(token).concurrent_updates(False).build()
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("ru", set_ru_command))
    application.add_handler(CommandHandler("en", set_en_command))
    application.add_handler(CallbackQueryHandler(language_callback, pattern=r"^set_lang_(en|ru)$"))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.Document.IMAGE, handle_document))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_error_handler(application_error_handler)
    return application


def get_bot_token() -> str:
    token = os.getenv(TOKEN_ENV_NAME, "").strip()
    if not token:
        raise RuntimeError(f"Telegram bot token not found. Set the {TOKEN_ENV_NAME} environment variable first.")
    return token


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deepfake Detector Telegram Bot")
    parser.add_argument("--test", action="store_true", help="Run built-in tests and exit")
    return parser


def run_tests() -> int:
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(BotStorageTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(FormattingTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(DetectorTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.test:
        return run_tests()

    init_db()
    token = get_bot_token()
    application = build_application(token)
    logger.info("Telegram bot is running...")
    application.run_polling()
    return 0


if __name__ == "__main__":
    main()
