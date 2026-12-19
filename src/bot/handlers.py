import asyncio
import html
import uuid
from collections import OrderedDict
from pathlib import Path

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, FSInputFile, InputMediaPhoto, Message

from src.bot.keyboards import (
    RANDOM_BUTTON_TEXT,
    build_main_reply_keyboard,
    build_photo_action_keyboard,
    build_random_keyboard,
    build_result_keyboard,
)
from src.config import BASE_DIR, settings
from src.ml.search import MemeSearchEngine, SearchResult
from src.storage.db import MemeRecord


router = Router()

# Bounded in-memory caches so pagination and photo actions stay lightweight
_MAX_SESSIONS = 500
_SEARCH_SESSIONS: OrderedDict[str, dict] = OrderedDict()
_PENDING_UPLOADS: OrderedDict[str, dict] = OrderedDict()


def _save_session(query: str, results: list[SearchResult]) -> str:
    sid = uuid.uuid4().hex[:8]
    _SEARCH_SESSIONS[sid] = {"query": query, "results": results}
    if len(_SEARCH_SESSIONS) > _MAX_SESSIONS:
        _SEARCH_SESSIONS.popitem(last=False)
    return sid


def _save_upload(path: Path, file_id: str, user_id: int) -> str:
    key = uuid.uuid4().hex[:8]
    _PENDING_UPLOADS[key] = {"path": path, "file_id": file_id, "user_id": user_id}
    if len(_PENDING_UPLOADS) > _MAX_SESSIONS:
        _PENDING_UPLOADS.popitem(last=False)
    return key


def _format_caption(query: str, item: SearchResult) -> str:
    ocr_preview = (item.meme.ocr_text[:140] + "…") if len(item.meme.ocr_text) > 140 else item.meme.ocr_text
    lines = [f"<b>Запрос:</b> {html.escape(query)}"]
    if ocr_preview:
        lines.append(f"<b>OCR:</b> <i>{html.escape(ocr_preview)}</i>")
    return "\n".join(lines)


def _media_source(meme: MemeRecord) -> str | FSInputFile:
    if meme.telegram_file_id:
        return meme.telegram_file_id
    return FSInputFile(meme.resolved_path(BASE_DIR))


def _format_random_caption(meme: MemeRecord) -> str:
    ocr_preview = (meme.ocr_text[:160] + "…") if len(meme.ocr_text) > 160 else meme.ocr_text
    lines = [f"<b>🎲 Случайный мем #{meme.id}</b>"]
    if ocr_preview:
        lines.append(f"<b>OCR:</b> <i>{html.escape(ocr_preview)}</i>")
    return "\n".join(lines)


async def _send_search_carousel(
    message: Message,
    engine: MemeSearchEngine,
    query_label: str,
    results: list[SearchResult],
) -> None:
    if not results:
        await message.answer(
            "Ничего достаточно похожего не найдено (порог релевантности не пройден). "
            "Попробуй перефразировать запрос или загрузи больше мемов."
        )
        return

    sid = _save_session(query_label, results)
    first = results[0]
    keyboard = build_result_keyboard(sid, 0, len(results), first.meme.id)

    sent = await message.answer_photo(
        photo=_media_source(first.meme),
        caption=_format_caption(query_label, first),
        reply_markup=keyboard,
    )
    if not first.meme.telegram_file_id and sent.photo:
        new_file_id = sent.photo[-1].file_id
        first.meme.telegram_file_id = new_file_id
        engine.db.update_telegram_file_id(first.meme.id, new_file_id)


@router.message(Command("start", "help"))
async def cmd_start(message: Message, engine: MemeSearchEngine) -> None:
    await message.answer(
        "<b>Привет! Я бот для гибридного поиска мемов (SigLIP 2 + RapidOCR + E5 + k-NN).</b>\n\n"
        "Что я умею:\n"
        "• <b>Напиши текстовый запрос</b> на русском или английском (например: <code>грустный кот</code>, "
        "<code>рыба</code>, <code>monday morning</code>) — найду все подходящие мемы по порогу сходства "
        "(до 60 штук; если в базе всего 2 — покажу только 2) и дам листать кнопками <code>&lt;</code> и <code>&gt;</code>.\n"
        "• <b>Отправь картинку</b> — сможешь либо <b>добавить её в базу</b> (сразу проиндексирую по картинке и тексту), "
        "либо <b>найти похожие</b> мемы.\n"
        f"• <b>{RANDOM_BUTTON_TEXT}</b> (или /random) — покажет случайный мем с кнопками поиска похожих.\n\n"
        f"Сейчас в базе: <b>{engine.total_memes}</b> мемов.\n"
        "Команды: /random, /stats, /help",
        reply_markup=build_main_reply_keyboard(),
    )


@router.message(Command("random"))
@router.message(F.text == RANDOM_BUTTON_TEXT)
async def cmd_random(message: Message, engine: MemeSearchEngine) -> None:
    meme = engine.get_random_meme()
    if meme is None:
        await message.answer("База мемов пока пуста.")
        return

    sent = await message.answer_photo(
        photo=_media_source(meme),
        caption=_format_random_caption(meme),
        reply_markup=build_random_keyboard(meme.id),
    )
    if not meme.telegram_file_id and sent.photo:
        new_file_id = sent.photo[-1].file_id
        meme.telegram_file_id = new_file_id
        engine.db.update_telegram_file_id(meme.id, new_file_id)


@router.message(Command("stats"))
async def cmd_stats(message: Message, engine: MemeSearchEngine) -> None:
    memes = engine.db.get_all_memes()
    with_ocr = sum(1 for m in memes if m.ocr_clean.strip())
    ocr_emb_status = (
        f"{settings.ocr_embed_model_id} (активна)"
        if engine.uses_dedicated_text_embedder
        else "ожидает переиндексации (работает Visual + BM25)"
    )
    await message.answer(
        f"<b>Статистика индекса</b>\n"
        f"• Всего мемов: <b>{len(memes)}</b>\n"
        f"• С распознанным текстом (OCR): <b>{with_ocr}</b>\n"
        f"• Визуальный энкодер: <code>{settings.siglip_model_id}</code>\n"
        f"• OCR-энкодер: <code>{ocr_emb_status}</code>\n"
        f"• Порог вероятности: <code>{settings.min_visual_prob}</code> (до {settings.max_results} ответов)"
    )


@router.message(F.photo)
async def handle_photo(message: Message) -> None:
    if not message.photo:
        return
    photo = message.photo[-1]
    uploads_dir = settings.raw_dir / "telegram"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest_path = uploads_dir / f"tg_{uuid.uuid4().hex[:10]}.jpg"

    await message.bot.download(photo, destination=dest_path)
    upload_key = _save_upload(dest_path, photo.file_id, message.from_user.id if message.from_user else 0)

    await message.reply(
        "Что сделать с этой картинкой?",
        reply_markup=build_photo_action_keyboard(upload_key),
    )


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text_query(message: Message, engine: MemeSearchEngine) -> None:
    query = (message.text or "").strip()
    if not query:
        return
    if engine.total_memes == 0:
        await message.answer("База мемов пока пуста. Отправь мне картинки или запусти индексацию!")
        return

    results = await asyncio.to_thread(engine.search_by_text, query, settings.max_results)
    await _send_search_carousel(message, engine, query, results)


@router.callback_query(F.data == "noop")
async def cb_noop(callback: CallbackQuery) -> None:
    await callback.answer()


@router.callback_query(F.data.startswith("page:"))
async def cb_page(callback: CallbackQuery, engine: MemeSearchEngine) -> None:
    _, sid, idx_str = callback.data.split(":", 2)
    session = _SEARCH_SESSIONS.get(sid)
    if not session:
        await callback.answer("Сессия поиска устарела. Отправьте запрос заново.", show_alert=True)
        return

    results: list[SearchResult] = session["results"]
    if len(results) <= 1:
        await callback.answer("Найден только 1 подходящий мем.")
        return
    idx = int(idx_str) % len(results)
    item = results[idx]
    keyboard = build_result_keyboard(sid, idx, len(results), item.meme.id)

    media = InputMediaPhoto(
        media=_media_source(item.meme),
        caption=_format_caption(session["query"], item),
    )
    edited = await callback.message.edit_media(media=media, reply_markup=keyboard)
    if not item.meme.telegram_file_id and getattr(edited, "photo", None):
        new_file_id = edited.photo[-1].file_id
        item.meme.telegram_file_id = new_file_id
        engine.db.update_telegram_file_id(item.meme.id, new_file_id)

    await callback.answer()


@router.callback_query(F.data.startswith("random:"))
async def cb_random_next(callback: CallbackQuery, engine: MemeSearchEngine) -> None:
    raw_id = callback.data.split(":", 1)[1]
    exclude_id = int(raw_id) if raw_id.isdigit() else None
    meme = engine.get_random_meme(exclude_meme_id=exclude_id)
    if meme is None:
        await callback.answer("База пуста.", show_alert=True)
        return

    media = InputMediaPhoto(
        media=_media_source(meme),
        caption=_format_random_caption(meme),
    )
    edited = await callback.message.edit_media(
        media=media,
        reply_markup=build_random_keyboard(meme.id),
    )
    if not meme.telegram_file_id and getattr(edited, "photo", None):
        new_file_id = edited.photo[-1].file_id
        meme.telegram_file_id = new_file_id
        engine.db.update_telegram_file_id(meme.id, new_file_id)
    await callback.answer()


@router.callback_query(F.data.startswith("sim:"))
async def cb_similar(callback: CallbackQuery, engine: MemeSearchEngine) -> None:
    meme_id = int(callback.data.split(":", 1)[1])
    await callback.answer("Ищу визуально похожие мемы...")
    results = await asyncio.to_thread(engine.search_similar_to_id, meme_id, settings.top_k_results)
    await _send_search_carousel(callback.message, engine, f"Похожие на мем #{meme_id}", results)


@router.callback_query(F.data.startswith("info:"))
async def cb_info(callback: CallbackQuery) -> None:
    _, sid, idx_str = callback.data.split(":", 2)
    session = _SEARCH_SESSIONS.get(sid)
    if not session:
        await callback.answer("Сессия устарела.", show_alert=True)
        return

    item: SearchResult = session["results"][int(idx_str)]
    ocr_txt = item.meme.ocr_text[:75] if item.meme.ocr_text else "(текст не найден)"
    msg = (
        f"ID: #{item.meme.id} | {item.meme.source}\n"
        f"Hybrid score: {item.score:.3f}\n"
        f"Visual prob: {item.visual_prob:.3f} (cos={item.visual_score:.3f})\n"
        f"OCR E5: {item.ocr_semantic_score:.3f} | BM25: {item.ocr_bm25_score:.2f}\n"
        f"OCR: {ocr_txt}"
    )
    await callback.answer(msg[:200], show_alert=True)


@router.callback_query(F.data.startswith("add:"))
async def cb_add_meme(callback: CallbackQuery, engine: MemeSearchEngine) -> None:
    admins = settings.parsed_admin_ids()
    user_id = callback.from_user.id if callback.from_user else 0
    if admins and user_id not in admins:
        await callback.answer("Добавление мемов разрешено только администраторам.", show_alert=True)
        return

    key = callback.data.split(":", 1)[1]
    info = _PENDING_UPLOADS.get(key)
    if not info or not Path(info["path"]).exists():
        await callback.answer("Файл не найден, отправьте картинку ещё раз.", show_alert=True)
        return

    await callback.answer("Индексирую (SigLIP 2 + RapidOCR + E5)...")
    meme_id, is_dup, ocr_text = await asyncio.to_thread(
        engine.index_new_meme,
        Path(info["path"]),
        "telegram",
        info["file_id"],
    )
    if is_dup:
        Path(info["path"]).unlink(missing_ok=True)
        await callback.message.edit_text(f"Этот мем уже есть в базе (ID #{meme_id}).")
    else:
        ocr_msg = (
            f"\nРаспознанный текст: <i>{html.escape(ocr_text[:180])}</i>"
            if ocr_text
            else "\nТекст на картинке не найден."
        )
        await callback.message.edit_text(
            f"Мем добавлен в базу под ID #{meme_id}! Всего в базе: <b>{engine.total_memes}</b>.{ocr_msg}"
        )


@router.callback_query(F.data.startswith("imgsearch:"))
async def cb_img_search(callback: CallbackQuery, engine: MemeSearchEngine) -> None:
    key = callback.data.split(":", 1)[1]
    info = _PENDING_UPLOADS.get(key)
    if not info or not Path(info["path"]).exists():
        await callback.answer("Файл не найден, отправьте картинку ещё раз.", show_alert=True)
        return

    if engine.total_memes == 0:
        await callback.answer("База пока пуста!", show_alert=True)
        return

    await callback.answer("Ищу похожие мемы...")
    results = await asyncio.to_thread(
        engine.search_by_image, Path(info["path"]), settings.top_k_results
    )
    await _send_search_carousel(callback.message, engine, "Поиск по картинке", results)
