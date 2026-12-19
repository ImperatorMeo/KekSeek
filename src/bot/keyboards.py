from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)


RANDOM_BUTTON_TEXT = "🎲 Случайный мем"


def build_main_reply_keyboard() -> ReplyKeyboardMarkup:
    """Persistent bottom button to fetch a random meme with one tap."""
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=RANDOM_BUTTON_TEXT)]],
        resize_keyboard=True,
        is_persistent=True,
    )


def build_result_keyboard(
    session_id: str,
    idx: int,
    total: int,
    meme_id: int,
) -> InlineKeyboardMarkup:
    """Inline pagination (< | counter | >) plus Similar and Score details."""
    prev_idx = (idx - 1) % total
    next_idx = (idx + 1) % total

    nav_row = [
        InlineKeyboardButton(text="<", callback_data=f"page:{session_id}:{prev_idx}"),
        InlineKeyboardButton(text=f"{idx + 1}/{total}", callback_data="noop"),
        InlineKeyboardButton(text=">", callback_data=f"page:{session_id}:{next_idx}"),
    ]
    action_row = [
        InlineKeyboardButton(text="🔎 Похожие", callback_data=f"sim:{meme_id}"),
        InlineKeyboardButton(text="📊 Скоры / OCR", callback_data=f"info:{session_id}:{idx}"),
    ]
    return InlineKeyboardMarkup(inline_keyboard=[nav_row, action_row])


def build_random_keyboard(meme_id: int) -> InlineKeyboardMarkup:
    """Inline actions under a random meme: find similar or roll next random."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🔎 Искать похожие", callback_data=f"sim:{meme_id}"),
                InlineKeyboardButton(text="🎲 Следующий случайный", callback_data=f"random:{meme_id}"),
            ]
        ]
    )


def build_photo_action_keyboard(upload_key: str) -> InlineKeyboardMarkup:
    """Offer user to either index the uploaded meme or find visually similar ones."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="📥 Добавить в базу", callback_data=f"add:{upload_key}"),
                InlineKeyboardButton(text="🔎 Найти похожие", callback_data=f"imgsearch:{upload_key}"),
            ]
        ]
    )
