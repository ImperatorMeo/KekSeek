"""Entry point for the hybrid meme search Telegram bot."""

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from src.bot.handlers import router
from src.config import settings
from src.ml.search import MemeSearchEngine


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not settings.bot_token or settings.bot_token == "your_telegram_bot_token_here":
        raise RuntimeError(
            "BOT_TOKEN не задан! Скопируйте .env.example в .env и вставьте токен от @BotFather."
        )

    logging.info("Initializing MemeSearchEngine (loading index and models)...")
    engine = MemeSearchEngine()
    # Warm up encoders on startup so the first user query is fast
    await asyncio.to_thread(engine.encoder._load)
    if engine.uses_dedicated_text_embedder:
        await asyncio.to_thread(engine.text_embedder._load)
    logging.info("Engine ready. Total indexed memes: %d", engine.total_memes)

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)
    dp["engine"] = engine

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
