"""
Telegram bot that forwards statements to the Fake News Detector API.

Run the FastAPI server first, then:

    export TELEGRAM_BOT_TOKEN=...            # from @BotFather
    export FAKE_NEWS_API_URL=http://127.0.0.1:8000
    python -m fake_news.bot.telegram_bot

Every text message sent to the bot is classified and answered with the verdict
and the model's confidence.
"""
import logging
import os
from typing import Dict
from typing import Optional

import httpx

LOGGER = logging.getLogger(__name__)

DEFAULT_API_URL = "http://127.0.0.1:8000"
PREDICT_PATH = "/api/predict-fakeness"
MIN_STATEMENT_LENGTH = 10
REQUEST_TIMEOUT_SECONDS = 15.0

HELP_TEXT = (
    "Send me a short claim or statement (one or two sentences) and I will tell you "
    "whether the model thinks it is likely REAL or FAKE.\n\n"
    "Commands:\n"
    "/start - introduction\n"
    "/help - this message\n"
    "/check <statement> - check a statement explicitly\n\n"
    "The model was trained on fact-checked US political statements (LIAR dataset), "
    "so treat the result as a hint, not as a fact check."
)


def validate_statement(text: Optional[str], max_length: int = 2000) -> Optional[str]:
    """Return an error message for invalid input, or None if the text can be checked."""
    if text is None or not text.strip():
        return "Please send a statement to check."
    if len(text.strip()) < MIN_STATEMENT_LENGTH:
        return f"That is too short. Please send at least {MIN_STATEMENT_LENGTH} characters."
    if len(text) > max_length:
        return f"That is too long. Please keep it under {max_length} characters."
    return None


def format_prediction(prediction: Dict) -> str:
    """Turn an API prediction into a user-facing reply."""
    probs = prediction.get("probs") or [0.0, 0.0]
    label = int(prediction.get("label", 0))
    verdict = prediction.get("verdict") or ("real" if label == 1 else "fake")
    confidence = prediction.get("confidence", probs[label] if len(probs) > label else 0.0)
    icon = "\u2705" if verdict == "real" else "\u26a0\ufe0f"
    if confidence < 0.6:
        strength = "low confidence"
    elif confidence < 0.8:
        strength = "medium confidence"
    else:
        strength = "high confidence"
    return (
        f"{icon} Likely {verdict.upper()} ({confidence:.0%}, {strength})\n"
        f"P(fake) = {probs[0]:.2f}  |  P(real) = {probs[1]:.2f}"
    )


async def check_statement(client: httpx.AsyncClient, api_url: str, text: str) -> str:
    """Call the prediction API and return the reply text (including friendly errors)."""
    error = validate_statement(text)
    if error:
        return error
    try:
        response = await client.post(api_url.rstrip("/") + PREDICT_PATH,
                                     json={"text": text.strip()},
                                     timeout=REQUEST_TIMEOUT_SECONDS)
    except httpx.HTTPError as e:
        LOGGER.error(f"API request failed: {e}")
        return "The detector service is unreachable right now. Please try again later."
    if response.status_code == 503:
        return "The model is not loaded on the server yet. Please try again later."
    if response.status_code == 422:
        return "The server rejected that statement. Please try a shorter, plain-text claim."
    if response.status_code != 200:
        LOGGER.error(f"API returned {response.status_code}: {response.text[:200]}")
        return "Something went wrong while checking that statement."
    return format_prediction(response.json())


def build_application(token: str, api_url: str):
    # Imported here so the helpers above can be used and tested without the
    # python-telegram-bot package installed.
    from telegram import Update
    from telegram.constants import ChatAction
    from telegram.ext import Application
    from telegram.ext import CommandHandler
    from telegram.ext import ContextTypes
    from telegram.ext import MessageHandler
    from telegram.ext import filters
    
    client = httpx.AsyncClient()
    
    async def start(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text("Hi! I am the Fake News Detector bot.\n\n" + HELP_TEXT)
    
    async def help_command(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(HELP_TEXT)
    
    async def reply_with_check(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
        await update.message.reply_text(await check_statement(client, api_url, text))
    
    async def check_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await reply_with_check(update, context, " ".join(context.args or []))
    
    async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await reply_with_check(update, context, update.message.text)
    
    async def on_shutdown(_: Application) -> None:
        await client.aclose()
    
    application = Application.builder().token(token).post_shutdown(on_shutdown).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("check", check_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    return application


def main() -> None:
    logging.basicConfig(format="%(levelname)s - %(asctime)s - %(name)s - %(message)s",
                        level=logging.INFO)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and fill it in.")
    api_url = os.getenv("FAKE_NEWS_API_URL", DEFAULT_API_URL)
    LOGGER.info(f"Starting bot, using API at {api_url}")
    build_application(token, api_url).run_polling()


if __name__ == "__main__":
    main()
