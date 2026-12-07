import asyncio
import logging
import os
from aiogram import Bot, Dispatcher, F
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from dotenv import load_dotenv

from rag_engine import clear_user_history, get_ai_answer, rebuild_database

load_dotenv()
logging.basicConfig(level=logging.INFO)

# Если в .env указан PROXY_URL, бот будет ходить в Telegram через него

proxy_url = os.getenv("PROXY_URL")
session = AiohttpSession(proxy=proxy_url) if proxy_url else None

bot = Bot(token=os.getenv("BOT_TOKEN"), session=session)
dp = Dispatcher()
ADMIN_ID = int(os.getenv("ADMIN_ID", 0))

last_user_questions: dict[int, str] = {}


def get_manager_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="👨‍💼 Позвать менеджера", callback_data="call_manager")]
        ]
    )


@dp.message(CommandStart())
async def cmd_start(message: Message):
    clear_user_history(message.from_user.id)
    text = (
        "Привет! Я ИИ-консультант на базе YandexGPT.\n"
        "Задайте мне любой вопрос по услугам, ценам или графику работы!\n\n"
        "• /reset — начать диалог заново\n"
        "• /manager — позвать живого специалиста"
    )
    if message.from_user.id == ADMIN_ID:
        text += "\n\n🛠 *Режим администратора:* отправьте мне `.txt` или `.pdf` файл для обновления базы знаний."
    await message.answer(text, parse_mode="Markdown")


@dp.message(Command("reset"))
async def cmd_reset(message: Message):
    clear_user_history(message.from_user.id)
    await message.answer("🔄 Контекст диалога очищен. Можем начать с новой темы!")


@dp.message(Command("manager"))
async def cmd_manager(message: Message):
    await message.answer(
        "Нажмите на кнопку ниже, чтобы передать ваш запрос живому менеджеру:",
        reply_markup=get_manager_keyboard()
    )


@dp.message(F.document)
async def handle_document(message: Message):
    if message.from_user.id != ADMIN_ID:
        await message.answer("Загружать документы в базу знаний может только администратор.")
        return

    doc = message.document
    file_name = doc.file_name.lower()

    if not (file_name.endswith(".txt") or file_name.endswith(".pdf")):
        await message.answer("⚠️ Пожалуйста, отправьте файл в формате `.txt` или `.pdf`.")
        return

    status_msg = await message.answer("⏳ Скачиваю файл и обновляю базу знаний...")

    try:
        os.makedirs("data", exist_ok=True)
        save_path = os.path.join("data", doc.file_name)
        await bot.download(doc, destination=save_path)
        chunks_count = await asyncio.to_thread(rebuild_database, save_path)
        
        await status_msg.edit_text(
            f"✅ **База знаний успешно обновлена!**\n"
            f"Файл: `{doc.file_name}`\n"
            f"Загружено смысловых блоков: **{chunks_count}**",
            parse_mode="Markdown"
        )
    except Exception as e:
        logging.exception("Ошибка при обновлении базы:")
        await status_msg.edit_text(f"❌ Ошибка при обработке файла:\n`{e}`", parse_mode="Markdown")


@dp.message(F.text)
async def handle_question(message: Message):
    user = message.from_user
    last_user_questions[user.id] = message.text

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")
    try:
        answer, need_manager, order_details = await asyncio.to_thread(get_ai_answer, user.id, message.text)
        
        keyboard = get_manager_keyboard() if need_manager else None
        await message.answer(answer, reply_markup=keyboard)

        if order_details and ADMIN_ID:
            user_link = f"@{user.username}" if user.username else f"[{user.full_name}](tg://user?id={user.id})"
            order_card = (
                "🛍 **НОВЫЙ ОФОРМЛЕННЫЙ ЗАКАЗ!**\n\n"
                f"👤 **Клиент:** {user_link} (ID: `{user.id}`)\n"
                f"📋 **Детали заказа:**\n{order_details}"
            )
            await bot.send_message(chat_id=ADMIN_ID, text=order_card, parse_mode="Markdown")
        
    except Exception as e:
        logging.exception("Ошибка при генерации ответа:")
        await message.answer(f"Произошла ошибка при обращении к ИИ:\n`{e}`", parse_mode="Markdown")


@dp.callback_query(F.data == "call_manager")
async def process_call_manager(callback: CallbackQuery):
    user = callback.from_user
    question = last_user_questions.get(user.id, "Клиент нажал /manager без предварительного вопроса.")
    user_link = f"@{user.username}" if user.username else f"[{user.full_name}](tg://user?id={user.id})"

    admin_text = (
        "🔔 **Новый запрос от клиента!**\n\n"
        f"👤 **Клиент:** {user_link} (ID: `{user.id}`)\n"
        f"❓ **Вопрос:** {question}"
    )

    if ADMIN_ID:
        try:
            await bot.send_message(chat_id=ADMIN_ID, text=admin_text, parse_mode="Markdown")
        except Exception as e:
            logging.error(f"Не удалось отправить уведомление админу: {e}")

    await callback.message.edit_reply_markup(reply_markup=None)
    await callback.message.answer("✅ Запрос передан менеджеру! Он свяжется с вами в ближайшее время.")
    await callback.answer()


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
