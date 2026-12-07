from collections import defaultdict, deque
import os
import time
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from yandex_ai_studio_sdk import AIStudio

load_dotenv()

sdk = AIStudio(
    folder_id=os.getenv("YC_FOLDER_ID"),
    auth=os.getenv("YC_API_KEY"),
)

doc_embedder = sdk.models.text_embeddings("doc")
query_embedder = sdk.models.text_embeddings("query")
gpt_model = sdk.models.completions("yandexgpt", model_version="latest").configure(temperature=0.2)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
COLLECTION_NAME = "coffee_shop"

user_histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=6))


def run_with_retry(func, *args, retries: int = 3, timeout: float = 30.0):
    """Делает до 3 попыток при сетевых сбоях или таймаутах Yandex API."""
    for attempt in range(retries):
        try:
            return func(*args, timeout=timeout)
        except Exception as e:
            if attempt == retries - 1:
                raise e
            time.sleep(1.5)


def clear_user_history(user_id: int) -> None:
    """Очищает историю диалога конкретного пользователя."""
    user_histories[user_id].clear()


def extract_text_from_file(file_path: str) -> str:
    """Извлекает текст из .txt или .pdf файла."""
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages_text)
    else:
        raise ValueError("Поддерживаются только форматы .txt и .pdf")
    
def rebuild_database(file_path: str) -> int:
    """Пересобирает векторную базу из нового файла и возвращает количество чанков."""
    raw_text = extract_text_from_file(file_path)
    
    chunks = [c.strip() for c in raw_text.split("\n\n") if len(c.strip()) > 20]
    if len(chunks) <= 1 and len(raw_text) > 800:
        chunks = [raw_text[i:i+800].strip() for i in range(0, len(raw_text), 700) if raw_text[i:i+800].strip()]

    if not chunks:
        raise ValueError("Не удалось извлечь текст из файла. Возможно, PDF состоит из картинок (сканов).")

    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(name=COLLECTION_NAME)

    for idx, chunk in enumerate(chunks):
        vector = list(run_with_retry(doc_embedder.run, chunk).embedding)
        collection.add(
            ids=[str(idx)],
            documents=[chunk],
            embeddings=[vector]
        )
    
    user_histories.clear()
    return len(chunks)


def get_ai_answer(user_id: int, user_question: str) -> tuple[str, bool, str | None]:
    """Ищет контекст в базе, генерирует ответ с учетом истории и определяет спец-действия."""
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    
    if collection.count() == 0:
        return "База знаний пока пуста. Вы можете связаться с нашим менеджером.", True, None

    history = user_histories[user_id]

    prev_user_msgs = [msg["text"] for msg in history if msg["role"] == "user"]
    search_query = f"{prev_user_msgs[-1]} {user_question}" if prev_user_msgs else user_question

    q_vector = list(run_with_retry(query_embedder.run, search_query).embedding)
    results = collection.query(query_embeddings=[q_vector], n_results=min(3, collection.count()))
    relevant_docs = results["documents"][0]
    context = "\n---\n".join(relevant_docs)

    messages = [
        {
            "role": "system",
            "text": (
                "Ты вежливый онлайн-консультант. "
                "Отвечай на вопрос клиента, опираясь ТОЛЬКО на предоставленный ниже контекст и историю переписки. "
                "Не придумывай цены, услуги и условия от себя.\n\n"
                "Правила специальных тегов (пиши их строго в самом конце ответа):\n"
                "1. Если в контексте НЕТ точного ответа на вопрос, вежливо скажи, что не владеешь этой информацией, "
                "и добавь тег [NEED_MANAGER].\n"
                "2. Если клиент ОФОРМИЛ И ПОДТВЕРДИЛ заказ (указаны позиции, адрес или способ получения, и клиент согласился с итоговой суммой), "
                "подтверди принятие заказа в работу и добавь в самый конец ответа блок строго в таком формате:\n"
                "[NEW_ORDER] Состав заказа, адрес, итоговая сумма [/NEW_ORDER]\n\n"
                f"Контекст:\n{context}"
            ),
        },
        *list(history),
        {"role": "user", "text": user_question},
    ]

    response = run_with_retry(gpt_model.run, messages)
    answer_text = response.alternatives[0].text
    need_manager = "[NEED_MANAGER]" in answer_text
    clean_answer = answer_text.replace("[NEED_MANAGER]", "")

    order_details = None
    if "[NEW_ORDER]" in clean_answer and "[/NEW_ORDER]" in clean_answer:
        start_idx = clean_answer.index("[NEW_ORDER]")
        end_idx = clean_answer.index("[/NEW_ORDER]") + len("[/NEW_ORDER]")
        
        order_details = clean_answer[start_idx + len("[NEW_ORDER]"):clean_answer.index("[/NEW_ORDER]")].strip()
        clean_answer = (clean_answer[:start_idx] + clean_answer[end_idx:]).strip()

    clean_answer = clean_answer.strip()

    history.append({"role": "user", "text": user_question})
    history.append({"role": "assistant", "text": clean_answer})

    return clean_answer, need_manager, order_details