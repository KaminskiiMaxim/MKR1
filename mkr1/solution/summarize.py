import os
import time
import csv
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from groq import Groq
import ollama
from pypdf import PdfReader

os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

# спочатку Gemini (якщо помилка — наступна модель), потім Groq, в кінці локальні моделі Ollama
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
GROQ_MODEL = "llama-3.3-70b-versatile"

PROMPT = """Ти — помічник студента. Зроби конспект тексту лекції українською мовою.
Формат (Markdown):
## Коротко
(3-5 речень)
## Ключові пункти
(5-8 пунктів списком)
## Терміни
(термін — пояснення в одне речення)
## Питання для самоперевірки
(3 питання)
Використовуй тільки інформацію з тексту, нічого не вигадуй.

Текст:
"""


def read_file(path):
    if path.endswith(".pdf"):
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251", errors="ignore")  # файл збережено в ANSI


def ollama_models():
    try:
        return [m.model for m in ollama.list().models]  # усі завантажені локальні моделі
    except Exception:
        return []  # Ollama не запущена


os.makedirs("output", exist_ok=True)

for name in os.listdir("input"):
    base, ext = os.path.splitext(name)
    if ext not in (".txt", ".pdf"):
        continue
    text = read_file(f"input/{name}")
    if len(text.strip()) < 200:
        print(name, "- майже немає тексту (скан?), пропускаю")
        continue

    result, tokens, used = None, 0, ""

    for model in GEMINI_MODELS:
        start = time.time()
        try:
            r = gemini.models.generate_content(model=model, contents=PROMPT + text)
            result, tokens, used = r.text, r.usage_metadata.total_token_count, model
            break
        except Exception as e:
            print(name, model, "ПОМИЛКА:", str(e)[:80])

    if result is None:
        start = time.time()
        try:
            r = groq.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": PROMPT + text[:12000]}],  # ліміт Groq
            )
            result, tokens, used = r.choices[0].message.content, r.usage.total_tokens, GROQ_MODEL
        except Exception as e:
            print(name, GROQ_MODEL, "ПОМИЛКА:", str(e)[:80])

    if result is None:
        for model in ollama_models():
            start = time.time()
            try:
                r = ollama.chat(
                    model=model,
                    messages=[{"role": "user", "content": PROMPT + text[:8000]}],  # локальна модель — коротший ліміт
                    options={"num_ctx": 8192},
                )
                result = r["message"]["content"]
                tokens = (r["prompt_eval_count"] or 0) + (r["eval_count"] or 0)
                used = model
                break
            except Exception as e:
                print(name, model, "ПОМИЛКА:", str(e)[:80])

    if result is None:
        print(name, "НЕ ВДАЛОСЬ")
        continue

    sec = round(time.time() - start, 1)
    with open(f"output/{base}.md", "w", encoding="utf-8") as f:
        f.write(result)
    with open("log.csv", "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), name, used, len(text), sec, tokens])
    print(f"{name} ({used}): {sec} с")
