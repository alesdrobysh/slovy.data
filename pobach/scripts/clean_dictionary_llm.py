import asyncio
import json
import os
import random
import time
from typing import Dict, List

import google.generativeai as genai
from google.generativeai.types import HarmBlockThreshold, HarmCategory
from tqdm import tqdm

INPUT_WORDS_PATH = "output/ultimate/words.json"
OUTPUT_DIR = "output/cleaned"
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "checkpoint.json")
WORDS_CLEANED_FILE = os.path.join(OUTPUT_DIR, "words_cleaned.json")
REMOVED_WORDS_FILE = os.path.join(OUTPUT_DIR, "removed_words.json")

BATCH_SIZE = 50
CONCURRENT_REQUESTS = 8  # Сярэдняя нагрузка

api_key = os.environ.get("POBACH_GEMINI_API_KEY")
if not api_key:
    exit(1)

genai.configure(api_key=api_key)

# Выкарыстоўваем мадэль са спісу
MODEL_NAME = "models/gemini-flash-latest"

safety_settings = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

model = genai.GenerativeModel(
    model_name=MODEL_NAME,
    generation_config={"temperature": 0.0, "response_mime_type": "application/json"},
)


async def process_batch(batch: List[str], semaphore: asyncio.Semaphore) -> Dict:
    system_prompt = """
    You are a strict linguistic filter for a Belarusian dictionary.
    Task: Decide if each word is a VALID LEMMA (initial form).
    KEEP: Nouns (Sing, Nom), Verbs (Inf), Adjectives (Masc), Adverbs, Cities.
    REMOVE: Functional words, Single letters, Hyphenated, Plurals, Cases, Surnames, Hate speech, Harassment, Sexually explicit
    Output JSON ONLY: { \"kept\": [], \"removed\": {} }
    """

    async with semaphore:
        attempt = 0
        while True:  # Бясконцы цыкл спроб
            attempt += 1
            try:
                prompt = (
                    f"{system_prompt}\nAnalyze: {json.dumps(batch, ensure_ascii=False)}"
                )
                response = await asyncio.to_thread(
                    model.generate_content, prompt, safety_settings=safety_settings
                )

                if not response.candidates or response.candidates[0].finish_reason == 3:
                    # Safety block - трэба вярнуць, але пазначыць як выдаленыя, каб не вісець
                    return {"kept": [], "removed": {w: "Safety Block" for w in batch}}

                return json.loads(response.text)

            except Exception as e:
                err = str(e)
                wait_time = min(
                    300, 2**attempt + random.uniform(0, 1)
                )  # Exponential Backoff з джытэрам

                # Калі 404 - магчыма мадэль недаступная часова, спрабуем зноў
                # Калі 429 - ліміт
                # Калі 5xx - памылка сервера

                if attempt % 5 == 0:
                    print(
                        f"⚠️ Batch retry #{attempt} ({batch[0]}...): {err[:50]}... Waiting {wait_time:.1f}s"
                    )

                await asyncio.sleep(wait_time)


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                res = data.get("results", {})
                # Важна: выдаляем усе ERROR_SKIPPED з мінулых запускаў
                res = {k: v for k, v in res.items() if v != "ERROR_SKIPPED"}
                return res, data.get("processed_count", 0)
        except:
            pass
    return {}, 0


def save_checkpoint(results, count):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"results": results, "processed_count": count},
            f,
            ensure_ascii=False,
            indent=2,
        )


async def main():
    print(f"🚀 Starting INFINITE RETRY cleaning with {MODEL_NAME}...")

    with open(INPUT_WORDS_PATH, "r", encoding="utf-8") as f:
        all_words = json.load(f)

    results, _ = load_checkpoint()

    # Фільтруем словы, якія трэба апрацаваць
    words_to_process = [w for w in all_words if w not in results]

    print(f"Total: {len(all_words)}")
    print(f"Already done: {len(results)}")
    print(f"To process: {len(words_to_process)}")

    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    batches = [
        words_to_process[i : i + BATCH_SIZE]
        for i in range(0, len(words_to_process), BATCH_SIZE)
    ]

    pbar = tqdm(total=len(words_to_process))

    CHUNK_SIZE = 20
    for i in range(0, len(batches), CHUNK_SIZE):
        chunk = batches[i : i + CHUNK_SIZE]
        chunk_tasks = []

        for batch in chunk:
            task = asyncio.create_task(process_batch(batch, semaphore))
            chunk_tasks.append((batch, task))

        for batch, task in chunk_tasks:
            res = await task  # Тут мы чакаем бясконца, пакуль не вернецца вынік

            kept = set(res.get("kept", []))
            removed = res.get("removed", {})
            for word in batch:
                if word in kept:
                    results[word] = "KEEP"
                elif word in removed:
                    results[word] = f"REMOVE: {removed[word]}"
                else:
                    results[word] = "KEEP (Missed)"

            pbar.update(len(batch))

        # Save often
        save_checkpoint(results, len(all_words) - len(words_to_process) + pbar.n)

    pbar.close()

    kept_list = [w for w, s in results.items() if "KEEP" in s]
    removed_map = {w: s for w, s in results.items() if "REMOVE" in s}
    with open(WORDS_CLEANED_FILE, "w", encoding="utf-8") as f:
        json.dump(kept_list, f, ensure_ascii=False)
    with open(REMOVED_WORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(removed_map, f, ensure_ascii=False, indent=2)
    print("✨ Done!")


if __name__ == "__main__":
    asyncio.run(main())
