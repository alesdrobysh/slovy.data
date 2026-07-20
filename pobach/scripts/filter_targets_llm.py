import asyncio
import json
import os

import google.generativeai as genai
from tqdm import tqdm

# Configuration
INPUT_PATH = "output/ultimate_build/ideal_targets.json"
OUTPUT_PATH = "output/ultimate_build/ideal_targets_cleaned.json"
CHECKPOINT_PATH = "output/ultimate_build/filter_checkpoint.json"
BATCH_SIZE = 100
MODEL_NAME = "gemini-2.5-flash"

api_key = os.environ.get("POBACH_GEMINI_API_KEY")
if not api_key:
    print("❌ Error: POBACH_GEMINI_API_KEY environment variable not set.")
    exit(1)

genai.configure(api_key=api_key)
model = genai.GenerativeModel(MODEL_NAME)


async def filter_batch(batch):
    prompt = f"""
    You are a linguistic expert in the Belarusian language.
    Task: Filter a list of Belarusian nouns for a word-guessing game (like Contexto).

    CRITERIA for KEEPING (Common words):
    - Singular Nouns!
    - Everyday objects, concepts, animals, plants, feelings.
    - Words known to a typical native speaker without specialized education.
    - Examples: хата, сабака, каханне, кніга, горад.

    CRITERIA for REMOVING (Professional/Scientific/Academic/Violent/C2/Vulgar):
    - Not singular nouns! (plural nouns, or adjectives, gerunds, participles)
    - Highly specialized terms in medicine, biology, law, engineering, etc.
    - Rare academic concepts or archaic professional jargon.
    - С2 level vocabulary
    - Violency vocabulary
    - Diminutives
    - Vulgar, swearings, sexually explicit vocabulary
    - Examples: ааспароз, аацыт, абандон, гіпатэза (keep if common, but remove if too academic),
                аглютынацыя, барвенак, безграшоўе, бездзеж, баянет, бардэль, барозначка, батлы,
                батэрфляй, бацькавіна, бацьказабойства, бацьказабойца, беладушка, белагурна, безыніцыятыўнасць,
                забойца, забойства

    Be strict about it. This is a list for a very broad audience. When in doubt, better remove the word.

    Score each fitting word from 1 to 10 on how much it fits the word-guessing game. Keep best 30 words from each bacth.

    Input list: {json.dumps(batch, ensure_ascii=False)}

    Output ONLY a JSON array of the kept (common) words. No explanation.
    """

    try:
        response = await asyncio.to_thread(
            model.generate_content,
            prompt,
            generation_config={"response_mime_type": "application/json"},
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"⚠️ Error processing batch: {e}")
        return []


async def main():
    if not os.path.exists(INPUT_PATH):
        print(f"❌ Input file not found: {INPUT_PATH}")
        return

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        all_words = json.load(f)

    cleaned_words = []
    processed_count = 0

    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
            cleaned_words = checkpoint.get("cleaned_words", [])
            processed_count = checkpoint.get("processed_count", 0)
            print(
                f"🔄 Resuming from checkpoint: {processed_count} words already processed."
            )

    words_to_process = all_words[processed_count:]
    batches = [
        words_to_process[i : i + BATCH_SIZE]
        for i in range(0, len(words_to_process), BATCH_SIZE)
    ]

    print(f"🚀 Filtering {len(words_to_process)} words in {len(batches)} batches...")

    for batch in tqdm(batches):
        kept = await filter_batch(batch)
        if isinstance(kept, list):
            cleaned_words.extend(kept)

        processed_count += len(batch)

        # Save checkpoint
        with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {"cleaned_words": cleaned_words, "processed_count": processed_count},
                f,
                ensure_ascii=False,
                indent=2,
            )

    # Final save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned_words, f, ensure_ascii=False, indent=2)

    print(f"✅ Finished! Saved {len(cleaned_words)} common words to {OUTPUT_PATH}")
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
