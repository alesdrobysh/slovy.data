import json
import os
import sys
import numpy as np

# Use the published pobach data (run from the repo root)
DATA_DIR = "pobach/data"
WORDS_PATH = os.path.join(DATA_DIR, "words.json")
VECTORS_PATH = os.path.join(DATA_DIR, "vectors.bin")

def main():
    if not os.path.exists(WORDS_PATH) or not os.path.exists(VECTORS_PATH):
        print(f"Error: Files not found in {DATA_DIR}")
        return

    with open(WORDS_PATH, "r") as f:
        words = json.load(f)

    # File size / words count to determine dims
    file_size = os.path.getsize(VECTORS_PATH)
    dims = int(file_size / len(words))
    
    print(f"Loading {len(words)} words with {dims} dimensions...")

    # Load as int8 as per project convention seen in check_neighbors.py
    vectors_raw = np.fromfile(VECTORS_PATH, dtype=np.int8)
    vectors = vectors_raw.reshape(len(words), dims).astype(np.float32)

    # Normalize vectors for cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors_norm = vectors / norms

    target = "ладдзя"
    if target not in words:
        print(f"❌ Слово '{target}' не знойдзена!")
        return

    target_idx = words.index(target)
    target_vec = vectors_norm[target_idx]

    # Calculate cosine similarities
    similarities = np.dot(vectors_norm, target_vec)

    # Get top 100
    top_indices = np.argsort(similarities)[::-1][:101] # 101 because target word is #1

    print(f"\nТоп 100 слоў да '{target.upper()}':")
    print("-" * 50)
    count = 0
    for idx in top_indices:
        w = words[idx]
        if w == target:
            continue
        count += 1
        score = similarities[idx]
        print(f"{count:>3}. {w:<20} ({score:.4f})")
        if count >= 100:
            break

if __name__ == "__main__":
    main()
