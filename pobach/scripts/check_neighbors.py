import json
import os
import sys

import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(ROOT_DIR, "pobach", "data")
WORDS_PATH = os.path.join(DATA_DIR, "words.json")
VECTORS_PATH = os.path.join(DATA_DIR, "vectors.bin")


def main():
    if len(sys.argv) < 2:
        print("Usage: check_neighbors.py <word>")
        return 1

    print(f"Loading data from {DATA_DIR}...")
    try:
        with open(WORDS_PATH, "r", encoding="utf-8") as f:
            words = json.load(f)

        vectors_raw = np.fromfile(VECTORS_PATH, dtype=np.int8)
        vectors = vectors_raw.reshape(len(words), 384).astype(np.float32)

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors = vectors / norms
    except Exception as e:
        print(f"Error loading data: {e}")
        return 1

    target = (
        sys.argv[1]
        .strip()
        .lower()
        .replace("’", "'")
        .replace("ʼ", "'")
        .replace("`", "'")
    )

    if target not in words:
        print(f"❌ Word '{target}' not found in dictionary!")
        return 1

    target_idx = words.index(target)
    target_vec = vectors[target_idx]

    # Calculate scores
    scores = np.dot(vectors, target_vec)

    # Get top 20
    top_indices = np.argsort(scores)[::-1][:75]

    print(f"\nБліжэйшыя словы да '{target.upper()}':")
    print("-" * 60)

    # Split into two columns: first column (#1-25), second column (#26-50)
    for i in range(25):
        # Column 1 (#1-25)
        idx1 = top_indices[i]
        w1 = words[idx1]
        score1 = scores[idx1]
        line1 = f"#{i + 1:<2} {w1:<18} ({score1:.3f})"

        # Column 2 (#26-50)
        idx2 = top_indices[i + 25]
        w2 = words[idx2]
        score2 = scores[idx2]
        line2 = f"#{i + 26:<2} {w2:<18} ({score2:.3f})"

        # Column 3 (#51-75)
        idx3 = top_indices[i + 50]
        w3 = words[idx3]
        score3 = scores[idx3]
        line3 = f"#{i + 51:<2} {w3:<18} ({score3:.3f})"

        print(f"{line1}        {line2}        {line3}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
