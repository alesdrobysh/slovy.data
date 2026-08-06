#!/usr/bin/env python3
"""
Generate 2D UMAP coordinates from 384-dim compressed embeddings.
Output: output/gemini_translated_compressed/384d/coords.bin — float32, interleaved x0,y0,x1,y1,...
"""

import json
import os

import numpy as np
import umap

INPUT_DIR = "output/gemini_translated_compressed/384d"
VECTORS_PATH = f"{INPUT_DIR}/vectors.bin"
WORDS_PATH = f"{INPUT_DIR}/words.json"
OUTPUT_PATH = f"{INPUT_DIR}/coords.bin"

N_DIMS = 384


def main():
    print("Loading words...")
    with open(WORDS_PATH, "r", encoding="utf-8") as f:
        words = json.load(f)
    n = len(words)
    print(f"  {n} words")

    print("Loading vectors...")
    raw = np.fromfile(VECTORS_PATH, dtype=np.int8)
    expected_values = n * N_DIMS
    if raw.size != expected_values:
        raise ValueError(
            f"{VECTORS_PATH} has {raw.size:,} values; expected "
            f"{expected_values:,} for {n:,} words × {N_DIMS} dimensions"
        )
    vectors = raw.reshape(n, N_DIMS).astype(np.float32)
    print(f"  shape: {vectors.shape}")

    print("Running UMAP...")
    reducer = umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=15,
        min_dist=0.1,
        random_state=42,
        verbose=True,
    )
    coords = reducer.fit_transform(vectors)  # (n, 2) float64
    coords = coords.astype(np.float32)
    if coords.shape != (n, 2) or not np.isfinite(coords).all():
        raise RuntimeError(f"UMAP returned invalid coordinates: {coords.shape}")
    print(f"  done, coords shape: {coords.shape}")

    print(f"Saving to {OUTPUT_PATH}...")
    temp_path = f"{OUTPUT_PATH}.tmp"
    coords.tofile(temp_path)
    os.replace(temp_path, OUTPUT_PATH)
    print(f"  {coords.nbytes / 1024:.1f} KB written ({n} points, interleaved x,y float32)")


if __name__ == "__main__":
    main()
