#!/usr/bin/env python3
"""
Compress Gemini 768-dim embeddings for deployment:
- Version A: 128 dims Int8 (~14 MB total) - recommended for deployment
- Version B: 256 dims Int8 (~26 MB total)
- Version C: 384 dims Int8 (~39 MB total)
- Version D: 512 dims Int8 (~51 MB total) - maximum for the 50 MB limit

All versions use PCA + L2 normalization + Int8 quantization.
"""

import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from tqdm import tqdm

PATHS = {
    "input_dir": "output/gemini_translated",
    "output_base": "output/gemini_translated_compressed",
}

# Available versions
VERSIONS = {
    "128": {"dimensions": 128, "desc": "Малы памер, добрая якасць (~14 MB)"},
    "256": {"dimensions": 256, "desc": "Сярэдні памер, лепшая якасць (~26 MB)"},
    "384": {"dimensions": 384, "desc": "Вялікі памер, высокая якасць (~39 MB)"},
    "512": {"dimensions": 512, "desc": "Максімум для 50 MB (~51 MB)"},
}

INPUT_DIMS = 768

JITTER_SEED = 42
JITTER_EPSILON = 0.008  # ~0.8% of unit sphere radius, negligible semantic distortion


def load_gemini_embeddings():
    """Load 768-dim Gemini embeddings from binary file"""
    print(f"📂 Загрузка Gemini embeddings з {PATHS['input_dir']}...")

    # Load words
    words_path = os.path.join(PATHS["input_dir"], "words.json")
    with open(words_path, "r", encoding="utf-8") as f:
        words = json.load(f)
    if not isinstance(words, list) or not all(isinstance(word, str) for word in words):
        raise ValueError(f"{words_path} must contain a JSON array of strings")
    if len(words) != len(set(words)):
        raise ValueError(f"{words_path} contains duplicate words")

    # Load embeddings (Float32, 768 dims)
    embeddings_path = os.path.join(PATHS["input_dir"], f"embeddings_{INPUT_DIMS}.bin")

    if not os.path.exists(embeddings_path):
        print(f"❌ Памылка: Файл {embeddings_path} не знойдзены!")
        print(f"   Спачатку згенеруйце Gemini embeddings:")
        print("   make embed")
        sys.exit(1)

    raw = np.fromfile(embeddings_path, dtype=np.float32)
    if raw.size % INPUT_DIMS:
        raise ValueError(
            f"{embeddings_path} contains {raw.size:,} float32 values, "
            f"which is not divisible by {INPUT_DIMS}"
        )
    embeddings = raw.reshape(-1, INPUT_DIMS)
    if len(embeddings) != len(words):
        raise ValueError(
            f"Input count mismatch: {len(words):,} words but "
            f"{len(embeddings):,} embeddings"
        )

    print(f"   ✅ Загружана {len(words):,} embeddings ({INPUT_DIMS}D)")
    print(f"   Shape: {embeddings.shape}")

    # Verify L2 normalization
    norms = np.linalg.norm(embeddings, axis=1)
    avg_norm = np.mean(norms)
    print(f"   📊 Сярэдняя L2 норма: {avg_norm:.6f} (павінна быць ~1.0)")

    return words, embeddings


def normalize_vectors(vectors):
    """Apply L2 normalization"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # Avoid division by zero
    return vectors / norms


def quantize_int8(vectors):
    """Quantize Float32 to Int8 (range: -127 to 127)"""
    # Clamp to [-1, 1] and scale to [-127, 127]
    clamped = np.clip(vectors, -1, 1)
    quantized = np.round(clamped * 127).astype(np.int8)
    return quantized


MORPH_THRESHOLD = 0.5  # minimum normalized Levenshtein similarity to trigger spread
COS_THRESHOLD = 0.7  # minimum cosine similarity (only spread if semantically close)
SPREAD_FACTOR = 0.1  # max displacement magnitude


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein distance between two strings (space-optimized DP)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        curr = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[len(b)]


def apply_morphological_spread(vectors, words):
    """Push apart morphologically similar words that are too close in embedding space.

    Groups words by 3-character prefix, then uses vectorized cosine similarity
    (matrix multiply) to cheaply find close pairs before computing Levenshtein
    only on those candidates.
    """
    n_words, n_dims = vectors.shape
    result = vectors.copy()

    # Group word indices by 3-char prefix
    prefix_groups = {}
    for i, word in enumerate(words):
        prefix = word[:3] if len(word) >= 3 else word
        if prefix not in prefix_groups:
            prefix_groups[prefix] = []
        prefix_groups[prefix].append(i)

    multi_groups = [(p, idx) for p, idx in prefix_groups.items() if len(idx) >= 2]
    total_candidates = 0

    n_pairs_spread = 0
    total_displacement = 0.0

    for group_num, (prefix, indices) in enumerate(
        tqdm(multi_groups, desc="   Morph spread", unit="grp")
    ):
        idx_arr = np.array(indices)
        group_vecs = result[idx_arr]

        # Vectorized cosine similarity matrix (group_size x group_size)
        cos_matrix = group_vecs @ group_vecs.T

        # Find pairs above cosine threshold (upper triangle only)
        rows, cols = np.where(np.triu(cos_matrix > COS_THRESHOLD, k=1))
        total_candidates += len(rows)

        # Only compute Levenshtein for cosine-close pairs
        for r, c in zip(rows, cols):
            i, j = indices[r], indices[c]
            w_a, w_b = words[i], words[j]

            max_len = max(len(w_a), len(w_b))
            morph_sim = 1.0 - levenshtein_distance(w_a, w_b) / max_len

            if morph_sim <= MORPH_THRESHOLD:
                continue

            # Compute repulsion
            direction = result[i] - result[j]
            dir_norm = np.linalg.norm(direction)
            if dir_norm < 1e-10:
                rng = np.random.default_rng(seed=i * 100003 + j)
                direction = rng.standard_normal(n_dims).astype(np.float32)
                dir_norm = np.linalg.norm(direction)
            direction /= dir_norm

            strength = (
                SPREAD_FACTOR * (morph_sim - MORPH_THRESHOLD) / (1.0 - MORPH_THRESHOLD)
            )

            result[i] += strength * direction
            result[j] -= strength * direction

            n_pairs_spread += 1
            total_displacement += strength

    # Re-normalize all vectors
    result = normalize_vectors(result)

    print(f"   📊 Cosine candidates: {total_candidates:,}, spread: {n_pairs_spread:,}")
    if n_pairs_spread > 0:
        avg_disp = total_displacement / n_pairs_spread
        print(
            f"   ✅ Spread {n_pairs_spread} morphological pairs (avg displacement: {avg_disp:.4f})"
        )
    else:
        print(f"   ✅ No morphological pairs needed spreading")

    return result


def add_float_jitter(vectors):
    """Add small deterministic jitter to break duplicate float vectors.

    Many Belarusian words share identical English translations, producing
    identical embeddings. This adds a tiny random displacement to each
    vector in a duplicate group so that subsequent Int8 quantization
    yields unique vectors naturally across ~39 dimensions.
    """
    n_words, n_dims = vectors.shape

    # Group vectors by identity
    groups = {}
    for i in range(n_words):
        key = vectors[i].tobytes()
        if key not in groups:
            groups[key] = []
        groups[key].append(i)

    duplicate_groups = {k: v for k, v in groups.items() if len(v) > 1}
    n_groups = len(duplicate_groups)
    total_jittered = sum(len(indices) for indices in duplicate_groups.values())
    group_sizes = [len(indices) for indices in duplicate_groups.values()]

    if n_groups == 0:
        print(f"   ✅ No duplicate float vectors found")
        return vectors

    print(f"   📊 Found {n_groups} duplicate groups ({total_jittered:,} words)")
    print(
        f"      Group sizes: min={min(group_sizes)}, max={max(group_sizes)}, "
        f"median={sorted(group_sizes)[len(group_sizes) // 2]}"
    )

    result = vectors.copy()

    for indices in duplicate_groups.values():
        for idx in indices:
            rng = np.random.default_rng(seed=JITTER_SEED + idx)
            delta = rng.standard_normal(n_dims).astype(np.float32)
            delta /= np.linalg.norm(delta)
            result[idx] += JITTER_EPSILON * delta

    # Re-normalize all vectors
    result = normalize_vectors(result)

    print(f"   ✅ Jittered {total_jittered:,} words (epsilon={JITTER_EPSILON})")
    return result


def break_vector_ties(quantized, normalized_float):
    """Ensure no two Int8 vectors are identical by adding minimal perturbation.

    For each duplicate, finds the dimension with the largest quantization
    residual (where rounding lost the most information) and adjusts that
    component by ±1 in the direction of the residual. The result is a
    vector that is as close to the original float embedding as possible
    while being unique in Int8 space.
    """
    n_words = quantized.shape[0]
    result = quantized.copy()

    seen = set()
    n_fixed = 0
    unresolved = []

    for i in range(n_words):
        key = tuple(result[i])
        if key not in seen:
            seen.add(key)
            continue

        # This vector is a duplicate — perturb it
        n_fixed += 1
        float_vec = normalized_float[i]
        int_vec = result[i].astype(np.float64)

        # Residuals: how much precision was lost in quantization
        residuals = float_vec * 127 - int_vec

        # Try dimensions with largest residual first
        dim_order = np.argsort(-np.abs(residuals))

        fixed = False
        for dim in dim_order:
            delta = 1 if residuals[dim] > 0 else -1
            new_val = int(result[i, dim]) + delta
            if -127 <= new_val <= 127:
                old_val = result[i, dim]
                result[i, dim] = np.int8(new_val)
                new_key = tuple(result[i])
                if new_key not in seen:
                    seen.add(new_key)
                    fixed = True
                    break
                # Revert and try next dimension
                result[i, dim] = old_val

        if not fixed:
            unresolved.append(i)

    if unresolved:
        raise RuntimeError(
            f"Could not break {len(unresolved)} vector tie(s), "
            f"including word indices {unresolved[:10]}"
        )
    if n_fixed:
        print(f"   🔧 Fixed {n_fixed} duplicate vectors (±1 in best dimension)")
    else:
        print(f"   ✅ No duplicate vectors found")

    return result


def compress_embeddings(embeddings, target_dims, words=None):
    """PCA + Normalize + Morphological Spread + Quantize + Deduplicate pipeline"""
    if embeddings.ndim != 2 or embeddings.shape[1] != INPUT_DIMS:
        raise ValueError(
            f"Expected an (n, {INPUT_DIMS}) embedding matrix, got {embeddings.shape}"
        )
    if target_dims > min(embeddings.shape):
        raise ValueError(
            f"PCA target {target_dims} exceeds min(input shape)={min(embeddings.shape)}"
        )
    if words is not None and len(words) != len(embeddings):
        raise ValueError(
            f"Word/vector count mismatch: {len(words)} words, "
            f"{len(embeddings)} vectors"
        )
    print(f"   📉 PCA: {INPUT_DIMS} → {target_dims} dimensions...")

    pca = PCA(n_components=target_dims)
    compressed = pca.fit_transform(embeddings)

    variance_retained = np.sum(pca.explained_variance_ratio_)
    print(f"   ✅ Variance retained: {variance_retained * 100:.2f}%")

    print(f"   ⚖️  L2 normalization...")
    normalized = normalize_vectors(compressed)

    if words is not None:
        print(f"   🔀 Applying morphological spread...")
        normalized = apply_morphological_spread(normalized, words)

    print(f"   🎲 Adding float-space jitter...")
    jittered = add_float_jitter(normalized)

    print(f"   💾 Quantization to Int8...")
    quantized = quantize_int8(jittered)

    print(f"   🎯 Breaking vector ties (safety net)...")
    quantized = break_vector_ties(quantized, jittered)

    return quantized, variance_retained


def create_version(version_dims, words, embeddings):
    """Create compressed version"""
    output_dir = os.path.join(PATHS["output_base"], f"{version_dims}d")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n🔧 Стварэнне версіі {version_dims}D...")

    # Compress
    vectors, variance = compress_embeddings(embeddings, version_dims, words)

    # Save vectors.bin
    vectors_path = os.path.join(output_dir, "vectors.bin")
    vectors.tofile(vectors_path)
    vectors_size_mb = os.path.getsize(vectors_path) / (1024 * 1024)
    print(f"   💾 Saved: vectors.bin ({vectors_size_mb:.2f} MB)")

    # Save words.json
    words_path = os.path.join(output_dir, "words.json")
    with open(words_path, "w", encoding="utf-8") as f:
        json.dump(words, f, ensure_ascii=False, indent=2)
    words_size_mb = os.path.getsize(words_path) / (1024 * 1024)
    print(f"   💾 Saved: words.json ({words_size_mb:.2f} MB)")

    # Total size
    total_size_mb = vectors_size_mb + words_size_mb
    print(f"   📦 Агульны памер: {total_size_mb:.2f} MB")

    if total_size_mb <= 50:
        print(f"   ✅ Умяшчаецца ў 50 MB!")
    else:
        print(f"   ⚠️  Перавышае 50 MB")

    return {
        "dimensions": version_dims,
        "variance": variance,
        "vectors_size_mb": vectors_size_mb,
        "words_size_mb": words_size_mb,
        "total_size_mb": total_size_mb,
        "output_dir": output_dir,
    }


def main():
    print("🚀 Кампрэсія Gemini Embeddings для Дэплою")
    print("=" * 60)

    # Parse command line arguments
    if len(sys.argv) > 1:
        # Specific version requested
        requested = sys.argv[1]
        if requested not in VERSIONS:
            print(f"❌ Памылка: невядомая версія '{requested}'")
            print(f"\nДаступныя версіі:")
            for key, val in VERSIONS.items():
                print(f"  {key}d: {val['desc']}")
            sys.exit(1)

        versions_to_create = [requested]
    else:
        # Default: create only 128d (recommended for deploy)
        versions_to_create = ["128"]
        print("ℹ️  Стварэнне версіі па змаўчанні: 128d (рэкамендавана)")
        print(
            "   Для іншых версій: python scripts/compress_gemini_embeddings.py <128|256|384|512>"
        )
        print()

    # Load embeddings
    words, embeddings = load_gemini_embeddings()

    # Create versions
    results = []
    for version_key in versions_to_create:
        dims = VERSIONS[version_key]["dimensions"]
        result = create_version(dims, words, embeddings)
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("✅ Кампрэсія завершана!")
    print("\nСтвораныя версіі:")
    for result in results:
        print(f"\n  📁 {result['output_dir']}/")
        print(f"     Вымярэнні: {result['dimensions']}D Int8")
        print(f"     Variance: {result['variance'] * 100:.2f}%")
        print(f"     Памер: {result['total_size_mb']:.2f} MB")

    print("\n📋 Наступныя крокі:")
    if len(results) == 1:
        print("   1. Праверыць вынік: make check WORD=слова")
        print("   2. Апублікаваць абодва наборы даных: make publish")
        print("   3. Разгарнуць наўмысна: make deploy GAME_DIR=../slovy.games")
    else:
        print("   1. Выберыце версію для дэплою (рэкамендуецца 128d)")
        print("   2. Тэставайце якасць у CLI гульні")
        print("   3. Капіруйце ў game-ui/src/data/")


if __name__ == "__main__":
    main()
