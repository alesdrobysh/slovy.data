import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import requests

from pobach.scripts import compress_gemini_embeddings as compression
from pobach.scripts import generate_gemini_translated_embeddings as embeddings
from pobach.scripts import generate_targets as targets
from pobach.scripts import generate_umap_coords as umap_coords
from tools import validate_data
from valoshka.scripts import generate_spelling_bee as spelling_bee
from vocabulary.scripts import convert_html_dictionary
from vocabulary.scripts import convert_grammardb_to_sqlite
from vocabulary.scripts import parse_slouniki


class QuietProgress:
    def __init__(self, iterable=None, **_kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def update(self, _amount):
        pass

    def close(self):
        pass


class CompressionTests(unittest.TestCase):
    def test_small_embedding_matrix_compresses_to_unique_int8_rows(self):
        vectors = np.random.default_rng(42).standard_normal(
            (6, compression.INPUT_DIMS)
        ).astype(np.float32)
        words = ["адзін", "два", "тры", "чатыры", "пяць", "шэсць"]
        with (
            mock.patch.object(compression, "tqdm", QuietProgress),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            compressed, variance = compression.compress_embeddings(
                vectors, 3, words
            )
        self.assertEqual(compressed.shape, (6, 3))
        self.assertEqual(len(np.unique(compressed, axis=0)), len(words))
        self.assertGreater(variance, 0)

    def test_break_vector_ties_fails_if_single_step_cannot_make_unique_rows(self):
        quantized = np.zeros((4, 2), dtype=np.int8)
        normalized = np.zeros((4, 2), dtype=np.float32)

        with self.assertRaisesRegex(RuntimeError, "Could not break"):
            compression.break_vector_ties(quantized, normalized)


class UmapTests(unittest.TestCase):
    def test_coordinate_output_matches_word_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            words_path = root / "words.json"
            vectors_path = root / "vectors.bin"
            output_path = root / "coords.bin"
            words_path.write_text(json.dumps(["адзін", "два"]), encoding="utf-8")
            np.ones((2, umap_coords.N_DIMS), dtype=np.int8).tofile(
                vectors_path
            )
            reducer = mock.Mock()
            reducer.fit_transform.return_value = np.array(
                [[1.0, 2.0], [3.0, 4.0]]
            )
            with (
                mock.patch.object(
                    umap_coords, "WORDS_PATH", str(words_path)
                ),
                mock.patch.object(
                    umap_coords, "VECTORS_PATH", str(vectors_path)
                ),
                mock.patch.object(
                    umap_coords, "OUTPUT_PATH", str(output_path)
                ),
                mock.patch.object(
                    umap_coords.umap, "UMAP", return_value=reducer
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                umap_coords.main()

            coords = np.fromfile(output_path, dtype=np.float32)
            np.testing.assert_array_equal(coords, [1.0, 2.0, 3.0, 4.0])
            self.assertFalse(Path(f"{output_path}.tmp").exists())


class EmbeddingPipelineTests(unittest.TestCase):
    def test_translation_does_not_retry_permanent_client_error(self):
        response = mock.Mock(ok=False, status_code=400, text="invalid API key")
        session = mock.Mock()
        session.post.return_value = response

        with self.assertRaises(embeddings.GeminiClientError):
            embeddings.translate_batch(session, "bad-key", ["слова"])

        session.post.assert_called_once()

    def test_existing_output_recovers_common_prefix_after_partial_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "words.json").write_text(
                json.dumps(["адзін", "два"]), encoding="utf-8"
            )
            (root / "translations.json").write_text(
                json.dumps(["one"]), encoding="utf-8"
            )
            np.ones((2, embeddings.EMBEDDING_DIMS), dtype=np.float32).tofile(
                root / f"embeddings_{embeddings.EMBEDDING_DIMS}.bin"
            )

            with (
                mock.patch.dict(embeddings.PATHS, {"output_dir": str(root)}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = embeddings._load_existing_output()

            self.assertEqual(result["words"], ["адзін"])
            self.assertEqual(result["translations"], ["one"])
            self.assertEqual(len(result["embeddings"]), 1)

    def test_embedding_request_sets_dimensions_on_each_batch_request(self):
        response = mock.Mock()
        response.ok = True
        response.json.return_value = {
            "embeddings": [
                {"values": [0.0] * embeddings.EMBEDDING_DIMS}
            ]
        }
        session = mock.Mock()
        session.post.return_value = response

        result = embeddings.generate_embedding_batch(
            session, "test-key", ["word"]
        )

        self.assertEqual(len(result), 1)
        request = session.post.call_args.kwargs["json"]["requests"][0]
        self.assertEqual(request["taskType"], embeddings.EMBEDDING_TASK_TYPE)
        self.assertEqual(request["outputDimensionality"], embeddings.EMBEDDING_DIMS)
        self.assertNotIn("embedContentConfig", request)

    def test_incremental_run_preserves_filtered_word_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "output"
            checkpoint_dir = root / "checkpoint"
            output_dir.mkdir()
            (output_dir / "words.json").write_text(
                json.dumps(["слова"]), encoding="utf-8"
            )
            (output_dir / "translations.json").write_text(
                json.dumps(["word"]), encoding="utf-8"
            )
            (output_dir / "filtered_words.json").write_text(
                json.dumps(["назва"]), encoding="utf-8"
            )
            np.ones((1, embeddings.EMBEDDING_DIMS), dtype=np.float32).tofile(
                output_dir / f"embeddings_{embeddings.EMBEDDING_DIMS}.bin"
            )

            with mock.patch.dict(
                embeddings.PATHS,
                {
                    "output_dir": str(output_dir),
                    "checkpoint_dir": str(checkpoint_dir),
                },
            ):
                result = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["слова", "назва"],
                )

            self.assertEqual(result[0], ["слова"])
            self.assertEqual(result[4], ["назва"])

    def test_changed_translation_override_reprocesses_cached_word(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "output"
            checkpoint_dir = root / "checkpoint"
            output_dir.mkdir()
            (output_dir / "words.json").write_text(
                json.dumps(["спружына", "вясна"]), encoding="utf-8"
            )
            (output_dir / "translations.json").write_text(
                json.dumps(["spring", "spring"]), encoding="utf-8"
            )
            np.ones((2, embeddings.EMBEDDING_DIMS), dtype=np.float32).tofile(
                output_dir / f"embeddings_{embeddings.EMBEDDING_DIMS}.bin"
            )
            replacement = [0.0] * embeddings.EMBEDDING_DIMS
            replacement[0] = 1.0

            with (
                mock.patch.dict(
                    embeddings.PATHS,
                    {
                        "output_dir": str(output_dir),
                        "checkpoint_dir": str(checkpoint_dir),
                    },
                ),
                mock.patch.object(
                    embeddings,
                    "generate_embedding_batch",
                    return_value=[replacement],
                ) as generate_embedding_batch,
                mock.patch.object(embeddings, "tqdm", QuietProgress),
            ):
                result = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["спружына", "вясна"],
                    translation_overrides={
                        "спружына": "coiled metal mechanical spring"
                    },
                )

            self.assertEqual(result[0], ["вясна", "спружына"])
            self.assertEqual(
                result[1], ["spring", "coiled metal mechanical spring"]
            )
            generate_embedding_batch.assert_called_once_with(
                mock.ANY, "unused", ["coiled metal mechanical spring"]
            )

    def test_incremental_run_prunes_rows_removed_from_vocabulary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "output"
            checkpoint_dir = root / "checkpoint"
            output_dir.mkdir()
            (output_dir / "words.json").write_text(
                json.dumps(["слова", "старая"]), encoding="utf-8"
            )
            (output_dir / "translations.json").write_text(
                json.dumps(["word", "old"]), encoding="utf-8"
            )
            (output_dir / "filtered_words.json").write_text(
                json.dumps(["адкінутая"]), encoding="utf-8"
            )
            cached_embeddings = np.array(
                [
                    [1.0] * embeddings.EMBEDDING_DIMS,
                    [2.0] * embeddings.EMBEDDING_DIMS,
                ],
                dtype=np.float32,
            )
            cached_embeddings.tofile(
                output_dir / f"embeddings_{embeddings.EMBEDDING_DIMS}.bin"
            )

            with mock.patch.dict(
                embeddings.PATHS,
                {
                    "output_dir": str(output_dir),
                    "checkpoint_dir": str(checkpoint_dir),
                },
            ):
                result = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["слова"],
                )

            self.assertEqual(result[0], ["слова"])
            self.assertEqual(result[1], ["word"])
            self.assertEqual(len(result[2]), 1)
            np.testing.assert_array_equal(result[2][0], cached_embeddings[0])
            self.assertEqual(result[4], [])

    def test_limited_run_does_not_prune_cached_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "output"
            checkpoint_dir = root / "checkpoint"
            output_dir.mkdir()
            cached_words = ["слова", "старая"]
            (output_dir / "words.json").write_text(
                json.dumps(cached_words), encoding="utf-8"
            )
            (output_dir / "translations.json").write_text(
                json.dumps(["word", "old"]), encoding="utf-8"
            )
            (output_dir / "filtered_words.json").write_text(
                json.dumps([]), encoding="utf-8"
            )
            np.ones(
                (len(cached_words), embeddings.EMBEDDING_DIMS),
                dtype=np.float32,
            ).tofile(
                output_dir / f"embeddings_{embeddings.EMBEDDING_DIMS}.bin"
            )

            with mock.patch.dict(
                embeddings.PATHS,
                {
                    "output_dir": str(output_dir),
                    "checkpoint_dir": str(checkpoint_dir),
                },
            ):
                result = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["слова"],
                    prune_missing=False,
                )

            self.assertEqual(result[0], cached_words)

    def test_llm_filtered_words_are_not_embedded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            translate_words = mock.Mock(return_value=["__filtered__"])
            with (
                mock.patch.dict(
                    embeddings.PATHS,
                    {
                        "output_dir": str(root / "output"),
                        "checkpoint_dir": str(root / "checkpoint"),
                    },
                ),
                mock.patch.object(
                    embeddings,
                    "translate_words",
                    translate_words,
                ),
                mock.patch.object(
                    embeddings,
                    "generate_embedding_batch",
                ) as generate_embedding_batch,
                mock.patch.object(embeddings, "tqdm", QuietProgress),
            ):
                result = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["назва"],
                )
                resumed = embeddings.run_single_pass(
                    requests.Session(),
                    "unused",
                    ["назва"],
                )

            generate_embedding_batch.assert_not_called()
            translate_words.assert_called_once()
            self.assertEqual(result[0], [])
            self.assertEqual(result[4], ["назва"])
            self.assertEqual(resumed[4], ["назва"])


class TargetGenerationTests(unittest.TestCase):
    def evaluation(self, word):
        return {
            "word": word,
            "commonality": 5,
            "guessability": 5,
            "neighbor_diversity": 5,
            "specificity": 5,
            "overall_score": 5,
            "verdict": "APPROVE",
            "reasoning": "test",
        }

    def test_evaluations_are_reordered_to_candidate_order(self):
        actual = [
            self.evaluation("другое"),
            self.evaluation("першае"),
        ]
        result = targets._validate_evaluations(
            actual, ["першае", "другое"]
        )
        self.assertEqual(
            [evaluation["word"] for evaluation in result],
            ["першае", "другое"],
        )

    def test_misspelled_evaluation_word_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "word mismatch"):
            targets._validate_evaluations(
                [self.evaluation("скарбнiца")],
                ["скарбніца"],
            )

    def test_partial_batches_do_not_create_final_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            neighbors_path = output_dir / "neighbors.jsonl"
            neighbors_path.write_text(
                "\n".join(
                    json.dumps({"word": word, "neighbors": []})
                    for word in ("першае", "другое")
                ),
                encoding="utf-8",
            )
            candidates = {
                "candidates": ["першае", "другое"],
                "existing_target_flags": {},
            }
            with (
                mock.patch.dict(
                    targets.PATHS,
                    {"output_dir": str(output_dir)},
                ),
                mock.patch.dict(
                    "os.environ",
                    {"POBACH_GEMINI_API_KEY": "test"},
                    clear=True,
                ),
                mock.patch.object(
                    targets,
                    "_eval_batch_worker",
                    return_value=(0, [self.evaluation("першае")]),
                ),
                mock.patch.object(targets, "RATE_LIMIT_DELAY", 0),
                mock.patch.object(targets, "tqdm", QuietProgress),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    targets.phase3_llm_evaluation(
                        candidates,
                        str(neighbors_path),
                    )

            self.assertFalse((output_dir / "approved_targets.json").exists())
            self.assertTrue(
                (output_dir / "evaluation_checkpoint.json").exists()
            )


class SpellingBeeTests(unittest.TestCase):
    def test_default_start_date_matches_current_game_epoch(self):
        self.assertEqual(spelling_bee.DEFAULT_START_DATE, "2026-07-10")

    def test_verification_returns_false_for_invalid_letter_set(self):
        puzzle = {
            "date": "2026-07-10",
            "center": "а",
            "outer": ["б", "в", "г", "д", "е", "е"],
            "answers": ["абвгде"],
            "pangrams": ["абвгде"],
            "max_score": 13,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "puzzles.json"
            path.write_text(json.dumps([puzzle]), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                valid = spelling_bee.verify_puzzles(str(path))
        self.assertFalse(valid)

    def test_relaxed_selection_prefers_unique_letter_sets(self):
        candidates = [
            {"set_mask": mask, "center": "а", "quality": 1.0}
            for mask in (0b1111111, 0b11111110, 0b111111100)
        ]
        with (
            mock.patch.object(spelling_bee, "tqdm", QuietProgress),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            selected = spelling_bee.phase4_select_diverse(candidates, count=3)
        self.assertEqual(len({item["set_mask"] for item in selected}), 3)

    def test_wordlist_normalizes_curly_apostrophes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_path = root / "dictionary.html"
            forbidden_path = root / "forbidden.txt"
            output_dir = root / "output"
            html_path.write_text(
                '<strong class="hw">аб’е́кт</strong>',
                encoding="utf-8",
            )
            forbidden_path.write_text("", encoding="utf-8")
            with (
                mock.patch.dict(
                    spelling_bee.PATHS,
                    {
                        "dictionary_html": str(html_path),
                        "forbidden_words": str(forbidden_path),
                        "output_dir": str(output_dir),
                    },
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                words = spelling_bee.phase0_build_wordlist(force=True)
        self.assertEqual(words, ["аб'ект"])


class VocabularyNormalizationTests(unittest.TestCase):
    def test_all_source_parsers_use_the_same_apostrophe(self):
        self.assertEqual(parse_slouniki.normalize_headword("АБ’Е́КТ"), "аб'ект")
        self.assertEqual(embeddings.normalize_headword("АБʼЕ́КТ"), "аб'ект")
        self.assertEqual(convert_html_dictionary.clean_headword("АБ’Е́КТ"), "аб'ект")


class DatabaseConversionSafetyTests(unittest.TestCase):
    def make_existing_cache(self, root: Path, name: str):
        scripts_dir = root / "vocabulary" / "scripts"
        data_dir = root / "vocabulary" / "data"
        scripts_dir.mkdir(parents=True)
        data_dir.mkdir(parents=True)
        database_path = data_dir / name
        database_path.write_bytes(b"existing-cache")
        return scripts_dir / "converter.py", database_path

    def test_missing_grammardb_source_preserves_existing_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fake_file, database_path = self.make_existing_cache(
                Path(temp_dir), "grammardb.sqlite3"
            )
            with mock.patch.object(
                convert_grammardb_to_sqlite, "__file__", str(fake_file)
            ):
                with self.assertRaises(FileNotFoundError):
                    convert_grammardb_to_sqlite.main()
            self.assertEqual(database_path.read_bytes(), b"existing-cache")

    def test_missing_html_source_preserves_existing_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fake_file, database_path = self.make_existing_cache(
                Path(temp_dir), "dictionary.sqlite3"
            )
            with mock.patch.object(
                convert_html_dictionary, "__file__", str(fake_file)
            ):
                with self.assertRaises(FileNotFoundError):
                    convert_html_dictionary.main()
            self.assertEqual(database_path.read_bytes(), b"existing-cache")


class VersionedDataValidationTests(unittest.TestCase):
    def make_fixture(self, root: Path):
        pobach_data = root / "pobach" / "data"
        valoshka_data = root / "valoshka" / "data"
        pobach_data.mkdir(parents=True)
        valoshka_data.mkdir(parents=True)

        words = [f"слова{i}" for i in range(1000)]
        (pobach_data / "words.json").write_text(
            json.dumps(words), encoding="utf-8"
        )
        (pobach_data / "vectors.bin").write_bytes(
            bytes([1]) * (len(words) * validate_data.VEC_DIMS)
        )
        (pobach_data / "targets.json").write_text(
            json.dumps({"history": {"0": words[0]}, "pool": [words[1]]}),
            encoding="utf-8",
        )

        first_date = date(2026, 7, 10)
        puzzles = []
        for index in range(validate_data.EXPECTED_PUZZLES):
            puzzles.append(
                {
                    "date": (first_date + timedelta(days=index)).isoformat(),
                    "center": "а",
                    "outer": ["б", "в", "г", "д", "е", "ж"],
                    "answers": ["абвгдеж"],
                    "pangrams": ["абвгдеж"],
                    "max_score": 14,
                }
            )
        puzzles_path = valoshka_data / "puzzles.json"
        puzzles_path.write_text(json.dumps(puzzles), encoding="utf-8")
        return pobach_data, valoshka_data, puzzles_path

    def run_validator(self, pobach_data: Path, valoshka_data: Path):
        with (
            mock.patch.object(validate_data, "POBACH_DATA", pobach_data),
            mock.patch.object(validate_data, "VALOSHKA_DATA", valoshka_data),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return validate_data.main()

    def test_valid_fixture_passes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pobach_data, valoshka_data, _ = self.make_fixture(Path(temp_dir))
            self.assertEqual(
                self.run_validator(pobach_data, valoshka_data),
                0,
            )

    def test_history_word_in_future_pool_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pobach_data, valoshka_data, _ = self.make_fixture(Path(temp_dir))
            path = pobach_data / "targets.json"
            targets = json.loads(path.read_text(encoding="utf-8"))
            targets["pool"].append(targets["history"]["0"])
            path.write_text(json.dumps(targets), encoding="utf-8")
            self.assertEqual(self.run_validator(pobach_data, valoshka_data), 1)

    def test_impossible_calendar_date_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pobach_data, valoshka_data, puzzles_path = self.make_fixture(
                Path(temp_dir)
            )
            puzzles = json.loads(puzzles_path.read_text(encoding="utf-8"))
            puzzles[0]["date"] = "2026-02-30"
            puzzles_path.write_text(json.dumps(puzzles), encoding="utf-8")
            self.assertEqual(
                self.run_validator(pobach_data, valoshka_data),
                1,
            )


if __name__ == "__main__":
    unittest.main()
