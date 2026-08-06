#!/usr/bin/env python3
"""
Convert Belarusian GrammarDB XML files to normalized SQLite3 database.

This script processes ~315,000 paradigms from 19 XML files into a queryable
SQLite database with proper stress position extraction and normalization.
"""

import sqlite3
import xml.etree.ElementTree as ET
import glob
import os
from pathlib import Path

# Try to import tqdm, fallback to simple progress if not available
try:
    from tqdm import tqdm
except ImportError:
    print("Note: tqdm not installed, progress bars disabled")
    print("      Install with: pip3 install --break-system-packages tqdm\n")
    def tqdm(iterable, desc=None, leave=True):
        """Fallback progress indicator when tqdm is not available."""
        if desc:
            print(f"{desc}...")
        return iterable


def extract_stress(text):
    """
    Extract stress position and clean text from text with + marker.

    Args:
        text: String with optional + stress marker (e.g., "ааспо+ра")

    Returns:
        tuple: (clean_text, stress_position)
               stress_position is 0-indexed position before stressed vowel,
               or None if no stress marker present

    Examples:
        >>> extract_stress("ааспо+ра")
        ("ааспора", 5)
        >>> extract_stress("дом")
        ("дом", None)
    """
    if '+' not in text:
        return text, None

    stress_pos = text.index('+')
    clean_text = text.replace('+', '')
    return clean_text, stress_pos


def create_database(db_path):
    """Create SQLite database with schema and indexes."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Enable WAL mode for better concurrent access
    cursor.execute("PRAGMA journal_mode=WAL")

    # Performance settings for bulk inserts
    cursor.execute("PRAGMA synchronous=OFF")
    cursor.execute("PRAGMA cache_size=100000")
    cursor.execute("PRAGMA temp_store=MEMORY")

    # Create tables
    cursor.execute("""
        CREATE TABLE paradigms (
            pdg_id INTEGER PRIMARY KEY,
            lemma TEXT NOT NULL,
            lemma_clean TEXT NOT NULL,
            stress_position INTEGER,
            tag TEXT NOT NULL,
            comment TEXT,
            source_file TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pdg_id INTEGER NOT NULL,
            note_text TEXT NOT NULL,
            FOREIGN KEY (pdg_id) REFERENCES paradigms(pdg_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE variants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pdg_id INTEGER NOT NULL,
            variant_id TEXT NOT NULL,
            lemma TEXT NOT NULL,
            lemma_clean TEXT NOT NULL,
            stress_position INTEGER,
            slouniki TEXT,
            pravapis TEXT,
            prystauki TEXT,
            FOREIGN KEY (pdg_id) REFERENCES paradigms(pdg_id),
            UNIQUE(pdg_id, variant_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE forms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            variant_id INTEGER NOT NULL,
            form_tag TEXT NOT NULL,
            form_text TEXT NOT NULL,
            form_text_clean TEXT NOT NULL,
            stress_position INTEGER,
            slouniki TEXT,
            FOREIGN KEY (variant_id) REFERENCES variants(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE spellchecker_words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word TEXT NOT NULL UNIQUE,
            word_stressed TEXT
        )
    """)

    conn.commit()
    return conn


def create_indexes(conn):
    """Create indexes after data is loaded for better performance."""
    cursor = conn.cursor()

    print("\nCreating indexes...")
    indexes = [
        "CREATE INDEX idx_paradigms_lemma_clean ON paradigms(lemma_clean)",
        "CREATE INDEX idx_paradigms_tag ON paradigms(tag)",
        "CREATE INDEX idx_paradigms_stress ON paradigms(stress_position)",
        "CREATE INDEX idx_variants_pdg_id ON variants(pdg_id)",
        "CREATE INDEX idx_variants_lemma_clean ON variants(lemma_clean)",
        "CREATE INDEX idx_forms_variant_id ON forms(variant_id)",
        "CREATE INDEX idx_forms_form_text_clean ON forms(form_text_clean)",
        "CREATE INDEX idx_forms_form_tag ON forms(form_tag)",
        "CREATE INDEX idx_spellchecker_word ON spellchecker_words(word)"
    ]

    for idx_sql in tqdm(indexes, desc="Creating indexes"):
        cursor.execute(idx_sql)

    conn.commit()


def process_xml_file(conn, xml_path):
    """Process a single XML file and insert data into database."""
    cursor = conn.cursor()
    source_file = os.path.basename(xml_path)

    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    paradigms = root.findall('.//Paradigm')

    batch_size = 1000
    batch_count = 0

    for paradigm in tqdm(paradigms, desc=f"Processing {source_file}", leave=False):
        pdg_id = int(paradigm.get('pdgId'))
        lemma = paradigm.get('lemma', '')
        tag = paradigm.get('tag', '')
        comment = paradigm.get('comment', '')

        lemma_clean, stress_pos = extract_stress(lemma)

        # Insert paradigm
        cursor.execute("""
            INSERT INTO paradigms (pdg_id, lemma, lemma_clean, stress_position, tag, comment, source_file)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (pdg_id, lemma, lemma_clean, stress_pos, tag, comment, source_file))

        # Insert note if exists
        note_elem = paradigm.find('Note')
        if note_elem is not None and note_elem.text:
            cursor.execute("""
                INSERT INTO notes (pdg_id, note_text)
                VALUES (?, ?)
            """, (pdg_id, note_elem.text.strip()))

        # Process variants
        for variant in paradigm.findall('Variant'):
            variant_id = variant.get('id', '')
            variant_lemma = variant.get('lemma', lemma)
            slouniki = variant.get('slouniki', '')
            pravapis = variant.get('pravapis', '')
            prystauki = variant.get('prystauki', '')

            variant_lemma_clean, variant_stress_pos = extract_stress(variant_lemma)

            cursor.execute("""
                INSERT INTO variants (pdg_id, variant_id, lemma, lemma_clean, stress_position, slouniki, pravapis, prystauki)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (pdg_id, variant_id, variant_lemma, variant_lemma_clean, variant_stress_pos, slouniki, pravapis, prystauki))

            db_variant_id = cursor.lastrowid

            # Process forms
            for form in variant.findall('Form'):
                form_tag = form.get('tag', '')
                form_text = form.text or ''
                form_slouniki = form.get('slouniki', '')

                form_text_clean, form_stress_pos = extract_stress(form_text)

                cursor.execute("""
                    INSERT INTO forms (variant_id, form_tag, form_text, form_text_clean, stress_position, slouniki)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (db_variant_id, form_tag, form_text, form_text_clean, form_stress_pos, form_slouniki))

        batch_count += 1
        if batch_count >= batch_size:
            conn.commit()
            batch_count = 0

    # Final commit for remaining records
    conn.commit()


def process_spellchecker(conn, grammardb_dir):
    """Load spellchecker word lists."""
    cursor = conn.cursor()

    spellchecker_dir = os.path.join(grammardb_dir, 'spellchecker')
    words_file = os.path.join(spellchecker_dir, 'slovy-2008.txt')
    stressed_file = os.path.join(spellchecker_dir, 'slovy-2008-stress.txt')

    # Read unstressed words
    words = {}
    if os.path.exists(words_file):
        print(f"\nLoading spellchecker words from {words_file}...")
        with open(words_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Reading words"):
                word = line.strip()
                if word:
                    words[word] = None

    # Read stressed words and match
    if os.path.exists(stressed_file):
        print(f"Loading stressed variants from {stressed_file}...")
        with open(stressed_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Reading stressed words"):
                word_stressed = line.strip()
                if word_stressed:
                    # Remove stress marker to get base form
                    word_clean, _ = extract_stress(word_stressed)
                    if word_clean in words:
                        words[word_clean] = word_stressed
                    else:
                        # Add stressed word even if not in base list
                        words[word_clean] = word_stressed

    # Insert into database
    print("Inserting spellchecker words into database...")
    for word, word_stressed in tqdm(words.items(), desc="Inserting words"):
        cursor.execute("""
            INSERT OR IGNORE INTO spellchecker_words (word, word_stressed)
            VALUES (?, ?)
        """, (word, word_stressed))

    conn.commit()


def print_statistics(conn):
    """Print database statistics."""
    cursor = conn.cursor()

    print("\n" + "="*60)
    print("DATABASE STATISTICS")
    print("="*60)

    tables = ['paradigms', 'variants', 'forms', 'notes', 'spellchecker_words']
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count = cursor.fetchone()[0]
        print(f"{table:.<30} {count:>10,}")

    # Part of speech distribution
    print("\n" + "-"*60)
    print("PARADIGMS BY PART OF SPEECH")
    print("-"*60)
    cursor.execute("""
        SELECT SUBSTR(tag, 1, 1) as pos, COUNT(*) as count
        FROM paradigms
        GROUP BY pos
        ORDER BY count DESC
    """)
    for pos, count in cursor.fetchall():
        print(f"{pos:.<30} {count:>10,}")

    # Stress statistics
    print("\n" + "-"*60)
    print("STRESS MARKER STATISTICS")
    print("-"*60)
    cursor.execute("""
        SELECT
            SUM(CASE WHEN stress_position IS NOT NULL THEN 1 ELSE 0 END) as with_stress,
            SUM(CASE WHEN stress_position IS NULL THEN 1 ELSE 0 END) as without_stress
        FROM forms
    """)
    with_stress, without_stress = cursor.fetchone()
    total = with_stress + without_stress
    if total:
        print(f"Forms with stress markers:    {with_stress:>10,} ({100*with_stress/total:.1f}%)")
        print(f"Forms without stress markers: {without_stress:>10,} ({100*without_stress/total:.1f}%)")
    else:
        print("Forms with stress markers:             0")
        print("Forms without stress markers:          0")

    print("="*60 + "\n")


def main():
    """Main entry point."""
    # Paths
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent.parent
    data_dir = repo_root / 'vocabulary' / 'data'
    grammardb_dir = repo_root / 'sources' / 'grammardb'
    db_path = data_dir / 'grammardb.sqlite3'
    temp_db_path = data_dir / 'grammardb.sqlite3.tmp'

    # Validate the external source before touching the expensive existing cache.
    xml_files = sorted(glob.glob(str(grammardb_dir / '*.xml')))
    if not xml_files:
        raise FileNotFoundError(
            f"No GrammarDB XML files found in {grammardb_dir}. "
            "Install a release as described in README.md."
        )

    # Create data directory if needed
    data_dir.mkdir(parents=True, exist_ok=True)

    for stale_path in (
        temp_db_path,
        Path(f"{temp_db_path}-wal"),
        Path(f"{temp_db_path}-shm"),
    ):
        stale_path.unlink(missing_ok=True)

    print(f"Building temporary database: {temp_db_path}")
    print(f"Source directory: {grammardb_dir}")
    print()

    conn = create_database(str(temp_db_path))

    try:
        print(f"Found {len(xml_files)} XML files to process\n")

        for xml_file in xml_files:
            process_xml_file(conn, xml_file)

        # Process spellchecker
        process_spellchecker(conn, str(grammardb_dir))

        # Create indexes
        create_indexes(conn)

        # Re-enable synchronous mode
        cursor = conn.cursor()
        cursor.execute("PRAGMA synchronous=FULL")

        # Optimize database
        print("\nOptimizing database (VACUUM)...")
        cursor.execute("VACUUM")

        print("Updating query planner statistics (ANALYZE)...")
        cursor.execute("ANALYZE")

        # Print statistics
        print_statistics(conn)

        # Integrity check
        print("Running integrity check...")
        cursor.execute("PRAGMA integrity_check")
        result = cursor.fetchone()[0]
        if result != 'ok':
            raise RuntimeError(f"Database integrity check failed: {result}")
        print("✓ Database integrity check passed")

        # Checkpoint the temporary WAL before the atomic replacement.
        conn.commit()
        cursor.execute("PRAGMA journal_mode=DELETE").fetchone()
    except Exception:
        conn.close()
        raise

    conn.close()
    temp_db_path.replace(db_path)

    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"\nDatabase created successfully: {db_path}")
    print(f"Final size: {db_size_mb:.1f} MB")


if __name__ == '__main__':
    main()
