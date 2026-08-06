import sqlite3
from pathlib import Path

from bs4 import BeautifulSoup


def extract_stress(text):
    """Extract stress position and clean text from text with + marker."""
    if "+" not in text:
        return text, None
    stress_pos = text.index("+")
    clean_text = text.replace("+", "")
    return clean_text, stress_pos


def clean_headword(text):
    """Normalize stress marks, apostrophes, and compatibility characters."""
    # Remove stress markers
    clean = text.replace("+", "")

    # Handle Belarusian-specific diacritics
    # Remove combining acute accent (U+0301) - stress mark in Unicode
    clean = clean.replace("\u0301", "")  # Unicode combining acute accent

    # Normalize apostrophe variants without removing this Belarusian letter mark.
    clean = (
        clean.replace("’", "'").replace("ʼ", "'").replace("`", "'").lower()
    )

    # Normalize Belarusian characters
    diacritic_mapping = {
        # "ё": "е",  # Yo to e
        # "ў": "у",  # Short u to u
        "ґ": "г",  # Ghe with upturn to plain g
    }

    for diacritic, replacement in diacritic_mapping.items():
        clean = clean.replace(diacritic, replacement)

    return clean


def create_dictionary_database(db_path):
    """Create SQLite database for dictionary entries."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=OFF")
    cursor.execute("PRAGMA cache_size=100000")
    cursor.execute("PRAGMA temp_store=MEMORY")

    cursor.execute("""
        CREATE TABLE dictionary_entries (
            id INTEGER PRIMARY KEY,
            headword TEXT NOT NULL,
            headword_clean TEXT NOT NULL,
            stress_position INTEGER,
            part_of_speech TEXT,
            grammar_info TEXT,
            definition TEXT,
            examples TEXT,
            etymology TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE examples (
            id INTEGER PRIMARY KEY,
            entry_id INTEGER NOT NULL,
            example_text TEXT NOT NULL,
            FOREIGN KEY (entry_id) REFERENCES dictionary_entries(id)
        )
    """)

    cursor.execute("""
        CREATE INDEX idx_entries_headword ON dictionary_entries(headword)
    """)
    cursor.execute("""
        CREATE INDEX idx_entries_headword_clean ON dictionary_entries(headword_clean)
    """)
    cursor.execute("""
        CREATE INDEX idx_entries_pos ON dictionary_entries(part_of_speech)
    """)

    conn.commit()
    return conn


def parse_html_dictionary(html_path):
    """Parse the Belarusian dictionary HTML file."""
    with open(html_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    entries = []
    current_entry = None
    current_examples = []

    for element in soup.find_all(["p", "hr"]):
        if element.name == "hr":
            if current_entry:
                if current_examples:
                    current_entry["examples"] = "|".join(current_examples)
                entries.append(current_entry)
                current_examples = []
            current_entry = None
            continue

        headword_elem = element.find("strong", class_="hw")
        if headword_elem:
            if current_entry:
                if current_examples:
                    current_entry["examples"] = "|".join(current_examples)
                entries.append(current_entry)
                current_examples = []

            headword = headword_elem.get_text(strip=True)
            headword_clean, stress_pos = extract_stress(headword)
            # Remove all diacritics for clean version
            headword_clean = clean_headword(headword_clean)

            pos_and_grammar = []
            for abbr in element.find_all(["v-abbr", "i"]):
                if abbr.get_text(strip=True):
                    pos_and_grammar.append(abbr.get_text(strip=True))

            current_entry = {
                "headword": headword,
                "headword_clean": headword_clean,
                "stress_position": stress_pos,
                "part_of_speech": "|".join(pos_and_grammar)
                if pos_and_grammar
                else None,
                "definition": "",
                "examples": None,
                "etymology": None,
            }
        elif current_entry:
            text = element.get_text(strip=True)
            if not text:
                continue

            if element.find("v-ex"):
                current_examples.append(text)
            elif "◊" in text or "○" in text:
                current_entry["etymology"] = text
            elif text.startswith(("1.", "2.", "3.", "4.", "5.")):
                current_entry["definition"] = text
            elif element.find_parent("p") and not element.find(
                ["strong", "v-abbr", "v-ex"]
            ):
                current_entry["definition"] += " " + text

    if current_entry:
        if current_examples:
            current_entry["examples"] = "|".join(current_examples)
        entries.append(current_entry)

    return entries


def insert_entries(conn, entries):
    """Insert dictionary entries into database."""
    cursor = conn.cursor()

    for entry in entries:
        cursor.execute(
            """
            INSERT INTO dictionary_entries (
                headword, headword_clean, stress_position,
                part_of_speech, definition, examples, etymology
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                entry["headword"],
                entry["headword_clean"],
                entry["stress_position"],
                entry["part_of_speech"],
                entry["definition"],
                entry["examples"],
                entry["etymology"],
            ),
        )

        if entry["examples"]:
            entry_id = cursor.lastrowid
            examples = entry["examples"].split("|")
            for example in examples:
                if example.strip():
                    cursor.execute(
                        """
                        INSERT INTO examples (entry_id, example_text)
                        VALUES (?, ?)
                    """,
                        (entry_id, example),
                    )

    conn.commit()


def main():
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent.parent
    data_dir = repo_root / "vocabulary" / "data"
    db_path = data_dir / "dictionary.sqlite3"
    temp_db_path = data_dir / "dictionary.sqlite3.tmp"
    html_path = repo_root / "sources" / "slouniki" / "tsblm2022" / "tsblm2022.html"

    if not html_path.is_file():
        raise FileNotFoundError(f"Dictionary source not found: {html_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    for stale_path in (
        temp_db_path,
        Path(f"{temp_db_path}-wal"),
        Path(f"{temp_db_path}-shm"),
    ):
        stale_path.unlink(missing_ok=True)

    print(f"Building temporary database: {temp_db_path}")
    conn = create_dictionary_database(temp_db_path)

    try:
        print("Parsing HTML dictionary...")
        entries = parse_html_dictionary(html_path)
        print(f"Found {len(entries)} dictionary entries")
        if not entries:
            raise RuntimeError(f"No dictionary entries found in {html_path}")

        print("Inserting entries into database...")
        insert_entries(conn, entries)

        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM dictionary_entries")
        count = cursor.fetchone()[0]
        print(f"Successfully inserted {count} dictionary entries")

        cursor.execute("PRAGMA synchronous=FULL")
        cursor.execute("VACUUM")
        integrity = cursor.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"Database integrity check failed: {integrity}")
        conn.commit()
        cursor.execute("PRAGMA journal_mode=DELETE").fetchone()
    except Exception:
        conn.close()
        raise

    conn.close()
    temp_db_path.replace(db_path)

    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Database created successfully: {db_path}")
    print(f"Final size: {db_size_mb:.1f} MB")


if __name__ == "__main__":
    main()
