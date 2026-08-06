#!/usr/bin/env python3
"""
Parse BRS + Beldeu dictionaries → clean vocabulary + definitions.

Reads:
  - slouniki/brs/brs.dsl       (~108K entries, BE→RU)
  - slouniki/beldeu/beldeu.html (~40K entries, BE→DE)
  - data/grammardb.sqlite3      (POS data for function word filtering)

Outputs (to output/slouniki/):
  - words.json                       Sorted, filtered vocabulary
  - definitions.json                 Dictionary definitions keyed by word
  - filtered_function_words.json     Removed function words for inspection
  - filtered_obscure_toponyms.json   Removed obscure settlement names
"""

import json
import os
import re
import sqlite3
import sys
import unicodedata

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SLOUNIKI_DIR = os.path.join(BASE_DIR, "sources", "slouniki")
BRS_PATH = os.path.join(SLOUNIKI_DIR, "brs", "brs.dsl")
BELDEU_PATH = os.path.join(SLOUNIKI_DIR, "beldeu", "beldeu.html")
GRAMMARDB_PATH = os.path.join(BASE_DIR, "vocabulary", "data", "grammardb.sqlite3")
OUTPUT_DIR = os.path.join(BASE_DIR, "output", "slouniki")

# Source files that identify function words in grammardb
FUNCTION_WORD_SOURCES = ("I.xml", "Y.xml", "C.xml", "W.xml", "Z.xml", "M.xml", "E.xml")

# Well-known toponyms to KEEP even though they only appear in NP.xml as NPII.
# Includes: all Belarusian district centers, countries, continents, rivers, lakes,
# major cities, historical/cultural terms, organizations, holidays, planets.
# fmt: off
KNOWN_TOPONYMS = {
    # Countries, continents, historical states
    "азія", "алжыр", "афрыка", "беларусь", "бразілія", "галандыя",
    "джыбуці", "еўропа", "калумбія", "літва", "македонія", "нігер",
    "туніс", "украіна", "фінікія", "элада",
    # Regions
    "бенілюкс", "каларада", "кубань", "місуры", "місісіпі", "мічыган",
    "падняпроўе", "палессе", "прыбалтыка", "прыдняпроўе",
    # Rivers, lakes
    "волма", "вілія", "дзвіна", "днепр", "друць", "друя", "дрысвяты",
    "мухавец", "нарач", "нёман", "обаль", "пціч", "свіслач", "свіцязь",
    "сож", "урал",
    # Major non-district-center cities
    "масква", "наваполацк", "вавілон",
    # Historical, cultural, organizations
    "алкаран", "белаз", "камінтэрн", "каран", "косава", "русь",
    "саўнаркам", "юнеска",
    # Planets
    "венера", "юпітэр",
    # Belarusian holidays, events
    "купалле", "пакровы", "першамай", "радаўніца", "саракі",
    "сёмуха", "узвіжанне", "ушэсце",
    # District centers and notable Belarusian towns
    "асвея", "асіповічы", "астравец", "ашмяны", "азарычы",
    "бабруйск", "баранавічы", "барысаў", "беразіно", "бешанковічы",
    "брагін", "браслаў", "брэст", "буда-кашалёва", "быхаў", "бягомль",
    "бялынічы",
    "валожын", "ваўкавыск", "верхнядзвінск", "віцебск", "вілейка",
    "воранава",
    "ганцавічы", "глуск", "гомель", "гродна",
    "давыд-гарадок", "дзісна", "дзяржынск", "добруш", "докшыцы",
    "драгічын", "дрыбін", "дуброўна",
    "ельск",
    "жлобін", "жыткавічы",
    "заслаўе", "зэльва",
    "калінкавічы", "каменец", "карэлічы", "касцюковічы", "клецк",
    "клімавічы", "кобрын", "копысь", "краснаполле",
    "лагойск", "лельчыцы", "лепель", "ліда", "лоеў", "лунінец",
    "любань", "любча", "ляхавічы", "лёзна",
    "магілёў", "мазыр", "маладзечна", "маларыта", "мсціслаў", "мядзел",
    "мёры", "мікашэвічы", "мінск",
    "навагрудак", "наваельня", "нароўля", "новалукомль", "ножніцы",
    "нясвіж",
    "орша",
    "падсвілле", "петрыкаў", "плешчаніцы", "полацк", "пружаны", "пінск",
    "радашковічы", "радунь", "расоны", "рудзенск", "ружаны", "рэчыца",
    "салігорск", "светлагорск", "скідзель", "слаўгарад", "слонім",
    "слуцк", "смалявічы", "смаргонь", "старобін", "столін", "стоўбцы",
    "сянно",
    "талачын",
    "узда", "ушачы",
    "хойнікі", "хоцімск",
    "целяханы", "чавусы", "чэрыкаў",
    "шаркаўшчына", "шклоў", "шуміліна", "шчучын",
    "іванава", "івацэвічы", "івянец", "іўе",
}
# fmt: on

# ---------------------------------------------------------------------------
# Headword normalization
# ---------------------------------------------------------------------------


def normalize_headword(text: str) -> str:
    """Normalize stress marks, apostrophes, case, and trailing exclamation marks.

    Only removes combining acute accent (stress marks used in dictionaries).
    Preserves other combining chars that form real letters: й (U+0306), ё (U+0308), ў (U+0306).
    """
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(c for c in nfd if c != "\u0301")
    normalized = unicodedata.normalize("NFC", stripped).lower().rstrip("!")
    return (
        normalized.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    )


# ---------------------------------------------------------------------------
# BRS parser (DSL format)
# ---------------------------------------------------------------------------

# DSL tags to strip from definitions
DSL_TAG_RE = re.compile(
    r"\[/?(?:m\d?|trn|b|/b|c[^\]]*|/c|i|/i|p|/p|ex|/ex|ref|/ref|com|/com|s|/s"
    r"|url|/url|sup|/sup|sub|/sub|lang[^\]]*|/lang|'\]|/'\]|\*|t|/t"
    r"|!trs|/!trs)\]"
    r"|\['\]|\[/'\]"
)

# Match [m1] line that contains the main definition (not examples [m3], not idioms ◊)
M1_LINE_RE = re.compile(r"^\[m1\]")


def strip_dsl_tags(text: str) -> str:
    """Remove all DSL markup tags from text."""
    result = DSL_TAG_RE.sub("", text)
    # Clean up leftover artifacts
    result = result.replace("[']", "").replace("[/']", "")
    result = re.sub(r"\s+", " ", result).strip()
    return result


# BRS POS tags that identify function words (can appear in [p], [i], or plain text after tag stripping)
_BRS_FUNCTION_POS_RE = re.compile(
    r"(?:\[p\]|\[i\]|\[/[a-z]+\]\s*)(?:предлог|союз|частица|частка|межд\.|выкл\.)"
)


def parse_brs(path: str) -> tuple[dict[str, str], set[str]]:
    """Parse BRS DSL file → (definitions, function_words).

    Returns:
        entries: {normalized_headword: russian_gloss}
        brs_function_words: set of headwords tagged as preposition/conjunction/particle/interjection
    """
    entries: dict[str, str] = {}
    brs_function_words: set[str] = set()
    current_headword: str | None = None
    body_lines: list[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            # Skip DSL header lines
            if line.startswith("#"):
                continue

            # Non-indented, non-empty line = headword
            if line and not line.startswith("\t"):
                # Save previous entry
                if current_headword is not None:
                    normalized = normalize_headword(current_headword)
                    if normalized:
                        _save_brs_entry(normalized, body_lines, entries, brs_function_words)
                current_headword = line.strip()
                body_lines = []
            elif line.startswith("\t"):
                body_lines.append(line.lstrip("\t"))

        # Last entry
        if current_headword is not None:
            normalized = normalize_headword(current_headword)
            if normalized:
                _save_brs_entry(normalized, body_lines, entries, brs_function_words)

    return entries, brs_function_words


def _save_brs_entry(
    normalized: str,
    body_lines: list[str],
    entries: dict[str, str],
    brs_function_words: set[str],
) -> None:
    """Process a BRS entry: extract gloss and detect function words."""
    # Check if any [m1] line marks this as a function word
    for line in body_lines:
        if line.startswith("[m1]") and _BRS_FUNCTION_POS_RE.search(line):
            brs_function_words.add(normalized)
            break

    gloss = _extract_brs_gloss(body_lines)
    if gloss and normalized not in entries:
        entries[normalized] = gloss


def _extract_brs_gloss(body_lines: list[str]) -> str:
    """Extract the main Russian gloss from BRS body lines.

    Strategy:
    1. Check [m1] line — if it has a translation after POS markers, use it
    2. Otherwise, collect translations from [m2] numbered senses
    3. Skip examples ([m3][ex]), idioms (◊), roman numeral sub-entries (I, II...)
    """
    m1_translations: list[str] = []
    m2_senses: list[str] = []

    for line in body_lines:
        cleaned = strip_dsl_tags(line)
        if not cleaned:
            continue

        if line.startswith("[m1]"):
            # Extract translation from [m1] line (after headword + POS)
            t = _extract_m1_translation(cleaned)
            if t:
                m1_translations.append(t)

        elif line.startswith("[m2]"):
            # Skip idiom sections (◊ or ○)
            if "◊" in cleaned or "○" in cleaned:
                continue
            # Skip roman numeral sub-entries (standalone I, II, III, IV)
            stripped = cleaned.strip()
            if re.match(r"^[IVX]+\s", stripped):
                continue
            # Skip cross-references
            if "см." in stripped and len(stripped) < 30:
                continue

            # Extract numbered sense: "1. [labels] translation"
            sense_match = re.match(r"^\d+\.\s*(.+)", stripped)
            if sense_match:
                sense = sense_match.group(1).strip()
                sense = sense.rstrip(";").strip()
                # Strip leading POS/style labels (прям., перен., разг., etc.)
                sense = _strip_pos_labels(sense)
                # Strip trailing POS markers like "ж.", "м.", "ср."
                sense = re.sub(r"\s+[мжср]\.\s*$", "", sense).strip()
                sense = sense.rstrip(";").strip()
                if sense and len(sense) >= 2:
                    m2_senses.append(sense)

    # Combine all sources: m1 translations + m2 numbered senses
    all_senses = m1_translations + m2_senses
    if not all_senses:
        return ""

    if len(all_senses) == 1:
        gloss = all_senses[0]
    else:
        gloss = "; ".join(all_senses)

    # Truncate very long definitions
    if len(gloss) > 150:
        gloss = gloss[:150].rsplit(";", 1)[0].strip()

    return gloss


# POS/label patterns that appear in BRS definitions (Russian abbreviations)
_POS_LABEL_RE = re.compile(
    r"^(?:(?:прям\.|перен\.|в разн\. знач\.|"
    r"м\.|ж\.|ср\.|мн\.|сов\.|несов\.|разг\.|прост\.|обл\.|книжн\.|устар\.|"
    r"спец\.|зоол\.|бот\.|мин\.|ист\.|анат\.|биол\.|физ\.|хим\.|мед\.|"
    r"тех\.|воен\.|юр\.|муз\.|лингв\.|мат\.|астр\.|геол\.|геогр\.|"
    r"информ\.|эк\.|полит\.|филос\.|рел\.|церк\.|архит\.|"
    r"предлог|союз|частица|межд\.|нареч\.|возвр\.|страд\.)"
    r",?\s*)*"
)


def _strip_pos_labels(text: str) -> str:
    """Strip leading POS/style labels from a translation string."""
    return _POS_LABEL_RE.sub("", text).strip()


def _extract_m1_translation(cleaned_text: str) -> str:
    """Extract translation from a cleaned [m1] line, stripping headword and POS markers.

    The [m1] format is: HEADWORD[, -suffix] [POS markers] TRANSLATION
    We need to find where the Russian translation begins.
    """
    text = cleaned_text.strip()

    # Remove headword at start (Belarusian word, possibly with declension info)
    # Headword pattern: Cyrillic word, optionally followed by ", -suffix"
    # Then POS labels, then the actual translation
    # Strategy: remove everything up to and including the last POS label
    m = re.match(
        r"^[А-ЯЁа-яёІіЎўҐґ''\-]+(?:\s+[IVX]+)?"  # headword + optional roman numeral
        r"(?:,\s*-[а-яёіўґ]+)?"  # optional declension suffix
        r"\s*",
        text,
    )
    if m:
        text = text[m.end():]

    # Strip POS labels
    text = _strip_pos_labels(text)

    # Strip trailing POS markers
    text = re.sub(r"\s+[мжср]\.\s*$", "", text).strip()

    # Clean up
    text = text.rstrip(";").strip()

    # If what remains looks like just "см. REFERENCE", skip it
    if text.startswith("см."):
        return ""

    # Truncate long definitions
    if len(text) > 150:
        text = text[:150].rsplit(";", 1)[0].strip()

    return text


# ---------------------------------------------------------------------------
# Beldeu parser (HTML format)
# ---------------------------------------------------------------------------

HTML_TAG_RE = re.compile(r"<[^>]+>")
ACCENT_RE = re.compile(r"\u0301")  # combining acute accent


def parse_beldeu(path: str) -> dict[str, str]:
    """Parse Beldeu HTML file → {normalized_headword: german_definition}."""
    entries: dict[str, str] = {}

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split on <hr/> — each section is one entry
    sections = content.split("<hr/>")

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract headword from <b class="hw">...</b>
        hw_match = re.search(r'<b class="hw"[^>]*>([^<]+)</b>', section)
        if not hw_match:
            continue

        raw_headword = hw_match.group(1)
        normalized = normalize_headword(raw_headword)
        if not normalized:
            continue

        # Skip if already seen (first entry wins)
        if normalized in entries:
            continue

        # Extract definitions from <p class="ms-2"> lines (not ms-3 which are examples)
        def_lines: list[str] = []
        for match in re.finditer(r'<p class="ms-2">(.*?)</p>', section, re.DOTALL):
            text = HTML_TAG_RE.sub("", match.group(1)).strip()
            # Skip empty, cross-references, and idiom markers
            if not text or text == "◊" or text.startswith("гл."):
                continue
            # Remove numbered prefixes like "1.", "2."
            text = re.sub(r"^\d+\.\s*", "", text).strip()
            if text:
                def_lines.append(text)

        if def_lines:
            # Join with "; " and number if multiple senses
            if len(def_lines) == 1:
                definition = def_lines[0]
            else:
                definition = "; ".join(f"{i + 1}. {d}" for i, d in enumerate(def_lines))

            # Truncate very long definitions
            if len(definition) > 200:
                definition = definition[:200].rsplit(";", 1)[0]

            entries[normalized] = definition

    return entries


# ---------------------------------------------------------------------------
# Grammardb function word filter
# ---------------------------------------------------------------------------


def get_function_word_lemmas(db_path: str) -> set[str]:
    """Query grammardb for function word lemmas (prepositions, conjunctions, etc.)."""
    placeholders = ",".join("?" for _ in FUNCTION_WORD_SOURCES)
    query = f"SELECT DISTINCT lemma_clean FROM paradigms WHERE source_file IN ({placeholders})"

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(query, FUNCTION_WORD_SOURCES)
        lemmas = {normalize_headword(row[0]) for row in cursor}
        # Remove empty strings
        lemmas.discard("")
        return lemmas
    finally:
        conn.close()


def get_obscure_toponym_lemmas(db_path: str) -> set[str]:
    """Return obscure settlement names (NPII-only words not in KNOWN_TOPONYMS).

    Logic: words that appear ONLY as NPII entries in NP.xml (not as lemmas or
    inflected forms in any other paradigm) and are not in the curated whitelist.
    """
    conn = sqlite3.connect(db_path)
    try:
        # All NPII lemmas from NP.xml
        npii_lemmas = {
            normalize_headword(row[0])
            for row in conn.execute(
                "SELECT DISTINCT lemma_clean FROM paradigms "
                "WHERE source_file = 'NP.xml' AND tag LIKE 'NPII%'"
            )
        }

        # All lemmas from non-NP paradigms (common words)
        non_np_words = {
            normalize_headword(row[0])
            for row in conn.execute(
                "SELECT DISTINCT lemma_clean FROM paradigms WHERE source_file != 'NP.xml'"
            )
        }

        # Also include inflected forms from non-NP paradigms
        non_np_words |= {
            normalize_headword(row[0])
            for row in conn.execute(
                "SELECT DISTINCT f.form_text_clean FROM forms f "
                "JOIN variants v ON f.variant_id = v.id "
                "JOIN paradigms p ON v.pdg_id = p.pdg_id "
                "WHERE p.source_file != 'NP.xml'"
            )
        }

        npii_lemmas.discard("")
        non_np_words.discard("")

        return npii_lemmas - non_np_words - KNOWN_TOPONYMS
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("📖 Parsing dictionaries (BRS + Beldeu)")
    print("=" * 60)

    # Check files exist
    for label, path in [("BRS", BRS_PATH), ("Beldeu", BELDEU_PATH), ("GrammarDB", GRAMMARDB_PATH)]:
        if not os.path.exists(path):
            print(f"❌ {label} not found: {path}")
            sys.exit(1)

    # Parse BRS
    print(f"\n📗 Parsing BRS: {BRS_PATH}")
    brs, brs_function_words = parse_brs(BRS_PATH)
    print(f"   Headwords: {len(brs):,}")
    print(f"   Function words (POS-tagged): {len(brs_function_words):,}")

    # Parse Beldeu
    print(f"\n📘 Parsing Beldeu: {BELDEU_PATH}")
    beldeu = parse_beldeu(BELDEU_PATH)
    print(f"   Headwords: {len(beldeu):,}")

    # Union of vocabularies
    all_words = sorted(set(brs.keys()) | set(beldeu.keys()))
    print(f"\n📊 Union of vocabularies: {len(all_words):,} words")
    print(f"   BRS only: {len(set(brs.keys()) - set(beldeu.keys())):,}")
    print(f"   Beldeu only: {len(set(beldeu.keys()) - set(brs.keys())):,}")
    print(f"   Both: {len(set(brs.keys()) & set(beldeu.keys())):,}")

    # Function word filtering (grammardb + BRS POS tags)
    print(f"\n🔍 Filtering function words...")
    grammardb_function_words = get_function_word_lemmas(GRAMMARDB_PATH)
    function_words = grammardb_function_words | brs_function_words
    print(f"   From grammardb: {len(grammardb_function_words):,}")
    print(f"   From BRS POS tags: {len(brs_function_words):,}")
    print(f"   Combined (unique): {len(function_words):,}")

    filtered_out = sorted(set(all_words) & function_words)
    clean_words = sorted(set(all_words) - function_words)
    print(f"   Removed: {len(filtered_out):,} words")
    print(f"   Remaining: {len(clean_words):,} words")

    # Toponym filtering (remove obscure settlement names)
    print(f"\n🗺️  Filtering obscure toponyms...")
    obscure_toponyms = get_obscure_toponym_lemmas(GRAMMARDB_PATH)
    toponym_filtered = sorted(set(clean_words) & obscure_toponyms)
    clean_words = sorted(set(clean_words) - obscure_toponyms)
    print(f"   NPII-only obscure toponyms: {len(obscure_toponyms):,} (in grammardb)")
    print(f"   Removed from vocabulary: {len(toponym_filtered):,} words")
    print(f"   Remaining: {len(clean_words):,} words")

    # Build definitions dict (only for clean words)
    definitions: dict[str, dict[str, str]] = {}
    for word in clean_words:
        entry: dict[str, str] = {}
        if word in brs:
            entry["brs"] = brs[word]
        if word in beldeu:
            entry["beldeu"] = beldeu[word]
        if entry:
            definitions[word] = entry

    # Output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    words_path = os.path.join(OUTPUT_DIR, "words.json")
    with open(words_path, "w", encoding="utf-8") as f:
        json.dump(clean_words, f, ensure_ascii=False, indent=2)

    defs_path = os.path.join(OUTPUT_DIR, "definitions.json")
    with open(defs_path, "w", encoding="utf-8") as f:
        json.dump(definitions, f, ensure_ascii=False, indent=2)

    filtered_path = os.path.join(OUTPUT_DIR, "filtered_function_words.json")
    with open(filtered_path, "w", encoding="utf-8") as f:
        json.dump(filtered_out, f, ensure_ascii=False, indent=2)

    toponym_path = os.path.join(OUTPUT_DIR, "filtered_obscure_toponyms.json")
    with open(toponym_path, "w", encoding="utf-8") as f:
        json.dump(toponym_filtered, f, ensure_ascii=False, indent=2)

    print(f"\n💾 Output written to {OUTPUT_DIR}/")
    print(f"   words.json: {len(clean_words):,} words")
    print(f"   definitions.json: {len(definitions):,} entries")
    print(f"   filtered_function_words.json: {len(filtered_out):,} words")
    print(f"   filtered_obscure_toponyms.json: {len(toponym_filtered):,} words")

    # Sanity checks
    print("\n✅ Sanity checks:")
    for word in ["космас", "сабака", "хата", "кніга", "зямля"]:
        status = "✓" if word in definitions else "✗ MISSING"
        print(f"   {word}: {status}")
    for word in ["без", "але", "два", "ці", "на"]:
        status = "✓ filtered" if word in set(filtered_out) else "✗ NOT FILTERED"
        print(f"   {word}: {status}")


if __name__ == "__main__":
    main()
