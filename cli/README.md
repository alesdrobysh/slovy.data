# CLI Гульня Побач на Gemini Embeddings

## 🎮 Запуск гульні

### Выпадковае слова (рэкамендавана)
```bash
./cli/play_gemini.sh
```

Гульня аўтаматычна выбярэ выпадковае слова з `output/ultimate_build/supercandidates.txt` (1021 якасных кандыдатаў).

### Выпадковае слова з пэўнай даўжынёй
```bash
./cli/play_gemini.sh --length=6    # 177 слоў з 6 літарамі
./cli/play_gemini.sh --length=5    # словы з 5 літарамі
./cli/play_gemini.sh --length=7    # словы з 7 літарамі
```

### Выбар версіі мадэлі
```bash
./cli/play_gemini.sh --model=128   # 14 MB, 58% variance, Int8 (па змаўчанні)
./cli/play_gemini.sh --model=256   # 26 MB, 77% variance, Int8
./cli/play_gemini.sh --model=384   # 37 MB, 88% variance, Int8
./cli/play_gemini.sh --model=768   # 280 MB, 100% арыгінал, Float32
```

### Камбінацыя параметраў
```bash
./cli/play_gemini.sh --length=6 --model=256        # 6 літар, 256d мадэль
./cli/play_gemini.sh --model=384 сонца             # Канкрэтнае слова, 384d
./cli/play_gemini.sh --length=5 --model=128        # 5 літар, 128d (хутка)
```

### З канкрэтным словам
```bash
./cli/play_gemini.sh сонца
./cli/play_gemini.sh --model=256 вада
```

## 🎯 Як гуляць

1. Гульня загадвае слова (паказваецца як `****`)
2. Вы ўводзіце словы па-беларуску
3. Гульня паказвае:
   - **Ранг** - месца вашага слова паміж усімі 95,534 словамі (1 = найлепш)
   - **Падабенства** - семантычная падабенства да загаданага слова (%)
4. Мэта: адгадаць слова за найменшую колькасць спроб

## 💡 Каманды

- `/падказка` (або `/hint`) - дадае слова з рангам = (лепшы_ранг / 2) у спіс здагадак
  - Прыклад: калі ваш лепшы ранг 1000, дасць слова з рангам ~500
  - Гэта дапамагае паступова набліжацца да адказу
- `/здацца` (або `/surrender`) - паказвае правільны адказ і завяршае гульню
- `exit` - выхад з гульні

## 🏆 Ранкі

- `[*]` - **Ранг 1** - Вы адгадалі!
- `[!]` - **Ранг 1-10** - Вельмі блізка
- `[+]` - **Ранг 11-100** - Блізка
- `[-]` - **Ранг 101-1000** - Цёпла
- `[ ]` - **Ранг 1001+** - Холадна

## 📊 Тэхнічныя дэталі

- **Мадэль**: Google Gemini `gemini-embedding-001`
- **Версіі**:
  - 128D Int8 (14 MB, 58% variance) - па змаўчанні, `--model=128`
  - 256D Int8 (26 MB, 77% variance) - `--model=256`
  - 384D Int8 (37 MB, 88% variance) - `--model=384`
  - 768D Float32 (280 MB, 100% арыгінал) - `--model=768`
- **Кампрэсія**: 768D Float32 → 128/256/384D Int8 (20×/10×/7× сціск)
- **Слоў у базе**: 95,534 беларускіх слоў
- **Кандыдаты**: 1,021 якасны суперкандыдат для загадвання

## 💡 Парады

1. **Пачынайце з шырокіх катэгорый**: прырода, жывёлы, ежа, эмоцыі
2. **Выкарыстоўвайце сінонімы**: калі знайшлі блізкае слова, шукайце падобныя
3. **Увага на ранг**: калі ранг <100, вы вельмі блізка!
4. **Падабенства >90%** - гэта практычна сінонімы
5. **Выкарыстоўвайце /падказка**: дае слова на паўшляху да адказу (ранг/2)
6. **Не саромейцеся /здацца**: часам лепш даведацца адказ і пайсці далей







## 🎲 Прыклады слоў

Папулярныя словы для тэсту:
- `вада` - вода
- `сонца` - солнце
- `зямля` - земля
- `дрэва` - дерево
- `неба` - небо
- `вясна` - весна
- `лета` - лето
- `зіма` - зима
- `восень` - осень

## 🔧 Файлы

- `game_compressed.cjs` - код гульні для сціснутых векторів (CommonJS)
- `play_gemini.sh` - лаунчэр з выбарам выпадковага слова
- `../output/gemini_compressed/128d/` - сціснутыя векторы (14 MB, па змаўчанні)
- `../output/gemini_compressed/256d/` - сярэдняя якасць (26 MB)
- `../output/gemini_compressed/384d/` - высокая якасць (37 MB)
- `../output/ultimate_build/supercandidates.txt` - кандыдаты (1021 слова)

## 🐛 Адладка

Калі слова не знаходзіцца:
```bash
# Праверыць ці ёсць слова ў базе
cat output/gemini_raw/words.json | grep "вашаслова"
```

Калі гульня не запускаецца:
```bash
# Праверыць наяўнасць файлаў
ls -lh output/gemini_raw/

# Павінна быць:
# embeddings_768.bin (~280 MB)
# words.json (~2.2 MB)
```

## 📝 Прыклад сесіі

```
🎲 Выпадковае загаданае слова выбрана з output/ultimate_build/supercandidates.txt

📊 Загружана: 95534 слоў, 128 вымярэнняў (Int8)
==========================================
🎯  ПОБАЧ (CLI) | Мадэль: Gemini 128D
==========================================
Загаданае слова: *****
Слоў у базе: 95534
Вымярэнняў: 128 (Int8, PCA compressed)
------------------------------------------
Слова                | Ранг     | Падабенства
------------------------------------------
------------------------------------------
Спроб: 0

💡 /падказка - атрымаць падказку | /здацца - паказаць адказ
👉 Ваша слова: вада
------------------------------------------
[-] вада             | 523      | 88.2%
------------------------------------------
Спроб: 1

💡 /падказка - атрымаць падказку | /здацца - паказаць адказ
👉 Ваша слова: /падказка

💡 ПАДКАЗКА (ваш лепшы ранг: 523, мэта: ~261):
   Падказка: "возера" (ранг: 258)

------------------------------------------
[+] возера           | 258      | 92.3%
[-] вада             | 523      | 88.2%
------------------------------------------
Спроб: 2 | Падказак: 1

👉 Ваша слова: рака
[*] рака             | 1        | 100.0%

🎉 ПЕРАМОГА! Вы адгадалі слова!
   Спроб: 2
   Падказак: 1
```

## 🚀 Запуск зараз

```bash
./cli/play_gemini.sh
```

Удачы! 🍀

---

# GrammarDB Conversion Tool

## 🔄 Convert XML Grammar Database to SQLite

Converts Belarusian grammar database XML files (~300MB, 17 files) into a queryable SQLite database.

### Usage

```bash
# From data-pipeline directory (with venv activated)
source venv/bin/activate
node cli/convert-grammardb.js
```

Or run Python script directly:
```bash
python3 scripts/convert_grammardb_to_sqlite.py
```

### Output

Creates `data/grammardb.sqlite3` (~811 MB) with:
- **248,453 paradigms** - Base word lemmas with grammatical tags
- **249,791 variants** - Different dictionary/orthography variants
- **3,980,995 forms** - All inflected word forms (99.5% with stress markers!)
- **2,599,738 spellchecker words** - Validated word list

### Database Schema

#### Tables

- `paradigms` - Base lemmas with stress positions and tags
- `variants` - Lemma variants (different spellings, sources, orthographies)
- `forms` - All inflected forms with grammatical tags and stress positions
- `notes` - Linguistic notes
- `spellchecker_words` - Word validation list

#### Sample Queries

```sql
-- Find all forms of a word
SELECT p.lemma, f.form_tag, f.form_text, f.stress_position
FROM paradigms p
JOIN variants v ON p.pdg_id = v.pdg_id
JOIN forms f ON v.id = f.variant_id
WHERE p.lemma_clean = 'дом';

-- Count by part of speech
SELECT SUBSTR(tag, 1, 1) as pos, COUNT(*)
FROM paradigms
GROUP BY pos
ORDER BY COUNT(*) DESC;

-- Find words with specific stress pattern
SELECT lemma, lemma_clean, stress_position
FROM paradigms
WHERE stress_position = 3
LIMIT 10;
```

### Performance

- **Processing time**: ~30-60 seconds
- **Database size**: ~811 MB
- **Memory usage**: <500 MB during conversion
- **Query performance**: Milliseconds (indexes optimized)

### Source Data

- Input: `grammardb/*.xml` (17 XML files, symlinked from RELEASE-202601)
- Spellchecker: `grammardb/spellchecker/*.txt` (~2.6M words)
