"""Repair reviewed Wikipedia transcription errors after building a game pool.

Run from the repo root with the path to articles.json. Keep intentional
historical transcriptions such as *mostъ and *grьkъ intact.
"""
import argparse
import json
import re
from pathlib import Path

# Only replace whole reviewed tokens. Latin names, quotes and formulae also
# occur in these articles, so global transliteration would damage valid text.
CYRILLIC_WORDS = """
вазьмiце імi cусветнай мкTл Tл нe круцiцца бурбалкi лiлiт грамадcка ўгoру
явiлiся рэспублікi якiх веpхавога cумчатых зiмовак паблiзу групамi Iерусалім
Iерусаліма фiласофіі знаxодзiцца лiтаратурную мiнулага Кнiгу рэлiгійны
фiласофскi палiтычны палiтычнай паняццi Йi Лi Дрэйзінa Cонца Бaлдок якiя
дзейнічалi стойбiшча уладаннi сканчэннi якi ненавідзiў cабора дa Сэpa Сатоcі Карэi
""".split()
LOOKALIKES = str.maketrans("iIcCTeopxa", "іІсСТеорха")
FIXES = {w: w.translate(LOOKALIKES) for w in CYRILLIC_WORDS}
FIXES.update({
    "kongwу": "kongwy", "AВ": "AB", "DJяў": "дыджэяў", "Газtлі": "Газелі",
    "представленa": "прадстаўлена", "Mіnerals": "Minerals", "Lingvо": "Lingvo",
    "РДII": "РД II", "касмалагічнfq": "касмалагічнай", "Sеramun": "Seramun",
    "ХХI": "XXI", "ХV": "XV", "ХVІ": "XVI", "ХVI": "XVI",
    "XVІ": "XVI", "XVІІІ": "XVIII", "XІX": "XIX",
})


def repair(article_id: str, body: str) -> str:
    def replace(match):
        word = match.group()
        if article_id == "wiki-2038" and word == "i":
            return "і"
        return FIXES.get(word, word)

    body = re.sub(r"\w+", replace, body)
    return re.sub(r"\.? *\( *\)(?=\.)| +\( *\)", "", body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path)
    path = parser.parse_args().articles
    articles = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for article in articles:
        body = repair(article["id"], article["body"])
        if body != article["body"]:
            article["body"] = body
            changed += 1
    if changed:
        path.write_text(json.dumps(articles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Corrected {changed} of {len(articles)} articles")
