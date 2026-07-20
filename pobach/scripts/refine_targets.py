import json
import os

def is_concrete(word):
    # Прыбіраем абстрактныя суфіксы
    abstract_suffixes = (
        'нне', 'асць', 'ства', 'цыя', 'ізм', 'іка', 'ія', 
        'дства', 'ванне', 'ццё', 'ота', 'ызм', 'аза'
    )
    if word.endswith(abstract_suffixes):
        return False
    
    # Прыбіраем занадта кароткія словы
    if len(word) < 4:
        return False
        
    return True

def main():
    # Загружаем усе назоўнікі
    with open('vocabulary/data/wiki_10k.nouns.txt', 'r', encoding='utf-8') as f:
        all_nouns = [line.strip() for line in f if line.strip()]

    concrete_targets = []
    for word in all_nouns:
        if is_concrete(word):
            concrete_targets.append(word)

    print(f"✅ Адабрана {len(concrete_targets)} канкрэтных назоўнікаў.")
    
    # Пакажам прыклады
    import random
    sample = random.sample(concrete_targets, min(20, len(concrete_targets)))
    print("Прыклады слоў:", ", ".join(sample))

    # Захоўваем
    output_path = 'pobach/data/targets.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "history": {},
            "pool": concrete_targets
        }, f, ensure_ascii=False, indent=2)

    print(f"🚀 Спіс абноўлены: {output_path}")

if __name__ == "__main__":
    main()
