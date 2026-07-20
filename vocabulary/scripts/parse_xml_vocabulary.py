import xml.etree.ElementTree as ET
import glob
import os

def clean_word(word):
    """
    Cleans the extracted word:
    1. Removes the '+' separator.
    2. Converts to lowercase.
    3. Trims whitespace.
    """
    if not word:
        return None
    return word.strip().lower().replace('+', '')

def parse_words_from_xml(filepath):
    """
    Parses a single XML file and returns a set of unique cleaned words
    extracted from <Paradigm lemma="...">
    """
    words = set()
    try:
        # Parse the XML file
        tree = ET.parse(filepath)
        root = tree.getroot()

        # 1. Extract words from <Paradigm lemma="...">
        for paradigm in root.findall('.//Paradigm'):
            lemma = paradigm.get('lemma')
            cleaned = clean_word(lemma)
            if cleaned:
                words.add(cleaned)

        return words

    except ET.ParseError as e:
        print(f"Error parsing XML ({filepath}): {e}")
        return set()
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return set()

def parse_words_from_dir(dirpath):
    """
    Find all .xml files under dirpath (recursive) and aggregate words.
    Returns a sorted list of unique words.
    """
    all_words = set()
    pattern = os.path.join(dirpath, '**', '*.xml')
    files = glob.glob(pattern, recursive=True)
    if not files:
        print(f"No XML files found in {dirpath}")
        return []

    for f in files:
        words = parse_words_from_xml(f)
        if words:
            all_words.update(words)

    print(f"Parsed {len(files)} XML files, found {len(all_words)} unique word forms.")
    return sorted(all_words)

# --- Main execution ---
if __name__ == "__main__":
    xml_dir = 'vocabulary/data'
    output_txt_path = 'vocabulary/data/belarusian_words.txt' # Path to save the list

    print(f"Parsing all XML files in {xml_dir}...")
    word_list = parse_words_from_dir(xml_dir)

    if word_list:
        print(f"Successfully parsed {len(word_list)} unique words.")
        
        # Save the list to a text file
        try:
            os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
            
            with open(output_txt_path, 'w', encoding='utf-8') as f:
                for word in word_list: # already sorted
                    f.write(f"{word}\n")
            print(f"Word list saved to {output_txt_path}")
            
            # Show a small sample
            print("\nFirst 10 words:")
            print(word_list[:10])

        except IOError as e:
            print(f"Error writing to file: {e}")
