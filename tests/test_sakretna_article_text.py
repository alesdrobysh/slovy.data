import unittest

from sakretna.scripts.repair_article_text import repair


class ArticleTextTests(unittest.TestCase):
    def test_corrects_reviewed_tokens_without_transliterating_foreign_words(self):
        text = "Кнiгу фiласофіі i палiтычнай этыкі. *mostъ Lingvо AI"
        fixed = repair("wiki-2038", text)
        self.assertEqual(fixed, "Кнігу філасофіі і палітычнай этыкі. *mostъ Lingvo AI")
        self.assertEqual(repair("wiki-2038", fixed), fixed)
        self.assertEqual(repair("other", "i jь grьkъ"), "i jь grьkъ")

    def test_removes_empty_markers_without_doubling_punctuation(self):
        self.assertEqual(repair("other", "Знак уру (), кур () і баль. ()."),
                         "Знак уру, кур і баль.")
        self.assertEqual(repair("other", "Aussie ()."), "Aussie.")
