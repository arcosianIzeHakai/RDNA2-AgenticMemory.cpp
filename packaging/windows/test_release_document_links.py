import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from release_document_links import rewrite_document_links, validate_document_links


class DocumentLinksTest(unittest.TestCase):
    def test_relocation_and_source_links(self):
        with tempfile.TemporaryDirectory(dir='D:/Codex/work') as tmp:
            root = Path(tmp)
            (root / 'docs').mkdir()
            (root / 'docs/other.md').write_text('other', encoding='utf-8')
            (root / 'notes.md').write_text('notes', encoding='utf-8')
            with patch('release_document_links._tracked_paths', return_value=({'notes.md'}, {'docs'})):
                result = rewrite_document_links(root, 'docs/start.md', 'start.md',
                    '[other](other.md#heading) [notes](../notes.md) [external](https://example.com)',
                    {'docs/other.md': 'docs/renamed.md'}, 'a' * 40)
            self.assertIn('[other](docs/renamed.md#heading)', result)
            self.assertIn('/blob/' + 'a' * 40 + '/notes.md', result)
            self.assertIn('[external](https://example.com)', result)

    def test_missing_historical_reference(self):
        with patch('release_document_links._tracked_paths', return_value=(set(), set())):
            result = rewrite_document_links(Path('.'), 'docs/start.md', 'start.md',
                '[old](missing.md#section)', {}, 'a' * 40)
        self.assertEqual(result, 'old (source-tree reference: `missing.md#section`)')

    def test_untracked_and_code_examples(self):
        with tempfile.TemporaryDirectory(dir='D:/Codex/work') as tmp:
            root = Path(tmp)
            (root / 'new.md').write_text('untracked', encoding='utf-8')
            text = '[new](new.md)\n`[code](missing.md)`\n```md\n[example](missing.md)\n```\n~~~\n[x](missing.md)\n~~~\n'
            with patch('release_document_links._tracked_paths', return_value=(set(), set())):
                result = rewrite_document_links(root, 'start.md', 'start.md', text, {}, 'a' * 40)
            self.assertTrue(result.startswith('new (source-tree reference: `new.md`)'))
            self.assertEqual(result.splitlines()[1:], text.splitlines()[1:])
            (root / 'start.md').write_text(result, encoding='utf-8')
            self.assertEqual(validate_document_links(root, ['start.md']), [])

    def test_validation_detects_missing_and_escape(self):
        with tempfile.TemporaryDirectory(dir='D:/Codex/work') as tmp:
            root = Path(tmp)
            (root / 'start.md').write_text('[bad](missing.md) [escape](../outside.md)', encoding='utf-8')
            self.assertEqual(len(validate_document_links(root, ['start.md'])), 2)


if __name__ == '__main__':
    unittest.main()
