import unittest
from unittest.mock import Mock
import json
import research

class FakeRun:
    def __call__(self, argv, **kwargs):
        if argv[1] == "web":
            return Mock(returncode=0, stdout=json.dumps({"ok": True, "items": [
                {"title": "Valid", "url": "https://www.zhihu.com/question/123", "text": "discussion"},
                {"title": "Offsite", "url": "https://evil.example/x", "text": "spoof"}]}), stderr="")
        return Mock(returncode=0, stdout=json.dumps({"ok": True, "items": [
            {"title": "test", "url": "https://github.com/example/repo", "text": "reply"}]}), stderr="")

class ResearchTests(unittest.TestCase):
    def test_zhihu_domain_filter(self):
        result = research.reach("zhihu", "word", 4, runner=FakeRun())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "zhihu")

    def test_deduplicate(self):
        items, errors = research.collect(["zhihu"], ["hello", "hi"], 5,
            search=lambda c,q,n: research.reach(c,q,n,runner=FakeRun()))
        self.assertEqual(len(items), 1)
        self.assertFalse(errors)

    def test_vector_ranking(self):
        rows = [{"id": "a", "title": "dog", "text": "animal"},
                {"id": "b", "title": "cat", "text": "pet"}]
        ranked = research.rank_items("topic", rows, embed_fn=lambda _: [
            [1.0,0], [0,1.0], [0.9,0.1]])
        self.assertEqual(ranked[0]["id"], "b")

    def test_unknown_time_not_counted(self):
        rows = [{"title": "unknown", "url": "https://example.com", "source": "web",
                 "score": 0.9, "published_at": "", "text": "discussion"}]
        result = research.report("topic", rows, [], generate=False)
        self.assertIn("暂不能形成", result)
        self.assertIn("待核实", result)

    def test_source_error_visible(self):
        _, errors = research.collect(["zhihu"], ["x"], 2,
            search=lambda *args: (_ for _ in ()).throw(RuntimeError("offline")))
        self.assertIn("offline", errors[0])

if __name__ == "__main__":
    unittest.main()
