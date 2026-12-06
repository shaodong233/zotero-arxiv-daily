"""Standard-library regression checks, without external API calls or SMTP."""

import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from zotero_arxiv_daily.delivery_history import DeliveryHistory, canonical_arxiv_id


def paper(arxiv_id, *, pdf=False):
    kind = "pdf" if pdf else "abs"
    return NS(
        source="arxiv",
        url=f"https://arxiv.org/{kind}/{arxiv_id}",
        pdf_url=None,
        generate_tldr=Mock(),
        generate_affiliations=Mock(),
    )


class DeliveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.json"
        self.p1 = paper("2612.00001v1")
        self.p2 = paper("2612.00002v2", pdf=True)
        self.p3 = paper("2612.00003")
        self.p4 = paper("2612.00004")

    def history(self):
        return DeliveryHistory(self.path, "test-key", "recipient")

    def test_normalize(self):
        self.assertEqual(canonical_arxiv_id(self.p1), "2612.00001")
        self.assertEqual(canonical_arxiv_id(self.p2), "2612.00002")
        self.assertEqual(canonical_arxiv_id(paper("hep-th/9901001v2.pdf", pdf=True)), "hep-th/9901001")
        self.assertIsNone(canonical_arxiv_id(NS(source="arxiv", url="https://example.com/abs/2612.00001", pdf_url=None)))

    def test_same_batch_changed_order_and_version_not_resent(self):
        history = self.history()
        filtered, batch = history.candidates([self.p1, self.p2, self.p3])
        self.assertEqual(len(filtered), 3)
        history.record_delivery(filtered[:2], batch)
        filtered, _ = self.history().candidates([self.p3, self.p2, paper("2612.00001v2")])
        self.assertEqual(filtered, [])
        self.assertNotIn("2612.00001", self.path.read_text())

    def test_overlap_only_filters_previously_delivered_papers(self):
        history = self.history()
        filtered, batch = history.candidates([self.p1, self.p2, self.p3])
        history.record_delivery(filtered[:2], batch)
        filtered, _ = self.history().candidates([self.p1, self.p3, self.p4, paper("2612.00004v3")])
        self.assertEqual(filtered, [self.p3, self.p4])

    def test_failed_delivery_remains_eligible(self):
        filtered, _ = self.history().candidates([self.p1])
        self.assertEqual(self.history().candidates([self.p1])[0], filtered)
        self.assertFalse(self.path.exists())

    def test_corrupt_history_does_not_silently_reset(self):
        self.path.write_text("{bad")
        with self.assertRaises(ValueError):
            self.history()

    def test_executor_two_runs_skip_before_expensive_work(self):
        # Execute the real run method with external collaborators stubbed.
        source = Path(__file__).resolve().parents[2] / "src/zotero_arxiv_daily/executor.py"
        cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
        run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        import os
        import sys
        import types

        enricher = Mock()
        arxiv = types.ModuleType("zotero_arxiv_daily.retriever.arxiv_retriever")
        arxiv.enrich_paper_full_text = enricher
        smtp = Mock(side_effect=[RuntimeError("SMTP rejected"), None])
        rerank = Mock(side_effect=lambda batch, corpus: batch)
        executor = NS(
            config=NS(email=NS(sender_password="test-key", receiver="recipient"),
                      executor=NS(max_paper_num=1, send_empty=True), llm={}),
            fetch_zotero_corpus=lambda: [object()],
            filter_corpus=lambda items: items,
            retrievers={"arxiv": NS(retrieve_papers=lambda: [self.p1, self.p2])},
            reranker=NS(rerank=rerank),
            openai_client=object(),
        )
        g = dict(os=os, __package__="zotero_arxiv_daily", DeliveryHistory=DeliveryHistory, logger=Mock(),
                 tqdm=lambda items, **_: items, render_email=Mock(return_value="body"), send_email=smtp)
        with patch.dict(os.environ, {"DIGEST_HISTORY_PATH": str(self.path)}), patch.dict(sys.modules, {arxiv.__name__: arxiv}):
            exec(compile(ast.Module(body=[run], type_ignores=[]), str(source), "exec"), g)
            with self.assertRaisesRegex(RuntimeError, "SMTP rejected"):
                g["run"](executor)
            self.assertFalse(self.path.exists())
            g["run"](executor)
            g["run"](executor)
        self.assertEqual(rerank.call_count, 2)
        self.assertEqual(enricher.call_count, 2)
        self.assertEqual(smtp.call_count, 2)
