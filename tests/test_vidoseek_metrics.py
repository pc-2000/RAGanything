"""Regression checks for full-corpus page metrics and strict evidence mapping."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from vidoseek_evaluate import page_metrics, ranked_pages, answer_valid


class PageMetricsTests(unittest.TestCase):
    def setUp(self):
        self.case={'doc_id':'a.pdf','evidence_pages':[2,4]}

    def test_repeated_chunks_do_not_consume_page_slots(self):
        chunks=[{'doc_id':'a.pdf','pages':[2]},{'doc_id':'a.pdf','pages':[2]},
                {'doc_id':'a.pdf','pages':[4]}]
        pages=ranked_pages(chunks)
        self.assertEqual(len(pages),2)
        self.assertEqual(page_metrics(self.case,pages,2)['recall'],1)

    def test_same_page_number_wrong_pdf_is_not_hit(self):
        metric=page_metrics(self.case,[{'doc_id':'b.pdf','page':2}],1)
        self.assertEqual(metric['recall'],0)

    def test_partial_evidence_differs_from_all_evidence(self):
        metric=page_metrics(self.case,[{'doc_id':'a.pdf','page':2}],1)
        self.assertEqual(metric['recall'],.5)
        self.assertEqual(metric['hit'],1)
        self.assertEqual(metric['all_evidence'],0)

    def test_gold_duplicates_do_not_inflate_denominator(self):
        case={'doc_id':'a.pdf','evidence_pages':[2,2]}
        self.assertEqual(page_metrics(case,[{'doc_id':'a.pdf','page':2}],1)['recall'],1)

    def test_reciprocal_rank_counts_distractors(self):
        pages=[{'doc_id':'b.pdf','page':2},{'doc_id':'a.pdf','page':4}]
        self.assertEqual(page_metrics(self.case,pages,2)['reciprocal_rank'],.5)
        self.assertEqual(page_metrics(self.case,pages,1)['reciprocal_rank'],0)

    def test_missing_evidence_is_not_perfect_recall(self):
        self.assertEqual(page_metrics(self.case,[],5)['recall'],0)
        self.assertIsNone(page_metrics({'doc_id':'a.pdf','evidence_pages':[]},[],5))


class OutputSchemaTests(unittest.TestCase):
    def test_foreign_reference_rejected(self):
        value={'answer':'A','answerable':True,'evidence_ids':['P9']}
        self.assertIsNotNone(answer_valid(value,{'P1'}))

    def test_refusal_with_citations_rejected(self):
        value={'answer':'Not answerable','answerable':False,'evidence_ids':['P1']}
        self.assertIsNotNone(answer_valid(value,{'P1'}))

    def test_valid_answer_and_refusal(self):
        self.assertIsNone(answer_valid({'answer':'A','answerable':True,'evidence_ids':['P1']},{'P1'}))
        self.assertIsNone(answer_valid({'answer':'Not answerable','answerable':False,'evidence_ids':[]},{'P1'}))

    def test_boolean_and_array_types_are_strict(self):
        self.assertIsNotNone(answer_valid({'answer':'A','answerable':'true','evidence_ids':['P1']},{'P1'}))
        self.assertIsNotNone(answer_valid({'answer':'A','answerable':True,'evidence_ids':'P1'},{'P1'}))


if __name__=='__main__':unittest.main()
