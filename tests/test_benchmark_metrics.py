"""Regression checks for evaluation denominators and source-document isolation."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_evaluate import page_metrics, deterministic_match, format_valid,validate_answer,traceable_graph_summary

class MetricTests(unittest.TestCase):
    def test_same_page_number_in_wrong_document_is_not_a_hit(self):
        case={'doc_id':'a.pdf','evidence_pages':[2],'evidence_valid':True}
        m=page_metrics(case,[{'doc_id':'b.pdf','pages':[2]}])
        self.assertEqual(m['recall'],0)

    def test_multiple_chunks_same_page_do_not_inflate_recall(self):
        case={'doc_id':'a.pdf','evidence_pages':[2,3],'evidence_valid':True}
        m=page_metrics(case,[{'doc_id':'a.pdf','pages':[2]}]*5)
        self.assertEqual(m['recall'],.5); self.assertEqual(m['all_evidence'],0)

    def test_unanswerable_and_invalid_gold_not_in_recall_denominator(self):
        for pages,valid in [([],True),([115,116],False)]:
            self.assertIsNone(page_metrics({'doc_id':'a.pdf','evidence_pages':pages,'evidence_valid':valid},[]))

    def test_percent_not_silently_confused_with_fraction(self):
        self.assertTrue(deterministic_match('21%','21.0%','Float'))
        self.assertFalse(deterministic_match('21%','0.21','Float'))

    def test_required_list_is_structural(self):
        self.assertTrue(format_valid(['A','B'],'List'))
        self.assertFalse(format_valid('A, B','List'))

    def test_hallucinated_citation_cannot_pass_schema_check(self):
        self.assertIsNotNone(validate_answer({'answer':'21%','answerable':True,'evidence_ids':['C9']},'Float',{'C1':{}}))
        self.assertIsNone(validate_answer({'answer':'21%','answerable':True,'evidence_ids':['C1']},'Float',{'C1':{}}))

    def test_refusal_cannot_carry_an_inconsistent_answer(self):
        self.assertIsNotNone(validate_answer({'answer':'21%','answerable':False,'evidence_ids':[]},'Float',{}))

    def test_merged_graph_description_cannot_hide_an_unselected_source(self):
        self.assertFalse(traceable_graph_summary({'source_id':'a<SEP>b'},{'a'}))
        self.assertTrue(traceable_graph_summary({'source_id':'a<SEP>b'},{'a','b'}))

if __name__=='__main__': unittest.main()
