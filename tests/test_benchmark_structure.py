"""Meaningful regression tests for header preservation and physical-page provenance."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_structure import ChunkBuilder, expand_table

class CharTokenizer:
    def encode(self,s,**kwargs): return list(s)
    def decode(self,ids,**kwargs): return ''.join(ids)

class StructureTests(unittest.TestCase):
    def test_large_table_repeats_header_and_retains_all_rows(self):
        html='<table><tr><th>ID</th><th>Value</th></tr>'+''.join(f'<tr><td>R{i:03}</td><td>{i}</td></tr>' for i in range(100))+'</table>'
        rows=ChunkBuilder(CharTokenizer(),512).build('a.pdf',[{'type':'table','table_body':html,'page_idx':3}])
        self.assertGreater(len(rows),1)
        for r in rows:
            self.assertIn('ID | Value',r['content']); self.assertEqual(r['pages'],[4]); self.assertLessEqual(r['tokens'],512)
        for i in range(100): self.assertTrue(any(f'R{i:03}' in r['content'] for r in rows))

    def test_multirow_header_spans(self):
        grid,h=expand_table('<table><tr><th rowspan="2">Name</th><th colspan="2">Scores</th></tr><tr><th>A</th><th>B</th></tr><tr><td>X</td><td>1</td><td>2</td></tr></table>')
        self.assertEqual(h,2); self.assertEqual(grid[1],['Name','A','B']); self.assertEqual(grid[2],['X','1','2'])

    def test_continuation_header_does_not_expand_evidence_pages(self):
        blocks=[{'type':'table','table_caption':['Table 1'], 'table_body':'<table><tr><td>ID</td><td>Value</td></tr><tr><td>A</td><td>1</td></tr></table>','page_idx':0},
                {'type':'table','table_caption':['Table 1 continued'], 'table_body':'<table><tr><td>B</td><td>2</td></tr></table>','page_idx':1}]
        rows=ChunkBuilder(CharTokenizer(),512).build('a.pdf',blocks)
        second=[r for r in rows if r['pages']==[2]][0]
        self.assertIn('ID | Value',second['content']); self.assertIn('B | 2',second['content']); self.assertEqual(second['header_pages'],[1])

    def test_adjacent_unrelated_tables_are_not_merged(self):
        rows=ChunkBuilder(CharTokenizer(),512).build('a.pdf',[
            {'type':'table','table_body':'<table><tr><td>A</td></tr><tr><td>1</td></tr></table>','page_idx':0},
            {'type':'table','table_body':'<table><tr><td>B</td></tr><tr><td>2</td></tr></table>','page_idx':1}])
        self.assertNotIn('Columns:\nA',rows[-1]['content'])

    def test_text_does_not_claim_neighbor_page(self):
        rows=ChunkBuilder(CharTokenizer(),512).build('a.pdf',[{'type':'text','text':'Alpha','page_idx':0},{'type':'text','text':'Beta','page_idx':1}])
        self.assertEqual([r['pages'] for r in rows],[[1],[2]])

    def test_mineru_chart_type_is_not_silently_dropped(self):
        rows=ChunkBuilder(CharTokenizer(),512).build('a.pdf',[{'type':'chart','visual_description':'Category A: 21%', 'page_idx':2}])
        self.assertEqual(rows[0]['kind'],'chart'); self.assertIn('21%',rows[0]['content'])

    def test_tokenizer_normalization_does_not_destroy_table_row_boundaries(self):
        class NormalizingTokenizer(CharTokenizer):
            def decode(self,ids,**kwargs): return ''.join(ids).replace('\n',' ')
        rows=ChunkBuilder(NormalizingTokenizer(),512).build('a.pdf',[{'type':'table','table_body':'<table><tr><td>ID</td><td>Value</td></tr><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>','page_idx':0}])
        self.assertIn('ID | Value\nRows:\nA | 1\nB | 2',rows[0]['content'])

if __name__=='__main__': unittest.main()
