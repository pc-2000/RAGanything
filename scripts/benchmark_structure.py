"""Structure-aware chunks with exact page provenance, independent of gold QA."""
from __future__ import annotations
import copy, hashlib, json, re
from pathlib import Path
from bs4 import BeautifulSoup

VERSION = 'structure-v1'

def norm(s): return re.sub(r'\s+', ' ', s or '').strip()

def expand_table(html):
    """Expand rowspan/colspan into a rectangular logical grid; keep header rows."""
    soup=BeautifulSoup(html or '', 'html.parser')
    trs=soup.select('tr'); grid=[]; carry={}; header_count=0
    for ri,tr in enumerate(trs):
        cells=tr.find_all(['td','th'],recursive=False)
        row={c:v for c,(v,left) in carry.items() if left>0}
        next_carry={c:(v,left-1) for c,(v,left) in carry.items() if left>1}
        ci=0
        for cell in cells:
            while ci in row: ci+=1
            text=norm(cell.get_text(' ',strip=True))
            rs=max(1,int(cell.get('rowspan',1))); cs=max(1,int(cell.get('colspan',1)))
            for c in range(ci,ci+cs):
                row[c]=text
                if rs>1: next_carry[c]=(text,rs-1)
            ci+=cs
        grid.append([row.get(c,'') for c in range(max(row,default=-1)+1)])
        carry=next_carry
        if tr.find_parent('thead') is not None or (cells and all(c.name=='th' for c in cells)):
            header_count=ri+1
    # MinerU often represents the header with td, including multi-row spans.
    if trs and not header_count:
        header_count=min(len(trs),max([int(c.get('rowspan',1)) for c in trs[0].find_all(['td','th'])] or [1]))
        # A grouped column header is often emitted as td + colspan, with no thead.
        # Keep its following leaf-label row together with the group-label row.
        if len(trs)>1 and any(int(c.get('colspan',1))>1 for c in trs[0].find_all(['td','th'])):
            header_count=max(header_count,2)
    width=max(map(len,grid),default=0)
    return [r+['']*(width-len(r)) for r in grid],header_count

class ChunkBuilder:
    def __init__(self,tokenizer,budget=512):
        self.tok=tokenizer; self.budget=budget; self.audit=[]

    def count(self,s): return len(self.tok.encode(s,add_special_tokens=False))

    def pieces(self,text,limit):
        ids=self.tok.encode(text,add_special_tokens=False)
        # Tokenizer.decode may normalize away table row newlines. Preserve the
        # original string whenever it already fits; decode only true overflow.
        if len(ids)<=limit: return [text]
        return [self.tok.decode(ids[i:i+limit],skip_special_tokens=True) for i in range(0,len(ids),limit)]

    def build(self,doc_id,blocks):
        result=[]; section=''; pending=[]; previous_table=None
        def emit(content,kind,pages,**extra):
            if not content.strip(): return
            prefix=f'Document: {doc_id}\nPDF pages (1-based): {",".join(map(str,sorted(set(pages))))}\n'
            if section: prefix+=f'Section: {section[:180]}\n'
            limit=self.budget-self.count(prefix)-8
            if limit<64: raise ValueError('Metadata exceeds chunk budget')
            for part in self.pieces(content,limit):
                text=prefix+part
                cid='chunk-'+hashlib.md5(text.encode()).hexdigest()
                result.append({'chunk_id':cid,'doc_id':doc_id,'content':text,'kind':kind,
                    'pages':sorted(set(pages)),'section':section,'tokens':self.count(text),**extra})
        def flush():
            if pending:
                emit('\n\n'.join(x[0] for x in pending),'text',[pending[0][1]])
                pending.clear()
        for bi,b in enumerate(blocks):
            page=int(b.get('page_idx',0))+1; kind=b.get('type','text')
            if kind=='text':
                text=norm(b.get('text',''))
                if b.get('text_level'):
                    flush(); section=text; emit(text,'heading',[page]); continue
                if pending and (pending[0][1]!=page or self.count('\n\n'.join(x[0] for x in pending)+'\n'+text)>self.budget-100): flush()
                if self.count(text)>self.budget-100:
                    flush()
                    # Sentence boundaries first; hard token split only for a single long sentence.
                    sentences=re.split(r'(?<=[.!?。！？])\s+',text)
                    group=''
                    for sentence in sentences:
                        if group and self.count(group+' '+sentence)>self.budget-100:
                            emit(group,'text',[page]); group=''
                        group=(group+' '+sentence).strip()
                    emit(group,'text',[page])
                elif text: pending.append((text,page))
                continue
            flush()
            if kind=='table':
                grid,h=expand_table(b.get('table_body',''))
                caption=' '.join(b.get('table_caption',[]) or [])
                header=grid[:h]; body=grid[h:]; inherited=[]
                # Strict continuation: adjacent page, same caption/table number, same columns.
                # Missing/ambiguous caption never causes an automatic merge.
                key=re.search(r'(?:table|表)\s*[\d.]+',caption,re.I)
                key=key.group().lower() if key else ''
                width=max(map(len,grid),default=0)
                adjacent=bool(previous_table and page==previous_table['page']+1 and width==previous_table['width'])
                same_caption=bool(adjacent and key and key==previous_table['key'])
                bbox=b.get('bbox') or []
                prev_bbox=previous_table.get('bbox',[]) if previous_table else []
                boundary_geometry=bool(adjacent and len(bbox)==len(prev_bbox)==4
                    and prev_bbox[3]>=700 and bbox[1]<=300
                    and abs(bbox[0]-prev_bbox[0])<=40 and abs(bbox[2]-prev_bbox[2])<=40)
                numeric_first=bool(grid and sum(bool(re.search(r'\d',c)) for c in grid[0])>=max(1,width-1))
                same_section=bool(previous_table and section and section==previous_table.get('section'))
                inferred_continuation=boundary_geometry and same_section and numeric_first and not key
                if same_caption or inferred_continuation:
                    if header!=previous_table['header']:
                        body=grid
                    header=previous_table['header']; inherited=previous_table['header_pages']
                    self.audit.append({'doc_id':doc_id,'page':page,'action':'inherit_header','from_pages':inherited,'table':key,
                        'rule':'same_table_caption' if same_caption else 'boundary_geometry_same_section_numeric_row'})
                elif boundary_geometry:
                    self.audit.append({'doc_id':doc_id,'page':page,'action':'ambiguous_continuation_preserved_separately','table':key})
                headtext='\n'.join(' | '.join(r) for r in header)
                tid=previous_table['table_id'] if (same_caption or inferred_continuation) else f'{doc_id}:table:{bi}'
                if not grid:
                    self.audit.append({'doc_id':doc_id,'page':page,'action':'empty_table_html','table':tid})
                    emit(caption+'\n'+norm(b.get('table_body','')),'table',[page],table_id=tid)
                    continue
                # Repeat the complete logical header for EVERY row group.
                base=f'Table: {caption}\nColumns:\n{headtext}\nRows:\n'
                base_budget=self.budget-110
                if self.count(base)>base_budget-40:
                    if width<=2:
                        raise ValueError(f'Irreducibly long table header: {tid}; review the preserved original HTML')
                    # Oversized header: partition columns, always repeat column 0 as row key.
                    for col in range(1,width):
                        sub=[r[:1]+r[col:col+1] for r in grid]
                        subhtml='<table>'+''.join('<tr>'+''.join('<td>'+__import__('html').escape(c)+'</td>' for c in r)+'</tr>' for r in sub)+'</table>'
                        nested=copy.deepcopy(b); nested['table_body']=subhtml
                        parts=self.build(doc_id,[nested])
                        for part in parts: part.update(table_id=tid,column_range=[0,col])
                        result.extend(parts)
                    continue
                group=[]; start=0
                def emit_rows(rows,begin,end):
                    emit(base+'\n'.join(rows),'table',[page],table_id=tid,
                        row_range=[begin,end],header_pages=inherited or [page],bbox=b.get('bbox'))
                for ri,row in enumerate(body):
                    line=' | '.join(row)
                    if self.count(base+line)>base_budget:
                        if group: emit_rows(group,start,ri-1); group=[]
                        # Single giant row: repeat header and row key for each cell fragment.
                        room=max(16,base_budget-self.count(base)-self.count(row[0][:120])-15)
                        for col,cell in enumerate(row):
                            for piece in self.pieces(cell,room):
                                emit_rows([f'Row key: {row[0][:120]}; column {col+1}: {piece}'],ri,ri)
                        start=ri+1
                    else:
                        if group and self.count(base+'\n'.join(group+[line]))>base_budget:
                            emit_rows(group,start,ri-1); group=[]; start=ri
                        if not group: start=ri
                        group.append(line)
                if group: emit_rows(group,start,len(body)-1)
                if not body: emit_rows([],0,-1)
                previous_table={'page':page,'key':key,'width':width,'header':header,
                                'header_pages':inherited or [page],'bbox':bbox,'section':section,'table_id':tid}
                if b.get('visual_description'):
                    emit('Table visual transcription: '+b['visual_description'],'table_visual',[page],table_id=tid)
            elif kind in {'image','chart'}:
                captions=' '.join(b.get('image_caption',b.get('chart_caption',[])) or [])
                footnotes=' '.join(b.get('image_footnote',b.get('chart_footnote',[])) or [])
                desc=b.get('visual_description','')
                emit(f'Image caption: {captions}\n{footnotes}\nVisual description: {desc}',
                    kind,[page],image_path=b.get('img_path'),bbox=b.get('bbox'))
            elif kind in {'equation','list','code'}:
                text=b.get('text') or b.get('equation_text') or '\n'.join(str(x) for x in b.get('list_items',[]))
                if b.get('visual_description'): text+='\nVisual description: '+b['visual_description']
                emit(str(text),kind,[page])
            elif b.get('text') or b.get('visual_description'):
                emit(str(b.get('text',''))+'\n'+str(b.get('visual_description','')),kind,[page])
            else:
                self.audit.append({'doc_id':doc_id,'page':page,'action':'unhandled_empty_block','kind':kind})
        flush()
        # Deduplicate identical content only after document and page labels were added.
        return list({r['chunk_id']:r for r in result}.values())

def custom_chunker(tokenizer,content,split_by_character=None,split_by_character_only=False,
                   overlap_token_size=0,max_token_size=1200,**kwargs):
    """LightRAG adapter: JSON stores precomputed chunks, with no second token slicing."""
    rows=json.loads(content)
    return [{'tokens':len(tokenizer.encode(r['content'])),'content':r['content'],
             'chunk_order_index':i} for i,r in enumerate(rows)]
