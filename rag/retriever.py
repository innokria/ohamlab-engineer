import sqlite3,re,argparse,json
def retrieve(query,db_path='rag/index.sqlite',limit=5):
    terms=re.findall(r'\w+',query)
    if not terms: return []
    with sqlite3.connect(db_path) as db:
        db.row_factory=sqlite3.Row
        return [dict(r) for r in db.execute('SELECT * FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks) LIMIT ?',(' OR '.join('"'+t+'"' for t in terms),limit))]
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('query'); p.add_argument('--db',default='rag/index.sqlite'); a=p.parse_args(); print(json.dumps(retrieve(a.query,a.db),indent=2))
