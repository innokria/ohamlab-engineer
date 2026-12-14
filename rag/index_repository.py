import sqlite3,json,argparse
from pathlib import Path
def main():
    p=argparse.ArgumentParser(); p.add_argument('corpus'); p.add_argument('--db',default='rag/index.sqlite'); a=p.parse_args()
    with sqlite3.connect(a.db) as db:
        db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(path, commit_id, line, text)')
        db.execute('DELETE FROM chunks')
        with open(a.corpus) as f:
            for row in map(json.loads,f): db.execute('INSERT INTO chunks VALUES (?,?,?,?)',(row['path'],row['commit'],row['line'],row['text']))
if __name__=='__main__': main()
