import sqlite3, subprocess, re
from pathlib import Path
EXT={'.py','.ts','.tsx','.js','.jsx','.mjs','.cjs','.md','.yaml','.yml','.json','.sh','.toml','.rs','.go'}
DENY={'.git','node_modules','dist','build','runtime','.venv','coverage'}
def allowed(path):
    p=Path(path)
    return p.suffix in EXT and not any(x in DENY or x.startswith('.') or re.search(r'(^|[-_.])(secret|credentials?|password|token|private[-_]?key)([-_.]|$)',x,re.I) for x in p.parts) and p.name not in {'pnpm-lock.yaml','package-lock.json'}
def safe_text(root,name):
    p=root/name
    if not allowed(name) or not p.resolve().is_relative_to(root) or p.is_symlink() or not p.is_file() or p.stat().st_size>200000: raise ValueError('Restricted or missing file')
    s=p.read_text(errors='replace')
    if re.search(r'-----BEGIN .*PRIVATE KEY-----|(?:api[_-]?key|password|secret|token)\s*[:=]\s*[\"\'][^\"\']{12,}[\"\']',s,re.I): raise ValueError('Potential secret')
    return s
class Brain:
    def __init__(self,root,db):
        self.root=Path(root).resolve(strict=True); self.db=Path(db); self.db.parent.mkdir(parents=True,exist_ok=True)
    def refresh(self):
        names=subprocess.check_output(['git','-C',str(self.root),'ls-files','-z']).decode().split('\0')
        self.commit=subprocess.check_output(['git','-C',str(self.root),'rev-parse','HEAD'],text=True).strip()
        with sqlite3.connect(self.db) as c:
            c.execute('CREATE VIRTUAL TABLE IF NOT EXISTS live USING fts5(path, line UNINDEXED, text, commit_id UNINDEXED)'); c.execute('DELETE FROM live')
            for name in names:
                if not name: continue
                try: lines=safe_text(self.root,name).splitlines()
                except (ValueError,OSError): continue
                for i in range(0,len(lines),35):
                    c.execute('INSERT INTO live VALUES (?,?,?,?)',(name,i+1,'\n'.join(lines[i:i+50]),self.commit))
    def search(self,q,k=5):
        terms=list(dict.fromkeys(re.findall(r'[A-Za-z0-9_]{2,}',q)))[:32]
        if not terms:return []
        with sqlite3.connect(self.db) as c:
            c.row_factory=sqlite3.Row
            return [dict(r) for r in c.execute('SELECT * FROM live WHERE live MATCH ? ORDER BY bm25(live) LIMIT ?',(' OR '.join('"'+t+'"' for t in terms),k))]
