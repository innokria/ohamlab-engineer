"""Persistent read-only repository intelligence; run python persistent.py --help."""
import argparse, csv, hashlib, json, os, re, sqlite3, subprocess
from pathlib import Path
from rag.live import safe_text
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'sources.json').read_text())
AGENT=json.loads((ROOT/'agent.json').read_text())
def prompt(name):
    return (ROOT/'prompts'/f'{name}.md').read_text()
def system_prompt():
    return (ROOT/AGENT['system_prompt']).read_text()
class Brain:
    def __init__(self, directory='brain'):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.directory/'knowledge.db'); self.db.row_factory=sqlite3.Row
        self.db.executescript('CREATE TABLE IF NOT EXISTS findings(source TEXT,path TEXT,line INTEGER,digest TEXT,body TEXT,PRIMARY KEY(source,path,line)); CREATE TABLE IF NOT EXISTS onboarding(source TEXT PRIMARY KEY,state TEXT,detail TEXT); CREATE TABLE IF NOT EXISTS files(source TEXT,path TEXT,digest TEXT,PRIMARY KEY(source,path)); CREATE VIRTUAL TABLE IF NOT EXISTS knowledge USING fts5(source UNINDEXED,path UNINDEXED,line UNINDEXED,body); CREATE TABLE IF NOT EXISTS history(session TEXT,question TEXT,answer TEXT); CREATE TABLE IF NOT EXISTS revisions(source TEXT PRIMARY KEY,revision TEXT);')
    def ingest(self, root, source, revision='local snapshot'):
        root=Path(root).resolve(); seen=set(); changed=0; skipped=0
        for p in root.rglob('*'):
            if not p.is_file(): continue
            name=p.relative_to(root).as_posix()
            try: body=safe_text(root,name)
            except (ValueError,OSError): skipped+=1; continue
            seen.add(name); digest=hashlib.sha256(body.encode()).hexdigest()
            old=self.db.execute('SELECT digest FROM files WHERE source=? AND path=?',(source,name)).fetchone()
            if old and old[0]==digest: continue
            self.db.execute('DELETE FROM knowledge WHERE source=? AND path=?',(source,name))
            self.db.execute('DELETE FROM findings WHERE source=? AND path=?',(source,name))
            lines=body.splitlines()
            for i in range(0,len(lines),35): self.db.execute('INSERT INTO knowledge VALUES(?,?,?,?)',(source,name,i+1,'\n'.join(lines[i:i+50])))
            self.db.execute('INSERT OR REPLACE INTO files VALUES(?,?,?)',(source,name,digest)); changed+=1
        for row in self.db.execute('SELECT path FROM files WHERE source=?',(source,)).fetchall():
            if row[0] not in seen:
                for table in ('files','knowledge','findings'): self.db.execute(f'DELETE FROM {table} WHERE source=? AND path=?',(source,row[0]))
        self.db.execute('INSERT OR REPLACE INTO revisions VALUES(?,?)',(source,revision)); self.db.commit()
        return dict(source=source,files=len(seen),changed=changed,skipped=skipped)
    def dataset(self):
        from huggingface_hub import hf_hub_download
        cfg=CONFIG['dataset']; p=hf_hub_download(cfg['repository'],cfg['filename'],repo_type='dataset',token=os.getenv('HF_TOKEN'))
        with open(p,encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        if len(rows)!=5000: raise ValueError(f'Expected 5000 rows, got {len(rows)}')
        with self.db:
            self.db.execute('DELETE FROM knowledge WHERE source=?',('supplementary dataset',))
            self.db.executemany('INSERT INTO knowledge VALUES(?,?,?,?)', [('supplementary dataset',r.get('source','CSV'),i+2,r['instruction']+'\n'+r['output']) for i,r in enumerate(rows)])
        return len(rows)
    def search(self,q,k=6):
        terms=list(dict.fromkeys(re.findall(r'[A-Za-z0-9_]{2,}',q)))[:24]
        if not terms:return []
        return [dict(r) for r in self.db.execute('SELECT * FROM knowledge WHERE knowledge MATCH ? ORDER BY bm25(knowledge) LIMIT ?',(' OR '.join('"'+t+'"' for t in terms),k))]
    def ask(self,model,q,session='default'):
        history=self.db.execute('SELECT question,answer FROM history WHERE session=? ORDER BY rowid DESC LIMIT 4',(session,)).fetchall()
        evidence=self.search(q);
        for e in evidence:
            rev=self.db.execute('SELECT revision FROM revisions WHERE source=?',(e['source'],)).fetchone(); e['revision']=rev[0] if rev else None
            finding=self.db.execute('SELECT body FROM findings WHERE source=? AND path=? AND line=?',(e['source'],e['path'],e['line'])).fetchone()
            if finding:e['unverified_analysis']=finding[0]
        messages=[{'role':'system','content':system_prompt()}]
        for r in reversed(history): messages.extend([{'role':'user','content':r[0]},{'role':'assistant','content':r[1]}])
        messages.append({'role':'user','content':q+'\nEvidence:\n'+json.dumps(evidence)[:14000]}); answer=model(messages)
        with self.db:self.db.execute('INSERT INTO history VALUES(?,?,?)',(session,q,answer))
        return {'answer':answer,'sources':[{k:r[k] for k in ('source','path','line')} for r in evidence]}
    def status(self):return {t:self.db.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in ('files','knowledge','history','revisions','findings','onboarding')}
    def export(self,path):
        import torch
        torch.save({'format':'ohamlab-brain-v1','tables':{t:[list(r) for r in self.db.execute(f'SELECT * FROM {t}')] for t in ('files','knowledge','history','revisions','findings','onboarding')}},path)
    def restore(self,path):
        import torch
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['format']!='ohamlab-brain-v1':raise ValueError('Unknown format')
        with self.db:
            for t,n in [('files',3),('knowledge',4),('history',3),('revisions',2),('findings',5),('onboarding',3)]:
                self.db.execute(f'DELETE FROM {t}'); self.db.executemany(f'INSERT INTO {t} VALUES('+','.join('?'*n)+')',data['tables'].get(t,[]))
def model():
    from inference.merged import MergedModel
    return MergedModel(os.getenv('OHAM_MODEL',CONFIG['model']))
def onboard(b, refresh=False):
    jobs=[(item,branch) for item in CONFIG['repositories'] for branch in item['branches']]
    for item,branch in jobs:
        source=item['name']+':'+branch
        prior=b.db.execute('SELECT state FROM onboarding WHERE source=?',(source,)).fetchone()
        if prior and prior[0]=='complete' and not refresh:continue
        try:
            dest=b.directory/'repos'/(item['name']+'-'+branch.replace('/','-'));dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():subprocess.run(['git','clone','--depth','1','--branch',branch,item['url'],str(dest)],check=True,timeout=600)
            else:subprocess.run(['git','-C',str(dest),'pull','--ff-only'],check=True,timeout=600)
            rev=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip(); result=b.ingest(dest,source,rev)
            state='complete';detail=json.dumps(result)
        except Exception as e: b.db.rollback();state='failed';detail=str(e)
        with b.db:b.db.execute('INSERT OR REPLACE INTO onboarding VALUES(?,?,?)',(source,state,detail))
        print(source,state,detail)
    source='supplementary dataset';prior=b.db.execute('SELECT state FROM onboarding WHERE source=?',(source,)).fetchone()
    if refresh or not prior or prior[0]!='complete':
        try:detail=str(b.dataset());state='complete'
        except Exception as e:state='failed';detail=str(e)
        with b.db:b.db.execute('INSERT OR REPLACE INTO onboarding VALUES(?,?,?)',(source,state,detail))
        print(source,state,detail)
def analyse(b,llm,limit):
    rows=b.db.execute("SELECT k.* FROM knowledge k LEFT JOIN findings f ON k.source=f.source AND k.path=f.path AND k.line=f.line WHERE f.source IS NULL AND k.source!='supplementary dataset' ORDER BY CASE WHEN k.path LIKE '%README%' OR k.path LIKE '%package.json' THEN 0 ELSE 1 END,k.source,k.path,k.line LIMIT ?",(limit,)).fetchall()
    for r in rows:
        evidence=dict(r); rev=b.db.execute('SELECT revision FROM revisions WHERE source=?',(r['source'],)).fetchone();evidence['revision']=rev[0] if rev else None
        answer=llm([{'role':'system','content':system_prompt()+'\n'+prompt('initial_learning')+'\n'+prompt('repository_analysis')+'\n'+prompt('knowledge_extraction')+'\n'+prompt('knowledge_validation')+'\n'+prompt('continuous_learning')},{'role':'user','content':json.dumps(evidence)}])
        with b.db:b.db.execute('INSERT OR REPLACE INTO findings VALUES(?,?,?,?,?)',(r['source'],r['path'],r['line'],hashlib.sha256(r['body'].encode()).hexdigest(),answer))
    return len(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--brain',default='brain');s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('learn');a.add_argument('--local');a.add_argument('--dataset',action='store_true');a.add_argument('--all',action='store_true')
    s.add_parser('onboard');s.add_parser('status');a=s.add_parser('analyse');a.add_argument('--limit',type=int,default=AGENT['analysis_batch'])
    a=s.add_parser('chat');a.add_argument('question',nargs='?');a.add_argument('--session',default='default');a.add_argument('--no-onboard',action='store_true')
    for cmd in ('export','restore'):s.add_parser(cmd).add_argument('path')
    a=p.parse_args();b=Brain(a.brain)
    if a.cmd=='learn':
        if a.local:print(b.ingest(a.local,'local:'+str(Path(a.local).resolve())))
        if a.all:onboard(b,True)
        elif a.dataset:print('Dataset rows:',b.dataset())
    elif a.cmd=='onboard':onboard(b)
    elif a.cmd=='status':print(json.dumps({'counts':b.status(),'sources':[dict(r) for r in b.db.execute('SELECT * FROM onboarding')]},indent=2))
    elif a.cmd=='analyse':print('Analysed chunks:',analyse(b,model(),max(0,a.limit)))
    elif a.cmd=='chat':
        if AGENT['onboarding_on_start'] and not a.no_onboard:onboard(b)
        llm=model()
        if a.question:print(json.dumps(b.ask(llm,a.question,a.session),indent=2))
        else:
            while True:
                try:q=input('You: ')
                except (EOFError,KeyboardInterrupt):break
                if q.strip() in ('exit','quit'):break
                if q.strip():print(b.ask(llm,q,a.session)['answer'])
    elif a.cmd=='export':b.export(a.path)
    elif a.cmd=='restore':b.restore(a.path)
if __name__=='__main__':main()
