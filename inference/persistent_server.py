"""Local knowledge API. Set OHAM_API_KEY before exposing beyond loopback."""
import os, threading, secrets, time
from contextlib import contextmanager
from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel, Field
from persistent import Brain, model, onboard, analyse

def auth(authorization: str = Header(default='')):
    key=os.getenv('OHAM_API_KEY')
    if key and not secrets.compare_digest(authorization, 'Bearer '+key):
        raise HTTPException(401,'Invalid API key')
app=FastAPI(title='OhamLab Engineer Knowledge API',version='2.3',dependencies=[Depends(auth)])
lock=threading.Lock(); llm=None
@contextmanager
def brain():
    with lock:
        b=Brain(os.getenv('OHAM_BRAIN','brain'))
        try: yield b
        finally: b.db.close()
def get_model():
    global llm
    if llm is None: llm=model()
    return llm
class Query(BaseModel):
    query:str=Field(min_length=1,max_length=16000)
    limit:int=Field(default=10,ge=1,le=100)
    source:str|None=None
class Ask(BaseModel):
    question:str=Field(min_length=1,max_length=16000)
    session:str=Field(default='default',max_length=200)
class Learn(BaseModel):
    refresh:bool=False
class Analysis(BaseModel):
    limit:int=Field(default=10,ge=1,le=100)
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/v1/knowledge/status')
def status():
    with brain() as b:return {'counts':b.status(),'sources':[dict(r) for r in b.db.execute('SELECT * FROM onboarding')],'revisions':[dict(r) for r in b.db.execute('SELECT * FROM revisions')]}
@app.post('/v1/knowledge/search')
def search(q:Query):
    with brain() as b:
        import re
        terms=list(dict.fromkeys(re.findall(r'[A-Za-z0-9_]{2,}',q.query)))[:24]
        if not terms:return {'results':[]}
        sql='SELECT * FROM knowledge WHERE knowledge MATCH ?'; args=[' OR '.join('"'+t+'"' for t in terms)]
        if q.source:sql+=' AND source=?';args.append(q.source)
        rows=b.db.execute(sql+' ORDER BY bm25(knowledge) LIMIT ?',(*args,q.limit)).fetchall()
        results=[]
        for row in rows:
            r=dict(row); rev=b.db.execute('SELECT revision FROM revisions WHERE source=?',(r['source'],)).fetchone();r['revision']=rev[0] if rev else None
            f=b.db.execute('SELECT body FROM findings WHERE source=? AND path=? AND line=?',(r['source'],r['path'],r['line'])).fetchone();r['unverified_analysis']=f[0] if f else None;results.append(r)
        return {'results':results}
@app.get('/v1/knowledge/chunks')
def chunks(offset:int=0,limit:int=50,source:str|None=None):
    if offset<0 or not 1<=limit<=100:raise HTTPException(422,'Invalid pagination')
    with brain() as b:
        sql='SELECT * FROM knowledge';args=[]
        if source:sql+=' WHERE source=?';args.append(source)
        rows=b.db.execute(sql+' ORDER BY source,path,line LIMIT ? OFFSET ?',(*args,limit+1,offset)).fetchall()
        return {'results':[dict(r) for r in rows[:limit]],'next_offset':offset+limit if len(rows)>limit else None}
@app.post('/v1/knowledge/ask')
def ask(q:Ask):
    with brain() as b:return b.ask(get_model(),q.question,q.session)
@app.post('/v1/knowledge/learn')
def learn(q:Learn):
    with brain() as b:
        onboard(b,q.refresh);return {'counts':b.status(),'sources':[dict(r) for r in b.db.execute('SELECT * FROM onboarding')]}
@app.post('/v1/knowledge/analyse')
def analysis(q:Analysis):
    with brain() as b:return {'analysed':analyse(b,get_model(),q.limit),'counts':b.status()}
@app.post('/v1/chat/completions')
def chat(body:dict):
    if body.get('stream'):raise HTTPException(400,'Streaming not supported')
    if body.get('tools'):raise HTTPException(400,'Native tool calling not supported')
    q=next((m.get('content') for m in reversed(body.get('messages',[])) if m.get('role')=='user'),None)
    if not isinstance(q,str):raise HTTPException(400,'Text user message required')
    r=ask(Ask(question=q,session=body.get('user') or 'default'))
    return {'id':'ohamlab-'+secrets.token_hex(8),'created':int(time.time()),'object':'chat.completion','model':'ohamlab-engineer','choices':[{'index':0,'message':{'role':'assistant','content':r['answer']},'finish_reason':'stop'}],'sources':r['sources']}
@app.get('/v1/models')
def models():return {'object':'list','data':[{'id':'ohamlab-engineer','object':'model','owned_by':'ohamlab'}]}
