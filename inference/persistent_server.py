import os, threading
from fastapi import FastAPI, HTTPException
from persistent import Brain, model
app=FastAPI(); lock=threading.Lock(); llm=None
@app.post('/v1/chat/completions')
def chat(body:dict):
    global llm
    if body.get('stream'):raise HTTPException(400,'Streaming not supported')
    q=next((m['content'] for m in reversed(body['messages']) if m['role']=='user'),None)
    if not isinstance(q,str):raise HTTPException(400,'Text user message required')
    with lock:
        if llm is None:llm=model()
        b=Brain(os.getenv('OHAM_BRAIN','brain'))
        try:r=b.ask(llm,q,body.get('user','default'))
        finally:b.db.close()
    return {'id':'ohamlab-response','object':'chat.completion','model':'ohamlab-engineer','choices':[{'index':0,'message':{'role':'assistant','content':r['answer']},'finish_reason':'stop'}],'sources':r['sources']}
@app.get('/v1/models')
def models():return {'object':'list','data':[{'id':'ohamlab-engineer','object':'model'}]}
