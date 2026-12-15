import argparse,time,uuid,threading
from fastapi import FastAPI, HTTPException
from inference.model import LocalModel

def create_app(model):
    app=FastAPI(); lock=threading.Lock(); name='ohamlab-engineer'
    @app.get('/v1/models')
    def models():return {'object':'list','data':[{'id':name,'object':'model','owned_by':'ohamlab'}]}
    @app.post('/v1/chat/completions')
    def chat(body:dict):
        if body.get('stream') or body.get('tools'):raise HTTPException(400,'Streaming and native tool calls are not implemented')
        if body.get('model')!=name or not isinstance(body.get('messages'),list):raise HTTPException(400,'Invalid model or messages')
        with lock: answer=model(body['messages'])
        return {'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':name,'choices':[{'index':0,'message':{'role':'assistant','content':answer},'finish_reason':'stop'}]}
    return app
if __name__=='__main__':
    import uvicorn
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8080);p.add_argument('--adapter',default='rahul7star/ohamlab-engineer-adapter');a=p.parse_args();uvicorn.run(create_app(LocalModel(a.adapter)),host='127.0.0.1',port=a.port)
