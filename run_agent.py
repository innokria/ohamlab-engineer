import argparse,json
from inference.model import LocalModel
from rag.live import Brain
from agent.engine import Engine

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',required=True); p.add_argument('--db',default='.ohamlab/index.sqlite'); p.add_argument('--adapter',default='rahul7star/ohamlab-engineer-adapter'); p.add_argument('question'); a=p.parse_args()
    print(json.dumps(Engine(LocalModel(a.adapter),Brain(a.repo,a.db)).run(a.question),indent=2))
if __name__=='__main__':main()
