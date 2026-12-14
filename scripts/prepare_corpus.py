import argparse, subprocess, json, re
from pathlib import Path
ALLOWED={'.md','.ts','.tsx','.js','.mjs','.cjs','.py','.sh','.yaml','.yml','.json','.toml','.rs'}
SECRET=re.compile(r'(?i)(api[_-]?key|token|password|secret)\s*[=:]\s*["\']?[^\s"\']{8,}|-----BEGIN .*PRIVATE KEY-----|hf_[A-Za-z0-9]{15,}|gh[pousr]_[A-Za-z0-9]{15,}')
def main():
    a=argparse.ArgumentParser(); a.add_argument('repo'); a.add_argument('--out',default='datasets/corpus.jsonl'); args=a.parse_args()
    root=Path(args.repo).resolve(); git=lambda *x: subprocess.check_output(['git','-C',str(root),*x])
    rev=git('rev-parse','HEAD').decode().strip(); paths=git('ls-tree','-r','--name-only','-z',rev).decode().split('\0')
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); count=0
    with out.open('w') as f:
        for name in paths:
            path=Path(name)
            if path.suffix not in ALLOWED or any(x in {'vendor','node_modules','dist','build'} for x in path.parts) or any(x in name.lower() for x in ['.env','credential','secret','lock.json','lock.yaml']): continue
            raw=git('show',f'{rev}:{name}')
            if len(raw)>200000: continue
            try: content=raw.decode('utf-8')
            except UnicodeError: continue
            if SECRET.search(content): continue
            lines=content.splitlines()
            for i in range(0,len(lines),100):
                f.write(json.dumps({'path':name,'commit':rev,'line':i+1,'text':'\n'.join(lines[i:i+120])})+'\n'); count+=1
    print(f'{count} chunks; manual secret and license review required')
if __name__=='__main__': main()
