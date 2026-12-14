from pathlib import Path
import subprocess
class RepositoryTools:
    def __init__(self,root): self.root=Path(root).resolve(strict=True)
    def read_file(self,name):
        path=(self.root/name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file(): raise ValueError('Invalid path')
        if any(x.startswith('.') or any(t in x.lower() for t in ('secret','credential','password','token','key')) for x in path.relative_to(self.root).parts): raise ValueError('Restricted path')
        if path.stat().st_size>200000: raise ValueError('File too large')
        return path.read_text()
    def status(self): return subprocess.check_output(['git','-C',str(self.root),'status','--short','--branch'],text=True,timeout=15)
    def revision(self): return subprocess.check_output(['git','-C',str(self.root),'rev-parse','HEAD'],text=True,timeout=15).strip()
