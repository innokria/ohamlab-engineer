import tempfile,subprocess,unittest,json
from pathlib import Path
from rag.live import Brain,safe_text
from agent.engine import Engine
class TestAgent(unittest.TestCase):
    def test_read_loop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'repo';root.mkdir();subprocess.run(['git','init','-q',str(root)],check=True)
            (root/'main.py').write_text('def packaging(): return 42\n');subprocess.run(['git','-C',str(root),'add','.'],check=True);subprocess.run(['git','-C',str(root),'-c','user.name=Test','-c','user.email=test@example.com','commit','-qm','fixture'],check=True)
            b=Brain(root,Path(d)/'index.sqlite');b.refresh();self.assertEqual(b.search('packaging')[0]['path'],'main.py')
            with self.assertRaises(ValueError):safe_text(root,'../index.sqlite')
            replies=iter(['{"tool":"read","path":"main.py"}','{"tool":"finish","answer":"main.py:1"}']);r=Engine(lambda _:next(replies),b).run('packaging');self.assertEqual(r['status'],'answered_unverified');self.assertIn('return 42',r['trace'][0]['result'])
            r=Engine(lambda _:'{"tool":"shell","command":"rm -rf /"}',b,max_steps=1).run('test');self.assertEqual(r['status'],'incomplete')
if __name__=='__main__':unittest.main()
