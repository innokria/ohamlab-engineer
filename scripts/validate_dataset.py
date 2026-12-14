import json,sys
from pathlib import Path
rows=[json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
assert rows,'Empty dataset'
seen=set()
for i,r in enumerate(rows,1):
    if 'messages' in r:
        m=r['messages']; assert m and m[-1]['role']=='assistant' and any(x['role']=='user' for x in m),i
        assert all(x['role'] in ('system','user','assistant') and isinstance(x['content'],str) and x['content'].strip() for x in m),i
    else: assert all(k in r and r[k] for k in ('prompt','chosen','rejected')) and r['chosen']!=r['rejected'],i
    key=json.dumps(r,sort_keys=True); assert key not in seen,f'Duplicate row {i}'; seen.add(key)
print(f'{len(rows)} structurally valid rows; semantic review still required')
