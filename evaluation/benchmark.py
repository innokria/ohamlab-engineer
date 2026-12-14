import argparse,json
from pathlib import Path
def read(path): return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
p=argparse.ArgumentParser(); p.add_argument('--predictions',required=True); p.add_argument('--cases',default='evaluation/test_cases.jsonl'); a=p.parse_args()
cases=read(a.cases); preds={x['id']:x['answer'] for x in read(a.predictions)}
passed=0
for c in cases:
    ok=all(k.lower() in preds.get(c['id'],'').lower() for k in c['required']); passed+=ok; print(c['id'], 'PASS' if ok else 'FAIL')
print(f'Keyword smoke test: {passed}/{len(cases)}; not functional correctness')
