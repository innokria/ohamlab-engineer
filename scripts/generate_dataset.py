"""Export seed examples and explicitly approved additional CSV records."""
import argparse,csv,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
FIELDS=['instruction','input','output','category','source']
SECRET=re.compile(r'-----BEGIN .*PRIVATE KEY-----|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|(?:api[_-]?key|password|token)\s*[:=]\s*[\"\']?[^\s\"\']{12,}',re.I)
def main():
 p=argparse.ArgumentParser();p.add_argument('--approved-csv',action='append',default=[]);p.add_argument('--out',type=Path,default=Path('output'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 rows=[];seen=set()
 for path in [P.parent/'datasets'/'seed.csv',*map(Path,a.approved_csv)]:
  with path.open(encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f):
    r={k:(r.get(k) or '').strip() for k in FIELDS}
    if not r['instruction'] or not r['output']:raise ValueError('Missing instruction or output')
    if SECRET.search(' '.join(r.values())):raise ValueError('Potential secret detected; review input file')
    key=' '.join(r['instruction'].lower().split())
    if key in seen:continue
    seen.add(key);rows.append(r)
 with (a.out/'train.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 with (a.out/'reviewed_sft.jsonl').open('w',encoding='utf-8') as f:
  for r in rows:
   prompt=r['instruction']+ ('\n'+r['input'] if r['input'] else '')
   f.write(json.dumps({'messages':[{'role':'system','content':'You are OhamLab Engineer.'},{'role':'user','content':prompt},{'role':'assistant','content':r['output']}]},ensure_ascii=False)+'\n')
 print(f'Exported {len(rows)} examples; human review still required.')
if __name__=='__main__':main()
