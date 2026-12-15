import json, os, urllib.request
base=os.getenv('OHAM_API_URL','http://127.0.0.1:8080').rstrip('/')
def call(path, body=None):
    headers={'Content-Type':'application/json'}
    if os.getenv('OHAM_API_KEY'): headers['Authorization']='Bearer '+os.environ['OHAM_API_KEY']
    with urllib.request.urlopen(urllib.request.Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers=headers),timeout=60) as r: return json.load(r)
assert call('/health')['status']=='ok'
status=call('/v1/knowledge/status'); print(json.dumps(status,indent=2))
results=call('/v1/knowledge/search',{'query':'plugin runtime session','limit':5})['results']
print(json.dumps(results,indent=2)); assert results, 'No search evidence: inspect onboarding and try a source-specific query'
assert status['counts']['knowledge']>0
assert status['sources'] and all(s['state']=='complete' for s in status['sources']), 'Onboarding incomplete'
print('API smoke checks passed; semantic accuracy still requires review')
