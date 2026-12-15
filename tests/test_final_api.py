from fastapi.testclient import TestClient
from persistent import Brain, system_prompt, ROOT
from inference.persistent_server import app

def test_service(tmp_path,monkeypatch):
    monkeypatch.setenv('OHAM_BRAIN',str(tmp_path/'brain'))
    monkeypatch.setenv('OHAM_API_KEY','fixture-key')
    src=tmp_path/'repo'; src.mkdir(); (src/'runtime.py').write_text('def launch_plugin():\n    return "fixture"\n')
    b=Brain(tmp_path/'brain'); b.ingest(src,'fixture:main','abc'); b.db.close()
    c=TestClient(app); h={'Authorization':'Bearer fixture-key'}
    assert c.get('/health').status_code==401
    assert c.get('/health',headers=h).json()['status']=='ok'
    r=c.post('/v1/knowledge/search',headers=h,json={'query':'launch_plugin'}).json()['results']
    assert r[0]['path']=='runtime.py' and r[0]['revision']=='abc'
    assert c.get('/v1/knowledge/status',headers=h).json()['counts']['knowledge']==1
    assert c.get('/v1/knowledge/chunks',headers=h).json()['results']
    assert c.post('/v1/knowledge/search',headers=h,json={'query':'nonexistentxyz'}).json()['results']==[]
    assert 'Rahul Singh' in system_prompt()
    for name in ('create_agent','install_agent','harness_integration','test_agent'):
        assert (ROOT/'prompts'/f'{name}.md').is_file()
