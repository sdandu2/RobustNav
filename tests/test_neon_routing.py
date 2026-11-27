from fastapi.testclient import TestClient
from robustnav import webapp

def test_react_build_selection_and_legacy_fallback(tmp_path,monkeypatch):
    monkeypatch.setattr(webapp,'ROOT',tmp_path)
    web=tmp_path/'web';web.mkdir();(web/'index.html').write_text('legacy')
    client=TestClient(webapp.app)
    assert client.get('/').text=='legacy'
    (web/'neon').mkdir();(web/'neon/index.html').write_text('react build')
    assert client.get('/').text=='react build'
    assert client.get('/legacy').text=='legacy'
