"""Verify M7 files and research preservation without rerunning all experiments."""
from pathlib import Path
import hashlib,json
from robustnav.webapp import ROOT,catalog,research

def main():
    expected=json.loads((ROOT/'reports/web/frozen_sha256.json').read_text())
    for path,h in expected.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,path
    data=research(); assert len(catalog())==90 and len(data['figures'])==26
    assert [data[k]['episodes'] for k in ('standard','advanced','crossed')]==[1080,3600,2160]
    for k in ('standard','advanced','crossed'):
        assert sum(r['n'] for r in data[k]['rows'])==data[k]['episodes']
    print(json.dumps(dict(status='pass',preserved_checkpoint_files=len(expected),maps=len(catalog()),research_figures=len(data['figures']),primary_episodes=4680,crossed_episodes=2160),indent=2))
if __name__=='__main__': main()
