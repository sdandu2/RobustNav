"""Optional live browser smoke test for the locally built React application.
Run the server in a separate terminal before running this script.
"""
import argparse, json
from pathlib import Path

def main():
    from playwright.sync_api import sync_playwright
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--output',default='reports/web/neon_local');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1600,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(a.url.rstrip('/')+'/#overview');page.wait_for_selector('.hero-caption');assert page.locator('.mission-nav button').count()==6;assert page.locator('[aria-current=page]').get_attribute('aria-label')=='Overview';assert page.get_by_role('button',name='Previous page',exact=True).is_disabled();page.wait_for_selector('.scene-label',timeout=60000);page.screenshot(path=out/'overview.png')
        page.get_by_role('button',name='Next page',exact=True).click();page.wait_for_selector('.result');assert page.evaluate('location.hash')=='#simulation';bar=page.locator('input[aria-label="Playback position"]');box=bar.bounding_box();bar.click(position={'x':int(box['width']*.35),'y':int(box['height']/2)});page.wait_for_timeout(150)
        page.get_by_text('Follow robot',exact=True).click();page.screenshot(path=out/'spatial.png');backend=page.locator('.scene-label').inner_text();assert '3D' in backend or 'WEBGL' in backend
        canvas=page.locator('canvas');before=canvas.evaluate('(c)=>c.toDataURL()');box=canvas.bounding_box();page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2);page.mouse.down();page.mouse.move(box['x']+box['width']/2+70,box['y']+box['height']/2+20,steps=4);page.mouse.up();page.wait_for_timeout(150);assert before!=canvas.evaluate('(c)=>c.toDataURL()'),'Camera should rotate'
        page.get_by_role('button',name='Compare',exact=True).click();assert page.locator('.comparison .map2d').count()==4
        page.get_by_role('button',name='Inspect',exact=True).click();assert page.locator('.inspection').is_visible()
        page.keyboard.press('Alt+4');page.wait_for_selector('.research-band');assert page.locator('.chart').count()==4;assert page.evaluate('location.hash')=='#research';page.go_back();page.wait_for_selector('.workspace');assert page.locator('[aria-current=page]').get_attribute('aria-label')=='Simulation';page.go_forward();page.wait_for_selector('.research-band');assert page.locator('[aria-current=page]').get_attribute('aria-label')=='Research'
        page.get_by_role('button',name='Models',exact=True).click();assert page.locator('.model-grid section').count()==2
        page.get_by_role('button',name='Experiment Lab',exact=True).click();assert page.locator('.batch-count').inner_text().startswith('24')
        page.get_by_role('button',name='Methodology',exact=True).click();assert page.locator('.method-list article').count()==6;assert page.get_by_role('button',name='Next page',exact=True).is_disabled()
        page.get_by_role('button',name='Simulation',exact=True).click();page.get_by_role('button',name='Spatial',exact=True).click();page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(200);assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert not errors, errors
        result={'status':'pass','renderer':backend,'mode':'live local React production build','checks':['overview','mission rail','previous and next chapter','keyboard navigation','hash routes','browser history','simulation','camera orbit','follow robot','comparison','inspection','research','models','experiment configuration','methodology','mobile overflow','no JS errors']};(out/'test.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));browser.close()
if __name__=='__main__':main()
