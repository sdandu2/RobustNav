"""Optional live-browser regression. Start the rebuilt application first."""
import argparse


def main():
    from playwright.sync_api import sync_playwright, expect
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width': 1600, 'height': 1000})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(args.url.rstrip('/') + '/#simulation')
        applied = page.get_by_text('Current setup applied · auto-refresh enabled', exact=True)
        expect(applied).to_be_visible(timeout=60000)
        setup = page.locator('.setup')
        def choose(label, value):
            setup.get_by_role('button', name=label, exact=True).click()
            menu = setup.get_by_role('listbox', name=label, exact=True)
            menu.locator(f'[role=option][data-value="{value}"]').click()
        hud = page.locator('.scene-hud')
        page.get_by_role('button', name='Compare', exact=True).click()
        old = page.locator('.comparison .map2d').first.inner_html()
        choose('Environment', 'cluttered')
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('Cluttered')
        expect(hud).to_contain_text('32000')
        assert page.locator('.comparison .map2d').first.inner_html() != old
        choose('Map library', '32001')
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('32001')
        choose('Sensor condition', 'clean')
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('Clean')
        seed = setup.get_by_label('Map seed', exact=True)
        seed.fill('')
        expect(page.get_by_role('alert')).to_contain_text('Enter a whole map seed')
        seed.fill('32002')
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('32002')
        assert page.locator('input[aria-label="Playback position"]').input_value() == '0'
        choose('Environment', 'precision_gates')
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('Precision Gates')
        expect(hud).to_contain_text('93000')
        setup.get_by_role('button', name='Next map').click()
        expect(applied).to_be_visible(timeout=60000)
        expect(hud).to_contain_text('93001')
        assert not errors, errors
        print('PASS: automatic environment, map seed, benchmark and noise changes; invalid input recovery and playback reset')
        browser.close()


if __name__ == '__main__':
    main()
