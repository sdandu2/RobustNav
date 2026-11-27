# Navigation Studio — design and validation review

This revision is a presentation and interaction update to the previous M7 Overhaul checkpoint. It does not change Python simulation physics, trained model files, benchmark data, or published research figures.

## Product design rationale

- Prioritize the primary task (choose environment, noise, run, inspect) over advanced setup. Progressive disclosure keeps custom sensor faults and seeds available without overwhelming first-time visitors.
- Use the user-selected slate blue, turquoise, charcoal, cyber pink and pale cyan as a restrained palette; reserve bright accents for interaction and controller identification.
- Group controls by scenario, playback, display, and view. Distinguish edited settings from the active computed trajectory. Display measured completion status at the synchronized playback position.
- Use physically scaled maps with marked start/goal, visible reference routes, and color-coded controller paths. Provide direct inspection and optional full-width workspace.
- Add a rotatable orthographic spatial projection with camera azimuth/elevation controls and synchronized velocity/steering history, true received sensor values, and actual fitted hidden-layer activations. Wall height and robot appearance are illustrative, not a physical 3D model.
- Make batch sizing explicit; block requests exceeding the existing 60-episode limit. Exploratory runs remain separate from frozen research.
- Use responsive layouts, keyboard step controls, visible focus outlines, and reduced-motion support. No new external frontend dependencies.

## Validation

Run `python -m pytest -q`, `python -m scripts.audit_web`, and optionally `python -m scripts.test_web_browser --output reports/web/local_check` after installing Playwright and Chromium. The browser suite was run in Chromium using real FastAPI TestClient responses via an offline bridge. This is not a direct Windows browser-to-server test. Actual local browser launch and subjective design approval are still required. The spatial projection uses Canvas rather than Three.js/WebGL; depth sorting is approximate and the underlying physics remain 2D. The app computes episodes before playback, rather than streaming live simulation states. No npm or Streamlit dependencies were introduced.
