# RobustNav Neon / React frontend

Requires Node.js 20.19+ or 22.12+ and npm. The Python backend and existing model/data files must already be installed. From the repository root:

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run build
Set-Location ..
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m scripts.audit_web
& .\.venv\Scripts\python.exe -m scripts.run_web
```

Open http://127.0.0.1:8000. Vite builds the production frontend into `web/neon/`; FastAPI automatically serves it at `/` when built. The previous interface remains at `/legacy`. No Streamlit, remote assets, or runtime CDN dependencies. Use the separate `scripts.test_neon_browser` module with the server running and Playwright/Chromium installed for live validation.

## Architecture
- React 18, typed API interfaces, Vite, native WebGL and CSS. `scene.ts` generates physical-world meshes and uses a 3D orthographic camera, with a CPU Canvas fallback using the same meshes and camera when WebGL cannot initialize. Rendering does not advance physics.
- The geometry, robot pose, time, trajectory, sensor rays and MLP activations are obtained from the existing Python lab endpoint. Walls are extruded visually; the simulation remains 2D. The clearance field is geometric proximity, not a learned costmap. Missing rays are dashed and do not represent measured distance. Overlay robots are independent simulated episodes, not interacting robots.
- Research graphs read actual frozen CSV aggregates through `/api/research`; user batches use `/api/lab/batch` and are separate. The mockup's invented example metrics were not used.
- The existing dashboard is preserved as a fallback. The new UI includes custom sensor faults, map editing, batch execution/export, network activations and all six pages.

## Verification status
59 Python tests passed; 148-file checkpoint audit passed. `scene.ts` and `types.ts` passed strict TypeScript checking with the installed compiler. The TSX was transpiled and rendered in Chromium using an offline React 16 compatibility fixture (not included in the package) with real API responses. Overview, simulation, playback position, follow-camera, comparison, inspection, research, models, methodology and batch configuration rendered successfully in that fixture. Browser hardware WebGL was unavailable, so screenshots use the software 3D renderer. The modern React 18/Vite install, full type check, production build, real WebGL path, and live browser integration require a local Windows run. The npm registry and localhost browser navigation are blocked in the development environment. No claim that these unrun checks passed. `npm install` will generate the package lock; no lock is fabricated.

## Mission navigation

Use the numbered mission rail to switch between all six sections. The workspace groups the interactive tools separately from the study. Previous/next chapter buttons and Alt+1 through Alt+6 provide alternative navigation. Hash URLs (for example `/#simulation` and `/#research`) support direct navigation and browser Back/Forward. Changing pages pauses playback without discarding the current simulation or experiment settings. On narrow screens the rail collapses to icons and becomes a compact labeled navigation strip on phones. Reduced-motion preferences disable the page transition.

This patch changes the React component, CSS and optional browser smoke test only; the simulation engine, API, model artifacts and benchmark data are unchanged. Run `npm.cmd run build` in `frontend` after applying the patch.

## Automatic scenario refresh

Editing any run configuration triggers a new Python episode after 400 ms without further edits. The last completed scene stays visible with an explicit updating/stale label; playback is disabled until the selected settings have been applied. Newer edits invalidate older responses. Invalid seed, time-limit or controller selection is rejected before execution. Successful refresh resets playback to step zero and retains the selected controller if available. The Run comparison button remains a manual rerun/retry. Geometry changes only with environment/map settings; noise and model settings affect trajectories, commands and observations, not obstacle positions. The optional live test is `python -m scripts.check_auto_refresh` (run with server already running and Playwright installed).

### Expanded map library

The React environment selector now separates the original seven research families from six exploratory families (warehouse aisles, slalom course, four rooms, precision gates, double switchback and central island). Each new family has ten prequalified seeded maps in `data/exploratory_catalog.json`. The Map library dropdown, Next map and New seed buttons all use the existing automatic refresh path. The original 90 research maps, benchmarks and trained models are untouched. New maps use the existing 12 × 8 m world, robot geometry and A* clearance; they are exploratory and no outcome-based filtering was used to create the library. A custom seed may require generation retries or return a feasibility error. The optional `python -m scripts.check_auto_refresh` live-browser check includes selecting a new family and advancing to its next map.
