# Anantara

Explainable exoplanet triage. Upload a Kepler/TESS light curve and/or a JWST/Hubble transmission spectrum and Anantara shows the system in 3D:

1. **Transit vetting** – is the dip planet-like? (Model B, 1D CNN, Grad-CAM in the notebook)
2. **Orbit and habitable zone** – Kepler's third law and Kopparapu et al. (2013)
3. **Gravity and Cosmic Shoreline** – escape velocity against stellar XUV (Zahnle & Catling 2017)
4. **Atmosphere** – candidate indications for H₂O, CO₂, CH₄, SO₂ (Model A, 2D CNN)

> **Wording rule:** Anantara reports *candidate indications*, never "life found" and never a "detection".

Team S38 · Domain 05

---

## Repository layout

```
README.md  requirements.txt  requirements-api.txt  requirements-dev.txt
src/
  anantara_physics.py     orbit, habitable zone, escape velocity, shoreline (no ML)
  anantara_models.py      Net2D / TransitCNN1D definitions, weight loading, spectrum -> image
  anantara_pipeline.py    light curve -> BLS -> Model B -> physics ; spectrum -> Model A
api/server.py             FastAPI: serves the website AND /api/analyse
web/                      index.html (3D site), config.js, data/planets.json
models/                   modelA_v4.pt, modelA_thresholds.json, model_b_1d.pt, transit_cnn_fold_1..5.pt
data/reference/           NASA Exoplanet Archive tables, derived.csv, false positives, CV results
data/demo/                planets.json (cached demo planets); runs/ for real-run results
data/cache/               views_kepler_tess.npz (Model B training views)
notebooks/                00_data_access, model_b_1d_kepler_tess, model_a_v5_trained, model_a_real_2d, archive/
scripts/                  build_demo_data.py, analyse.py, commit_in_order.sh
tests/                    offline smoke tests (pytest)
Dockerfile  render.yaml  deploy/huggingface/  .github/workflows/
docs/PROJECT_NOTES.md     the original planning notes
```

## Run it locally (3 commands)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is enough
pip install -r requirements-dev.txt
uvicorn api.server:app --port 8000          # then open http://localhost:8000
```

`pytest -q` runs the offline tests (physics self-test, weights load, period recovery, API routes).
Needs internet only for the three.js script on cdnjs.

### What you can upload

| File | Columns | Needed extra |
|---|---|---|
| Light curve (CSV, TSV, or Kepler/TESS `.fits`) | `time`, `flux` (aliases: `pdcsap_flux`, `sap_flux`, `bjd`, …) | Planet name, or star Teff / radius / mass. Otherwise a Sun-like star is **assumed** and the result says so |
| Transmission spectrum (CSV) | `wavelength_um`, `depth_ppm`, `depth_err_ppm` (0.3–6 µm, ≥10 rows) | Planet name (e.g. `K2-18 b`) so the star and orbit can be looked up |

Upload both together for the full result. Planet names are matched against `data/reference/planets.csv` (6,473 archive planets).

### Command line (same pipeline)

```bash
python scripts/analyse.py --name "K2-18 b" --lc kic_lightcurve.fits --spectrum k2-18b_jwst.csv --save-demo
python scripts/build_demo_data.py     # puts real Model B / Model A scores into the cached demo planets
```

## Deploy: the link

Deployable link : https://anantara-ai.onrender.com/

## Training (Colab, free T4 GPU)

Run in this order. Every notebook mounts Drive and keeps its files in `MyDrive/anantara/` (an older folder with the previous project name is renamed automatically by the first cell).

1. `00_data_access.ipynb` – checks the four data connections.
2. `model_a_v5_trained.ipynb` – Model A on simulated spectra (≈25–30 min), writes `modelA_v4.pt` and the CV results.
3. `model_b_1d_kepler_tess.ipynb` – Model B (set both `N_PER_CLASS_*` to 30 for a 20–30 min test), writes `model_b_1d.pt`.
4. `model_a_real_2d.ipynb` – optional, real JWST spectra.

After retraining, copy the `.pt` files into `models/` and update `models/modelA_thresholds.json` from the notebook's printed thresholds.

## Honest status (put this in front of judges)

| Part | Status |
|---|---|
| Physics module | Self-test passes (Earth and Venus retained, Mars on the line). The shoreline constant K is anchored on Mars: a **modelling choice**, not a published fit. The L^0.4 XUV scaling is **unverified** against the paper |
| Model A (2D CNN) | Trained on **simulated** spectra only. Held-out simulated test: precision 0.88, recall 0.66. File-style stress test: precision **0.71** (below the 0.90 target), recall 0.63. 3-fold CV precision 0.87–0.93. **Not yet validated on real spectra** (0 real spectra were loaded). Proof of concept |
| Model B (1D CNN) | Weights load and run. On the cached Kepler views it scores the 22 known false positives lower (mean 0.22) than the rest (0.52), which is a sanity check, not a metric. Test AUC from the notebook run was not in the files provided: record it in this table |
| Demo planets | Orbit, habitable zone, escape velocity and shoreline come from real archive parameters. Their **detection and molecule scores are placeholders** (marked `placeholder` in the JSON and on the page) until you run `scripts/analyse.py` on real files |
| Not connected | Stellar XUV from MUSCLES (`xuv.csv` is empty), Hubble data in a model, a false-positive demo target |

## Data and credits

NASA Exoplanet Archive, MAST (Kepler, TESS, JWST, Hubble), MUSCLES. Public data, credited in the app. Habitable zone: Kopparapu et al. (2013, erratum 2014). Shoreline: Zahnle & Catling (2017). Mass–radius: Chen & Kipping (2017). `PS_*.csv` (the 38 MB full Archive dump) is deliberately not committed.

## Accounts, credits and payments

The site now opens on a registration page. Accounts live in MongoDB Atlas; payments use Razorpay.
Set these on Render (Environment) and locally in your shell. Never commit them:

| Variable | What |
|---|---|
| `MONGODB_URI` | MongoDB Atlas connection string (free M0 cluster; allow 0.0.0.0/0 in Network Access for Render) |
| `JWT_SECRET` | any long random string |
| `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET` | start with `rzp_test_` keys |
| `CORS_ORIGINS` | optional, comma-separated extra origins |

1 credit = one verdict, 2 credits = verdict with a spectrum report. Samples are free. Free plan: 10 credits on sign-up, +5 each month.
Pro is a one-off 30-day purchase (no auto-renew). Prices live in `api/auth.py` (`PRODUCTS`, in paise) and in the pricing cards in `web/index.html`.
The login cookie is same-origin, so the site must be served by this FastAPI app (Render/Docker). The GitHub Pages workflow can only show the static page; sign-in will not work there.
For local tests without MongoDB: `ANANTARA_AUTH=off`.

### Forgot password email (optional but needed for reset links)
Render's free tier blocks SMTP, so email goes through Brevo's HTTPS API (free, 300/day): create a Brevo account, verify one sender email (Senders), create an API key, then set `BREVO_API_KEY` and `MAIL_FROM` (that verified sender) on Render. Optional `BASE_URL=https://anantara-ai.onrender.com` makes reset links exact.
