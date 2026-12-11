# Public launch plan: static deploy and a gentler front door

Status: **built locally 2026-12-10, not yet deployed.** Phases 1-8 are in the
working tree and verified in a browser against a `--local-preview` export.
Still open: decision 0.2 (the 2009 replay stays withheld from the public build),
re-enabling the pipeline workflow (0.1), and the Vercel project and secrets.

Where the build differs from this plan:
- `--local-preview` writes to the same `frontend/public/data/` (gitignored) and
  marks the manifest `preview: true`; the deploy job refuses such a manifest.
- The showdown is a 4-step guided tour (`/?tour=models`) as well as a deep link,
  so the public site has a tour while the 2009 one is withheld.
- The case study is a **frozen record** (`data/case_studies/`, made with
  `export_static.py freeze-case`). PI-GAT reads that day's catalog as context,
  which the CI database no longer has: recomputed there, it falls back to
  isolated mode (Pc 1.8e-6 instead of the README's 8.7e-6).
- The banner hides once something is selected, so it never covers controls.
- Found while testing: the README's 2009 figures (flag at T-14.3 d, Pc past
  1e-4 at T-22 h) came from July results. A fresh run with the current code and
  model gives T-17.9 d and T-48.9 h; closest approach is still within 1 s.

Goal: put the globe console on a public URL that costs $0, has no backend to keep alive,
and makes sense to a visitor with no orbital background, without removing any of the
technical depth.

The principle for every UI change below: **add a way in, remove nothing.** The dense
console stays exactly as it is for anyone who wants it. Newcomers get a guided path on
top of it.

---

## Contents

0. [Prerequisites and blockers](#0-prerequisites-and-blockers)
1. [Static snapshot deploy](#1-static-snapshot-deploy)
2. [Collapsible panels and a globe-first first visit](#2-collapsible-panels-and-a-globe-first-first-visit)
3. [Guided replay (story mode)](#3-guided-replay-story-mode)
4. [Model showdown preset](#4-model-showdown-preset)
5. [Plain-English verdict line](#5-plain-english-verdict-line)
6. [Term tooltips (glossary)](#6-term-tooltips-glossary)
7. [First-visit banner, top-bar pills and link previews](#7-first-visit-banner-top-bar-pills-and-link-previews)
8. [Small screens](#8-small-screens)
9. [Copy rules (what the public text may claim)](#9-copy-rules-what-the-public-text-may-claim)
10. [Open decisions](#10-open-decisions)
11. [Out of scope](#11-out-of-scope)

Suggested build order: 0 → 1 → 2 → 4 → 3 → 5 → 6 → 7 → 8. Phase 4 comes before 3
because the showdown adds a second replay scenario, which tests the scenario machinery
the tour leans on.

---

## 0. Prerequisites and blockers

**0.1 Re-enable the screening pipeline on GitHub.** `pipeline.yml` was disabled for
inactivity in Oct 2026. The static site is only as fresh as the last CI run, and the CI
database is the only one that may be published (see 0.3). Its keep-alive step only works
once the workflow runs again.

**0.2 Decide on the 2009 replay TLEs (blocker for publishing the replay).** The 105
archival TLEs behind the Iridium 33 / Cosmos 2251 replay came from Space-Track's
`gp_history` (`replay_tles.source = 'spacetrack_gp_history'`, committed as
`data/replay/iridium33-cosmos2251_*.tle`). Space-Track's user agreement restricts
redistributing its data. A public site that serves those TLE lines to every browser
redistributes them. (The files are also already in the repo; if the repo is public, that
is an existing exposure, separate from this plan.) Options, in order of preference:

- (a) Find the same 2009 element sets from a source that allows redistribution, and swap
  the files. The acceptance test is the existing one: TCA within 1 s, gate trips at
  T-14.3 d, Pc crosses 1e-4 at T-22 h.
- (b) Ask the Space-Track admin in writing whether displaying these 105 historical
  element sets is allowed. The account is still suspended and the thread is sensitive,
  so the user sends this, and it must state exactly what would be served.
- (c) Publish only derived output: precomputed positions near TCA plus the Pc and miss
  series, with no TLE lines. This needs a "positions" path in the encounter layer, and
  it is still a judgement call whether derived positions count as redistribution.

Until this is decided, the static build excludes the Iridium scenario, and Phase 3 is
built and tested only locally.

**0.3 The publication rule: export only from the CI database.** The local
`data/ocw.sqlite3` holds 65,968 Space-Track rows in `tle_history`. The CI database never
contacts Space-Track, so its `tle_history` is CelesTrak only. The exporter (1.3) enforces
this mechanically rather than by convention.

---

## 1. Static snapshot deploy

### 1.1 Why static

The frontend already does the heavy, per-frame work itself (SGP4 for the whole catalog
in a web worker). The backend mostly serves precomputed rows. Running FastAPI on Vercel
would hit every weak point at once:

- SQLite needs a writable, persistent file. Vercel functions have neither.
- `/ws` (pipeline status) uses websockets, which Vercel functions do not serve.
- numpy and sgp4 inflate the function bundle, and every cold start re-reads the DB.
- `POST /api/conjunctions/{id}/briefing` would let any visitor spend LLM quota.
- A public backend that ingests on demand would break CelesTrak's rules (403 on repeat
  downloads; 50 errors in 2 h gets the IP firewalled).

So: the scheduled pipeline writes the API's responses to JSON files, the frontend reads
those files, and Vercel hosts plain static files.

### 1.2 What the frontend calls today, and what each becomes

From `frontend/src/api.ts`, `ws.ts` and their call sites:

| Call | Used by | Static treatment |
|---|---|---|
| `status`, `watchlist`, `globeCatalog`, `globeEvents` | boot (`store.ts load()`) | one file each |
| `vehicles`, `campaigns`, `briefings`, `anomalies`, `replayScenarios`, `spaceWeather` | boot (soft) | one file each |
| `uncertaintyModel`, `anomalyModel`, `pigat` | Model report page | one file each |
| `briefing(id)` | Briefings panel | one file per stored briefing |
| `campaignUplink(id)` | Plans | one file per campaign |
| `conjunction(id)`, `encounter(id)`, `encounterUncertainty(id)`, `campaignFor(id)`, `eventOutlook(id)`, `eventManeuvers(id)` | selecting an event | one file per **exported** event (see 1.4) |
| `objectDetail(norad)`, `maneuvers(norad)` | selecting an object | one file per **exported** object (see 1.4) |
| `globeSigma(at)` | catalog colour-by-sigma (`CatalogCloud.tsx`, 6 h buckets) | precomputed per 6 h bucket over the time window |
| `globeUncertainty(ids, at)` | watchlist ellipsoids (`Watchlist.tsx`, 3 h buckets) | precomputed per 3 h bucket for the whole watchlist |
| `replayDetail(id)` | replay inspector and lead-up dock | one file per scenario |
| `replayEncounter(id, asOf)` | replay, each checkpoint | one file per (scenario, checkpoint) plus the default |
| `syntheticEncounter(params)` | synthetic scenarios | **disabled**: free parameters cannot be precomputed |
| `pigatDiagnostics(id, age)` | PI-GAT explorer, live lookup | **disabled**, or precomputed for the explorer's preset objects (decide during build) |
| `runPipeline`, `runReplay`, `planCampaign`, `forceBriefing` | buttons | **hidden** in static mode |
| `usePipelineStatus` (`/ws`) | top bar, reload trigger | **not connected**; the top bar shows "Data as of {last_ingest}" instead |

`/api/orbits`, `/api/catalog/positions`, `/api/objects/{n}/groundtrack` and the watchlist
POST/DELETE are not called by the current frontend. Confirm with a grep during the build,
and do not export them.

### 1.3 Exporter: `backend/scripts/export_static.py`

- It calls the **real FastAPI routes** in-process through `fastapi.testclient.TestClient`
  and writes each response body to disk. No route logic is duplicated, so the snapshot
  cannot drift from the API. This is the same property the fsw telemetry films have
  (they are the acceptance scenarios themselves).
- Path mapping is one function shared in spirit with the frontend:
  `/api/conjunctions/123/encounter` → `data/conjunctions/123/encounter.json`;
  query-parameter endpoints get a normalised key, e.g.
  `/api/globe/sigma?at=2026-12-10T06:00Z` → `data/globe/sigma/2026-12-10T06.json`.
- It writes `data/manifest.json` with: `generated_at`, `last_ingest`, the exported event
  ids, the exported object ids, the sigma and uncertainty buckets, the replay checkpoints,
  and the counts. The frontend reads the manifest first, so it can tell
  "not exported" apart from "failed to load".
- **Space-Track guard:** refuse to run if `tle_history` has any row whose source starts
  with `spacetrack`, and refuse to include a replay scenario whose `replay_tles.source`
  is Space-Track (0.2). A `--local-preview` flag skips the guard, writes to a different
  gitignored folder, and prints a warning. The deploy job never passes it.
- Output goes to `frontend/public/data/`, which is **gitignored**. A snapshot every 6 h
  committed to git would bloat history by megabytes a day.
- It logs file count, total bytes, and the slowest endpoint. The PI-GAT encounter
  uncertainty builds a catalog graph on the first request of each snapshot day, so
  measure that cost before choosing how many events to export.

### 1.4 What gets exported (bounding the snapshot)

- **Events:** every non-superseded event with a TCA in [now - 1 d, now + horizon] that is
  at watch level or above (Pc ≥ 1e-6, or miss ≤ the alert miss), plus every event a
  campaign or briefing refers to, plus the pinned case study (Phase 4). Other markers
  still draw on the globe and the timeline, because `globe/events` holds every row. Opening
  one shows its row data plus a note: "Full detail is published for watch-level events
  only."
- **Objects:** the watchlist, plus both parties of every exported event. Any other
  catalog object opens with what `globe/catalog` already has (name, type, country,
  perigee, apogee), plus the same kind of note.
- **Sigma buckets:** 6-hourly from now - 1 d to now + horizon. That is ~19.6k numbers per
  file, about 40 files.
- **Watchlist uncertainty:** 3-hourly over the same window.
- Target: under ~40 MB uncompressed in total. Vercel compresses JSON when serving it.
  Check this target against the current Vercel Hobby limits before relying on it.

### 1.5 Frontend changes

- `VITE_DATA_MODE=static` build flag, read once in `api.ts`. In static mode, `get(path)`
  maps the path through the same mapping as the exporter and fetches `/data/...json`.
  When the flag is unset, local development behaves exactly as today.
- Clock snapping: `CatalogCloud` and `Watchlist` already ask once per bucket. In static
  mode, snap the `at` they send to the bucket start, so that it names a file that exists.
  Outside the exported window, fall back to "no sigma at this time" (the existing
  empty-array path).
- `ws.ts`: return a fixed `{ stage: "snapshot", message: "data as of …" }` and open no
  socket.
- `App.tsx`: hide "Run pipeline". Show a "Data as of {time} UTC" chip with a tooltip
  explaining it refreshes every 6 h.
- Hide or disable, with a one-line reason, the controls that write: plan campaign,
  regenerate briefing, run replay, and build a synthetic encounter. For example:
  "Interactive scenario building needs the local backend; see the README."
- `GlobePage`'s "API is not answering" screen becomes "Couldn't load the data snapshot"
  in static mode.
- Staleness: `store.ts` already flags a catalog older than `MAX_LIVE_AGE_D`. Make sure
  that warning is visible in static mode, because a stopped pipeline is otherwise
  silent.

### 1.6 Hosting and the deploy job

- Add a `deploy` job to `pipeline.yml` (needs `screen`, runs only when screening
  succeeded): restore the run's DB, run `export_static.py`, `npm ci`,
  `VITE_DATA_MODE=static npm run build`, then deploy `frontend/dist` with the Vercel CLI
  (`vercel build` and `vercel deploy --prebuilt --prod`). Repo secrets: `VERCEL_TOKEN`,
  `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`. Turn off Vercel's own git-push builds, because
  they would build without data.
- Add `frontend/vercel.json` with an SPA rewrite (everything except `/data/*`, `/fsw/*`
  and asset files → `/index.html`), so that `/model` and `/flight` load on refresh.
  Cache headers: `/data/*` short (`max-age=300`), hashed assets long.
- Fallback with no third-party token: GitHub Pages via `actions/deploy-pages`. The same
  build works there; only the rewrite differs (copy `index.html` to `404.html`).
- About 4 deploys a day is well inside the free tier's deploy limits. Check the current
  limits when setting it up.

### 1.7 Acceptance

- `export_static.py` exits non-zero on the local DB without `--local-preview`.
- A local static preview (`npm run build && npm run preview` on a `--local-preview`
  export) opens the landing view, an exported event with all inspector tabs, an
  unexported event (it shows the note and does not error), the Model report and the
  Flight software pages, and colour-by-sigma at two different clock times.
- With the network tab open, there are no requests to `/api/*` or `/ws`.
- A CI run deploys, and the public URL shows a "Data as of" time matching that run.
- The pinned case study (Phase 4) and, once 0.2 is settled, the Iridium replay work on
  the public URL.

---

## 2. Collapsible panels and a globe-first first visit

This fixes the open defect from the browser review (the inspector and the dock cannot be
collapsed on laptops). It is also the cheapest fix for "too much in your face".

Today (`console.css`): a grid of `left stage right / left dock right`. The left rail
already toggles its panel (`panel: null`). The inspector `.oc-right` is a fixed 388 px
(340 px under 1180 px). The dock always shows.

- Add `inspectorOpen` and `dockOpen` to the store, persisted in `localStorage`
  (`ocw.layout.v1`).
- Inspector: a collapse chevron in its header. Collapsed, it becomes a 28 px strip with
  an expand button. **Selecting anything opens it**, and Esc or clearing the selection
  leaves it as the user set it.
- Dock: same idea. Collapsed, it shows a one-line strip with the current clock and
  play/pause, because the clock is still needed.
- First visit (no `ocw.layout.v1`): left panel closed, inspector collapsed, dock
  collapsed to its strip. The globe takes the screen. The first selection opens the
  inspector.
- Under 1180 px, default to collapsed even after the first visit, unless the user opened
  them.
- Hotkeys: `[` toggles the left panel, `]` the inspector, `\` the dock. List them in the
  existing hotkeys dialog.

Acceptance: at 1366×768, a first visit shows the globe with only the rail and strips.
Clicking an event marker opens the inspector. A reload keeps the user's layout.

---

## 3. Guided replay (story mode)

The strongest hook for any visitor: *this really happened, and the system would have
flagged it.* Built on the replay that already exists: `?replay=iridium33-cosmos2251`,
its checkpoints (`asOf`), and the lead-up dock.

**Blocked for public release by 0.2.** Build and test it locally regardless.

### Design

- A `tour` state in the store: `{ id, step }`, URL `/?tour=iridium`.
- A tour is a script of steps. Each step names a selection (`{ kind: "replay", id, asOf }`),
  a dock tab, a camera framing, an optional clock rate, and a caption.
- **Captions take their numbers from the replay data, not from hard-coded text.** The
  checkpoint for each step is found by rule: the first point where the miss gate trips,
  the first point where Pc ≥ `pc_alert`, and the final point. That way a re-run of the
  replay cannot leave the story claiming numbers the data no longer shows. (This is the
  same reasoning as the fsw films.)
- The caption card sits over the bottom of the stage, with Back, Next, Exit and progress
  dots. Arrow keys step, Esc exits. Exiting leaves the replay open in the normal console,
  so the visitor lands somewhere real.

### Steps (draft copy; fill numbers from data)

1. **Feb 10, 2009.** Two satellites, the working Iridium 33 and the dead Cosmos 2251,
   collided over Siberia at {rel_speed} km/s. This is a re-run of that day using only the
   orbit data that was public in the weeks before.
2. **{T1} before:** the screen first flags the pair. The predicted miss drops below
   {miss_alert_km} km.
3. **{T2} before:** the estimated chance of collision passes 1 in 10,000, a line at which
   operators commonly plan an avoidance burn.
4. **Closest approach:** the predicted time is within {dt} s of the real collision. *(Play
   the encounter slowly here.)*
5. **Today:** the same pipeline screens {watchlist_size} satellites against
   {catalog_size} tracked objects every 6 hours. Buttons: "Explore the live sky" and
   "Compare the two error models" (Phase 4).

Acceptance: the tour runs end to end from `/?tour=iridium`. Every number in a caption
traces to a field in `replayDetail`. Back and Next re-select the right checkpoint. Exit
leaves a working console.

---

## 4. Model showdown preset

Shows the uncertainty model's value in one picture: the same encounter under v2 and
PI-GAT, one error ellipse inside the other (README Figure I.3).

### The problem with "just link the event"

The README event (FLOCK 4G-15 vs STARLINK-6194, TCA 2026-07-29 16:16 UTC, 1.18 km, local
id 10137) exists only in the local database. Conjunction ids are per-database, and the CI
database lost July when its cache was evicted. A link to `?event=10137` cannot work on the
public site.

### Approach: make it a second scenario

Add a `Scenario` in `backend/app/services/replay.py` (the replay machinery already returns
both models' uncertainty at the refined TCA, via `ReplayEncounter.uncertainty`), with its
TLEs committed as `data/replay/flock4g15-starlink6194_*.tle`.

- **Source check, done 2026-12-10:** every stored TLE for 62678 (FLOCK 4G-15) and 57077
  (STARLINK-6194) in the local `tle_history` is `celestrak`, 2026-07-15 to 2026-07-26. So
  this case study can be published, unlike the 2009 one.
- Outcome fields: outcome "close approach (no collision)", note "1.18 km miss at
  10.8 km/s".
- Label it in the UI as a *case study*, distinct from live events, like the replay is.
- Acceptance test: at the final checkpoint, it reproduces the README figure within
  tolerance (combined 1σ about 43.8 km × 1.58 km for v2 and 12.9 km × 444 m for PI-GAT;
  Pc 7.2e-7 vs 8.7e-6). If it does not, find out why before publishing either number.
- Deep link: `/?replay=flock4g15-starlink6194&tab=uncertainty`. This needs a `tab` URL
  parameter that the inspector honours. Add that generally, as it is useful everywhere.
- The inspector's Uncertainty tab gets a two-line caption in plain words for this case:
  "Both models agree where the satellites are. They disagree on how sure to be. The
  smaller ellipse is PI-GAT's, which in LEO is usually about 2.8x tighter per axis than
  v2's at the same measured coverage." (See 9 for why it is phrased this way.)

---

## 5. Plain-English verdict line

One sentence above the numbers in the event inspector (`Inspector.tsx`, above the
`Figures` row that colours Pc), the replay inspector, and the case study.

### Inputs (all already in `ConjunctionDetail` / `EncounterUncertainty`)

`pc`, `pc_lo`, `pc_hi`, `miss_km`, the plane covariance, `thresholds.pc_alert`
(1e-4), watch (1e-6), `miss_alert_km`, both models' Pc where available,
`uncertainty_provenance.data_source`, the TLE ages, the event-manoeuvre check, and
`recomputed`.

### Rules: a pure function `verdict(detail, uq) → { tone, headline, qualifiers[] }`

Headline, by Pc band:

- Pc ≥ 1e-4: **"Above the usual manoeuvre line."** Chance of collision about 1 in {N}.
- 1e-6 ≤ Pc < 1e-4: **"Worth watching."** About 1 in {N}, below the 1-in-10,000 line
  where operators commonly act.
- Pc < 1e-6: **"Below the watch line."** About 1 in {N}.
- Pc null: "No collision estimate for this pass," followed by the reason.

Qualifiers, in priority order (show at most two):

1. A manoeuvre was detected after the TLE was screened: "One satellite has manoeuvred
   since this was computed; the prediction may be out of date."
2. **Soft number (dilution):** `pc_hi ≥ pc_alert` while `pc < pc_alert`, or the combined
   σ is larger than the miss distance: "Position uncertainty (~{σ} km) is large next to
   the {miss} km miss, so the true risk could be higher than this number suggests."
3. The models disagree by 10x or more: "The two uncertainty models differ by {k}x on
   this pass."
4. Uncertainty comes from the generic prior, not this object's history: "Uncertainty
   here is a generic estimate, not learned from this satellite's track record."
5. A TLE is older than the model's fitted range: "Orbit data for {name} is {d} days old."

Wording rules:

- **Never** say "safe", "confident", "high-confidence", "guaranteed" or "no risk".
- Always give "1 in N" (rounded to 2 significant figures) next to the scientific value,
  never instead of it.
- Call the threshold "a common manoeuvre line", not "the industry threshold".

**Worked example: the FLOCK case study.** Pc 8.7e-6 (PI-GAT) gives "Worth watching. About
1 in 110,000, below the 1-in-10,000 line where operators commonly act. Position
uncertainty (~22 km along-track) is large next to the 1.18 km miss, so the true risk
could be higher than this number suggests. The two uncertainty models differ by 12x on
this pass." (Compare Gemini's draft, which called it a "High-Confidence Safe Pass".)

Tests: a table-driven unit test of `verdict()`, covering each band and each qualifier, with
the FLOCK numbers as one fixture. The frontend has no test runner yet: add Vitest
(devDependency only), scoped to pure modules like this one.

---

## 6. Term tooltips (glossary)

- `frontend/src/globe/glossary.ts`: one object of `{ term, short, long? }`. `short` is
  at most ~20 words.
- `<Term k="pc">Pc</Term>`: a dotted underline and a Blueprint `Tooltip` (already used
  ~100 times in `globe/`, so the style matches). Keyboard focusable.
- Apply it at label sites, not inside running prose: `Inspector` Figures,
  `EventOverview` KVs, Timeline axis labels (alert and watch lines), `UncertaintyTab`,
  `AvoidanceTab` gate row, `SituationInspector`, and the replay inspector.

Starting term list: Pc; TCA; miss distance; relative speed; HBR (hard-body radius); RSW
(radial, along-track, cross-track); 1σ / sigma; covariance / error ellipsoid; encounter
plane; TLE; TLE age; B*; coverage / calibrated band; conformal calibration; v2;
PI-GAT; LEO / GEO; perigee / apogee; watch line (1e-6); alert line (1e-4); differential
drag; manoeuvre detection; superseded screening; Alpha-5 catalog number.

Example entries:

- **Pc:** "Probability of collision for this pass. Operators commonly plan an avoidance
  burn around 1 in 10,000 (1e-4)."
- **TCA:** "Time of closest approach: the moment the two objects are nearest."
- **Error ellipsoid:** "The region the satellite is probably in. Bigger means less sure."

---

## 7. First-visit banner, top-bar pills and link previews

**Banner, not a modal.** It is one line over the top of the stage, shown until dismissed
(`localStorage` key `ocw.intro.v1`) and never blocking anything: "Tracking
{catalog_size} objects around Earth and flagging close approaches every 6 hours. [Start
the 2-minute tour] [×]". Counts come from `status`. Before 0.2 is settled, the button
opens the FLOCK case study instead of the tour.

**Top-bar pills** in `App.tsx`, between the nav and the search:

- "Replay the 2009 collision" → `/?tour=iridium` (hidden until 0.2 is settled)
- "Compare the error models" → the Phase 4 deep link

**Link previews.** In `index.html`: `og:title`, `og:description`, `og:image` (a 1200×630
crop of `docs/img/globe.png`, copied into `public/`), and `twitter:card`. Most visitors
will arrive from a shared link, and the preview card is the first impression.

**README:** a "Live demo" link at the top. One honest line about the public site: it is
a snapshot refreshed every 6 h, with interactive planning only when running locally.

---

## 8. Small screens

A three-panel console cannot work on a phone. Below about 900 px wide:

- Show the globe full-screen with the tour and case-study buttons. The rail, inspector
  and dock are hidden; the caption card becomes a bottom sheet.
- Show a single note: "The full console is built for a desktop screen."
- Check frame rate with the full catalog cloud on a mid-range phone. If it is poor,
  draw only the watchlist and the tour's pair on small screens.

Acceptance: on a 390×844 viewport, the landing view and the case study are usable, with
no horizontal scroll.

---

## 9. Copy rules (what the public text may claim)

The project's binding rule is "never fake covariance precision". Public copy is where it
is easiest to break. These corrections came out of reviewing the Gemini draft:

| Draft claim | Problem | Use instead |
|---|---|---|
| "uses a learned uncertainty model (PI-GAT)" | v2 is the default; PI-GAT is opt-in | "two learned uncertainty models, compared side by side" |
| "shrinks collision error zones by 95% in LEO" | The README figure is *volume* at matched coverage (median 4.6% of v2's). Per axis, that is about 2.8x (cube root of 0.046). Laypeople read "95% smaller" as radius or area. It also hides that GEO is 2.4x *larger* | "In low orbits, PI-GAT's error region is typically ~2.8x tighter per axis than v2's at the same measured coverage. In geostationary orbit it is looser." |
| "screens 18,746 space objects" | Out of date (about 19.6k after the Alpha-5 ingest) and will keep changing | read `status.catalog_size` at runtime |
| "the full public catalog" | Overstated: rocket bodies and debris are only partly covered (CelesTrak groups) | "the tracked objects CelesTrak publishes" |
| "High-Confidence Safe Pass" | Pc depends heavily on the uncertainty model (12x apart on this pass), and a low Pc can mean low knowledge | the verdict rules in Phase 5 |
| "industry maneuver threshold" | No single industry threshold exists | "a common manoeuvre line (1 in 10,000)" |
| "Pc crosses 1e-4 22 hours before impact" | Correct (README Fig. I.5) | Keep, but take the number from the data (Phase 3) |

---

## 10. Open decisions

1. **2009 replay TLE source:** option (a), (b) or (c) in 0.2. This blocks the tour going
   public.
2. **Vercel or GitHub Pages.** Vercel needs a token in repo secrets. Pages needs nothing
   extra. The build is identical either way.
3. **PI-GAT explorer live lookup in static mode:** disable it, or precompute a short
   preset list?
4. **Export bound:** is watch level and above in [now - 1 d, now + horizon] enough, or
   should all non-superseded events in the window get full detail? Decide after
   measuring the PI-GAT export cost (1.3).
5. **Analytics:** none by default. If wanted, use a cookieless option and say so on the
   page.

---

## 11. Out of scope

- Any server-side compute on the public site (FastAPI, functions, a database).
- LLM calls from the public site. Briefings stay CI-generated under the existing daily
  cap of 5.
- Redesigning or simplifying the console itself, beyond collapsing panels.
- User accounts, editable watchlists, or uploads on the public site.
- Any Space-Track request. The account is suspended, and nothing here needs it.
