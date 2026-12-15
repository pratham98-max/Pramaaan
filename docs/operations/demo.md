---
title: Live demo guide
type: operation
created: 2026-12-15
updated: 2026-12-15
sources:
  - code: config/sources.yaml
  - code: apps/extension/src/popup/Popup.tsx
  - code: retrieval/image_index.py
verified_at: e28a58b
---

# Live demo guide

How each step works is on [[verdict-and-evidence]]. Everything below was run end to end on 2026-12-15 with the real models, the FactDrill index and a
Google Fact Check API key. Scores can change a little when Google's index or the news feeds change.

## Before the demo

1. In `Pramaan/`, put `GOOGLE_FACTCHECK_API_KEY=...` in `.env` (copy `.env.example` first). Without
   it nearly every post reads "Uncertain".
2. Start the API (first start takes about a minute while the models load):

   ```powershell
   .venv\Scripts\Activate.ps1
   uvicorn apps.api.main:app --port 8000
   ```

   Open <http://localhost:8000/health>: `models_loaded` must be `true`.
3. Build and load the extension:

   ```powershell
   cd apps\extension
   npm ci
   npm run build
   ```

   In Chrome open `chrome://extensions`, turn on Developer mode, choose "Load unpacked" and pick
   `apps/extension/dist`. Pin the Pramaan icon.
4. Rehearse each post once: the first request after starting is the slowest.

## Posts that work (paste into the popup, press "Verify post")

| Post | Expected | Why |
|---|---|---|
| Drinking hot water kills the coronavirus | about 24, Likely misleading | AP News and AFP Fact Check rate it False |
| 5G कोरोना वायरस | about 24, Likely misleading | Alt News and Vishvas News (Hindi) |
| Garlic cures coronavirus | about 18, Misleading | BOOM and AFP |
| UNESCO declared Jana Gana Mana the best national anthem in the world | about 18, Misleading | Factly, Vishvas News, Snopes |
| Mumbai local trains will be shut down from tomorrow | about 18, Misleading | NewsMobile, The Quint, India Today |
| Bill Gates wants to implant microchips through the COVID vaccine | about 24, Likely misleading | BOOM and Snopes |

Open the **Sources** tab to show the fact-check links, and **Why** for the branch scores and the
highlighted words (the word model is marked experimental and does not change the score).

## The headline example: an old photo shared as today's news (Marathi)

1. In the popup, switch the language to मराठी.
2. Text: `पुणे येथे आज मोठा पूर आला आहे, हा फोटो आजचा आहे`
3. Post date: today.
4. Drop the image `data/raw/clip_eval/images/324f3df85aec.png` (a photo BOOM fact-checked in 2019).
5. Expected: about 28, Likely misleading, with the reason "the attached photo appeared online before
   the claimed date", the 2019 BOOM link under **Why**, and the Grad-CAM heatmap.

Only images in the local index (161 FactDrill fact-check images) are recognised this way.

## An edited image

Drop `data/interim/casia/test/tampered/Tp_D_CRN_M_N_nat00008_art00025_11425.jpg` with any caption.
The image check reports possible editing and **Why** shows the Grad-CAM heatmap from the tampering
model. Compare with `data/interim/casia/test/authentic/Au_ani_00004.jpg`.

## Say this if asked

> ⚠️ Do not demo "Chandrayaan-3 landed on the Moon's south pole" or other true claims that fact-checkers
> wrote about: debunks of fake media about them can mark them misleading.

- **Only a fact-checker's rating moves the verdict.** Word matching made a death hoax look credible in
  testing, and a ready-made language model failed our agreement test, so news and stored fact-checks
  are shown as "related" links instead.
- **Known false alarm:** a true claim can be marked misleading when fact-checks debunk *fake media
  about* it. "Chandrayaan-3 landed on the Moon's south pole" scores 20 for that reason. Do not use it,
  and say so if an examiner tries a true claim.
- **New or local claims** with no fact-check read "Uncertain": the system says when it does not know.
- **Measured results** are in the README section "What is measured, and what is not".
