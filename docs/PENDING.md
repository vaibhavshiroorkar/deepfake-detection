# Pending work

Everything still open, in the order it will happen. A finished item moves to the Unreleased section of the [changelog](CHANGELOG.md).
The reasons behind each item are in the [project log](PROJECT-LOG.md). The rules for each test are in [P-001](../results/preregistration/P-001-shortcut-neutral-av-study.md).

## 0. Exhibition on 20 November (priorities set by the college, 11-17)

Internal and external examiners sit together. First priority: a live demonstration of the working project. Second: the PPT in the college's structure. Third: the guide-approved report and its printout. Fourth: the certificate on bond paper for the external examiner's signature. The White Book can follow later.

The demo, the PPT, the overnight checks and `docs/SECURITY.md` are done and merged into `main` (changelog). The demo runs from the home PC and is opened on the laptop through Tailscale (decided by Vaibhav 11-17).

**Claude, the 18th:** the deliverables remake and the report in the college format are done (changelog). Vaibhav: upload `report.zip` and `paper.zip` to Overleaf (both compile locally with Tectonic: report 105 pages, paper 9), and confirm the new paper title with the guide: "Multimodal Audiovisual Deepfake Detection: Evaluating Face, Voice, and Real-Only Lip-Sync Cues Beyond Dataset Shortcuts" (chosen by Vaibhav 11-18).

**Claude, the 18th (decided by Vaibhav 11-18, in this order):**

1. Public site hardening, before it is left public unattended (`docs/SECURITY.md`): per-visitor rate limits behind the Funnel proxy, memory limits on FFmpeg, uploads in a container without `data/`. Until then `-Public` only while someone watches.

**Claude, the night of the 19th: generated-video check follow-ups.** The check is live (changelog). Open: rescore the demo clips and update `docs/DEMO.md`; finish the external tests (`runs/gen-probe/`, own Veo 3 set and DF26 fakes with sound; DF26 real clips have no sound track, so the site answers "can't check" for them) and the real-speech voice test (`scripts/voice_realworld.py`); put the results in the changelog. Pictures: the picture calibration has no generated-video reference yet, so the check is ignored for pictures.

**Lines for videos in parts:** measured and live (changelog). Any rebuild of `web-calibration-v2.json` drops them; rerun `scripts/build_parts_lines.py` after one.

**Handover for a new chat (written 11-20, updated 11-23).** State: from 11-23 11:35 to 13:30 the public site ran on this PC again (`scripts/demo_host.ps1 -Public`, GPU, Tailscale funnel at `computer.tailcd6ab1.ts.net`, asked by Vaibhav), with only the models that could be recovered: the still check answers the face, the website voice model (AntiDeepfake XLS-R 1B) answers the voice, and the description model runs. The trained P-001 files (`runs/p001/`), AV-HuBERT, the face landmarker and `models/website/gen-probe.json` were lost with the old project folder, so the lip-sync and generated-video heads were rebuilt on HiFi-AVDF on 11-23 (changelog), and our own face model cannot stand in when the still check is out of allowance. To load new Python code, stop and start again with `-Public`, then confirm "Funnel on" with `-Action status`. GitHub Pages serves the pages; `main` on GitHub has everything. Run `scripts/ci_local.sh` before each push and do not edit files while a push's CI runs (it tests the working tree). Open items:
- **Re-measure the rates under the 11-20 rule (Claude, after the 20th).** Since 11-20 only a check at 0.6 flags, and below that the overall is a weighted average (Vaibhav's rule); the sum of checks no longer flags. The home page's catch and false-alarm rates were measured with the sum; the 11-20 fusion test puts the highest-check rule at 29% of fakes caught against 32%, at about 5 in 100 real clips. Rebuild the calibration's outcome counts with the new rule so the page quotes its own numbers.
- **Refresh the rebuilt heads on all of HiFi-AVDF (Claude, paused 11-23 13:30 by Vaibhav).** The noon build used 1,156 of 3,810 clips; 1,940 had features when Vaibhav stopped everything. Resume the three workers (`scripts/web_check_features.py --shard i --of 3`, they skip finished clips); when all clips are done, rerun the 11:33 steps (merge, `train_sync_path.py --score calib val`, `web_gen_retrain.py`, `web_sync_calibrate.py reference --stems calib val --gen-scores ...`), update the gen hash in `results/web-models.json`, restart with the watchdog paused, and update the changelog numbers. Our own face model is not rebuilt (Vaibhav, 11-23): the face check has no fallback when the still check is out of allowance.
- **Site off (11-23 13:30, asked by Vaibhav).** The site, the funnel, Tailscale, the watchdog task (uninstalled) and the feature workers were stopped. Start again only when he asks: `scripts/demo_host.ps1 -Action start -Public`, and `scripts/demo_watchdog.ps1 -Install` if it should stay up unattended.
- **Public site left running unattended (Vaibhav, 11-23).** `docs/SECURITY.md` says run `-Public` only while someone watches until the hardening is done. Vaibhav asked to host it; stop with `-Action stop` when it should go down.
- **The still check (Vaibhav to decide).** Measure it on our own clips (about 600 of the month's 2,000 operations: 30 real and 30 fake stills from our test sets) to set its line and choose one model or two. Do not name the service in code, docs or on the page (Vaibhav, 11-19); its address lives only in `.env`.
- **The middle answer (Vaibhav to decide).** Declaring "Real" was tested and rejected (`results/verdict/report.json`: a familiarity check called every DF26 2026-generator fake familiar). Options offered: rename "Can't tell" to "Some signs, not enough to flag" (recommended), fold it into "No signs found", or keep it.

**Headset false alarm (found 11-19, measured 11-20).** Vaibhav's 21 laptop-microphone recordings read as real; only a headset webcam video sent through WhatsApp flags (voice 1.00). Vaibhav: record one sentence twice in Voice Recorder, with and without the headset. If only the headset one flags, add a page note that noise-cancelling headsets can make a real voice read as processed.

**Claude, after the 20th: website models, next stage.** The voice swap is done (changelog). Open: (1) score Vaibhav's own phone and laptop recordings, real and voice-cloned, as a held-out set (names like `real_phone_vaibhav_01.mp4`); never train on them. (2) A face model trained on face swaps and generated video together, judged on DF26 and Veo 3; no tested face model works on DF26. (3) Multi-dataset fine-tuning of the voice model only if (1) shows false alarms on real recordings. DF26 and MNW stay evaluation-only. (4) LAV-DF word edits dropped from 37% to 8% caught with the new voice model; check whether the lip-sync model can carry them.

**Claude, also:**

- On request: answer Overleaf compile errors; adjust slides or the demo after Vaibhav's review and rehearsal.

**Deferred until after the 20th:** before any public hosting, the hardening listed in `docs/SECURITY.md` (time and memory limits on every FFmpeg call, an allowlist unpickler for AV-HuBERT, an admin review, uploads in a container); the Docker image and Hugging Face Space, the admin carry-over, retiring the old in-browser demo, renaming the Streamlit dashboard, the deep wording pass and the comparison tables (unless time is left on the 19th).

**Vaibhav, the 18th:**

1. Set up the demo once (`docs/DEMO.md`): Tailscale on the PC and the laptop with one account; the PC never sleeps and Windows Update is paused for a week; the 7 demo clips copied to the laptop (`data/demo/upload` and `data/demo/watch`); one test from outside the house.
2. Check the rebuilt deliverables: the PPT (`deliverables/build/Deepfake_Detection_Presentation.pdf`), the overnight results in the paper and report, and the "Need" slide's four sourced figures.
3. Compile `report.zip` and `paper.zip` on Overleaf; get the report approved by the guide; print it; spiral-bind one copy if the guide verifies it.
4. Check the names on the report's certificate page and print it on bond paper.

**Vaibhav, the 19th:** rehearse the demo once with `docs/DEMO.md`, and the talk once with the speaker notes.

**Vaibhav, the 20th:** before leaving home run `scripts/demo_host.ps1 -Action start` and `-Action status`, and note the address; carry the report printout, the spiral-bound copy, the certificate and the laptop; get the external examiner's signature.

## 2b. P-002 preparation, alongside (Claude)

Chosen 11-16: prepare the rebuild now, with no GPU and no change to anything H2 uses; build it after the submission. Design: [P-002 design](research/P-002-design.md).

- Freeze P-002 (`results/preregistration/P-002-draft.md`, now drafted) after the baselines are reproduced: set the bars of Q1 to Q6, then rename it to `P-002.md` and mark it frozen, before any P-002 model is trained.
- AV-Deepfake1M++: size (1.46 TB) and licence (gated EULA) are checked; the metadata format is still unknown. Decide on a stratified subset or an external disk, since this PC has about 519 GB free. Follow up on access.
- Confirm the assumed licences in `docs/research/P-002-backbones.md` (CLIP, XLS-R) before P-002 uses them.

## 2c. The 18th, after the exhibition work in section 0 (decided 11-17 in a side chat; the 19th is for study)

- Read the overnight results (A15 to A19), now in the paper, report and a backup slide on `main` (merged 11-17 at Vaibhav's request). To undo them: the tag `pre-overnight`.
- If time is left: a deep wording pass on the paper, report and slide notes (words only, never claims or numbers), and the comparison tables drafted in the side chat (protocol table, raw and cleaned score tables). Every competitor cell must be checked against the paper's PDF first.
- A check of `README.md`, `docs/FINAL.md` and the handbook for stale numbers and links.

## 3. When H2 finishes (Claude)

- Cut version 1.0.0 at the final-year submission: changelog heading, `pyproject.toml`, tag `v1.0.0`.
- After the submission: reorganize `scripts/` (68 files) into `p001/` (current study), `data/` (fetching and manifests) and `legacy/` (the September to October pipeline). Deferred on 11-17: it touches 115 files that cite script paths, including the paper and report, and changes nothing a reader sees, so it is not worth the risk two days before submitting.

## 4. Vaibhav

- Confirm the report's front matter, all filled in from the October template:
  - the Head of Department, Dr. Jagannath Nirmal;
  - the logo, the Somaiya Vidyavihar mark, which stands in for `1777459645157_kjsce.png`;
  - the three roll numbers;
  - that the slide master from the October deck is still the college's current one.
- Ask the guide what "Batch" means on the report. It is set to 2023-27; the academic year is 2026-27.
- Upload `deliverables/build/overleaf/report.zip` and `paper.zip` to Overleaf, compile with pdfLaTeX, and send any error. The paper zip was rebuilt 12-08 after the IEEE checklist pass (10 pages, vector figures); replace the old Overleaf copy with it. Read the PDF once at 100% zoom; the local build uses Tectonic's fallback font, so line breaks on Overleaf will differ.
- Paper, left from the 12-08 IEEE checklist pass (Vaibhav): confirm the venue's page limit and paper size (11 pages after the 12-08 rewrite; the three full-width charts stay, decided by Vaibhav 12-08). Check the new framing (an evaluation, not a detector) with the guide, since it changes how the title reads. Not checked against a source: the 13 older references (only the 12 from 2023 on were fetched); FakeAVCeleb, LAV-DF, AV-HuBERT and similar are well known but unchecked.
- Copy `fig_flow1.png` to `fig_flow7.png` from the Overleaf project into `deliverables/figures/` and commit them; until then `deliverables/overleaf.py` builds the report with framed placeholders for those seven flowcharts.
- Read the paper and the slides and challenge every claim. Practise the talk once with the speaker notes.
- Decide whether to delete `mlartifacts/`, `mlruns/` and `mlflow.db` (6.8 GB of September to October tracking records) and `dist/` (an old package build and the October `final-report.pdf`).
- Send the DeepSpeak reminder around 11-22 if there is no answer. Forward any reply from AV-Deepfake1M, AV-Deepfake1M++ or KoDF.

## 5. Frontends (decided 11-16, in progress)

- The web app becomes the main site: Home with a hero, Detector, Working, Research, About us, Contact (a form, sent through Resend to Vaibhav's mail), plus the hidden Admin page. Everything on the current site carries over and gets updated to P-001; Vaibhav decides later what to drop.
- Build approach: evolve the current FastAPI web app (approach A). Host it on a Hugging Face Docker Space (free CPU Basic: 2 vCPU, 16 GB, sleeps after 48 h idle). Check on Vaibhav's account that free Docker Spaces still work; fall back to this PC with a temporary link.
- Frontend built 11-17 (see the changelog), spike, calibration, detector backend and result card done 11-17 (changelog). Still open, after the 20th (section 0 takes the demo work first): the admin carry-over (including a switch to turn the detector off), the Docker image and the Hugging Face Space.
- The detector runs the P-001 pipeline on an upload: neutralize, the three paths, and the threshold.
- Retire the old in-browser demo: `hosting/browser/`, `docs/hosting.md`, the README link. Vaibhav deletes the Space on Hugging Face if he wants it gone.
- Keep the Streamlit dashboard as the teaching and experiment tool, rename it, and update its pages to the P-001 pipeline.

- **Voice model on real microphone speech (found 11-18).** The website's voice model is now AntiDeepfake XLS-R 1B (changelog), trained on many speech corpora; it beat the study's model on In-the-Wild, ASVspoof 2019 and Veo 3 (`results/v2-eval/report.json`). Still unmeasured: real laptop and phone speech. Vaibhav: record about 20 short real voice clips from different people and devices; Claude scores them as a held-out set (section 0, after the 20th, item 1).
- **Pictures on face-only data (asked by Vaibhav 11-19).** Step 1 is done: the 11-19 model test scored one frame per video of the FF++ and Celeb-DF test lists through the website's picture path (`results/v2-eval/report.json`). Step 2 (Claude, after the 20th): train a separate website picture model on FF++ training frames plus FakeAVCeleb, test on Celeb-DF, reusing the October team's FF++ split (E-005 in `results/legacy-team/EXPERIMENTS.md`). The P-001 face model stays untouched for the paper.
- Explainability (asked 11-18): the heatmaps now show on the result card (changelog). Not built: a free-text description of the picture by a vision-language model. A captioner can say what is in the frame but cannot tell what is fake, and it adds a downloaded model to review (`docs/SECURITY.md`). Vaibhav decides whether it is wanted.
- **Suspected generator model (asked by Vaibhav 11-19, planned for after the 20th).** Today the site names a tool only when the file's own label does. A model that guesses the generator (Veo, Sora, Kling, Seedance, Wan, Pixverse) needs: an "unknown" answer for tools it has not seen; a measured accuracy on held-out clips; and its own test set, since HiFi-AVDF is a test set for the site. Show it only above a measured confidence. DF26 stays evaluation-only.
- **Visible AI watermark check (found 11-19; on hold, Vaibhav 11-20: leave it for now).** A Gemini sparkle should name Gemini in the Generator audit. Vaibhav's Veo videos from Gemini carry the visible Gemini sparkle; Seedance shows "AI生成". A check that finds a known visible mark that stays fixed in a corner while the video moves would catch these openly labelled fakes. It must be tested on real videos for false alarms first. Not before the exhibition.
- **Save result as PDF (suggested 11-19).** A button that downloads the answer card, for the exhibition and for users.
- **Voice heat strip (suggested 11-19).** Which seconds the voice model found most unusual, beside the face heatmaps. Needs per-window voice scores from the scorer.
- **Lip-sync score moves with the cut (found 11-19).** The demo clip `FakeAVCeleb_cloned-voice_B__id00841__00078_fake.mp4` read lip sync 0.963 in `docs/demo-clips.csv` (parts from 0.0 s) and 0.399 through the live site (parts from 0.04 s), with the same answer (voice raised). A one-frame shift should not move a score that much. Claude, after the 20th: score the same clip at shifts of 0 to 80 ms and find which step sets the start.

## 5b. Dashboard and web app check (older notes)

- Decide whether the dashboard and web app (about 11,000 lines, 40% of `src/`) stay as the demo.
- If they go: delete them with the docs only they read: `docs/research/findings.md`, `docs/research/result-traceability.md`, `docs/handbook/01` to `10`, `docs/obstacles.md`, `docs/model-selection.md`, `docs/handoff.md` and its `ddf handoff update` command, `scripts/update_result_registry.py`, and the checks and tests that cover them.
- If they stay: update their content to the P-001 study. Today they cite the older findings.
- Write `docs/SECURITY.md` in the same review. The web app takes uploaded media, decodes it with ffmpeg and loads downloaded model weights; the public demo runs through an HTTPS tunnel; the admin page relies on `DDF_ADMIN_TOKEN`. For each one: the vulnerability, the countermeasure, and whether it is verified, assumed or unknown. Two are already verified: `.env` is git-ignored, and the sync scorer loads checkpoints with `weights_only=True`.

## 6. Full run, after the deadline

The full design, with what to keep, what to replace and why, is in [P-002 design](research/P-002-design.md). The items below are its first steps.

- Leave-one-corpus-out training as the main protocol: train on every corpus but one, test on the one left out, and rotate. It keeps every test unseen and adds training variety. It needs a new preregistration first, because LAV-DF and DFDC would stop being locked targets.
- H3: predict which modality was faked, with reverse models trained on LAV-DF (amendment A2).
- AVH-Align and HAVIC baselines on the same protocol.
- The StreamFusion MLP, the secondary fusion that A8 dropped for the 3-day window.
- AV-Deepfake1M, AV-Deepfake1M++, KoDF and DeepSpeak v2, if access arrives. They are scored by frozen models only.
- Measure speaker overlap between FakeAVCeleb, LAV-DF and AV-HuBERT's pretraining data (VoxCeleb2, LRS3).
- H1 residual: video bitrate still carries the label after neutralization. Test a fixed-bitrate encode under a new amendment.
- Make the neutralizer refuse a clip unless both its picture and its sound last 3.00 s, measured per stream, not from the container (handbook mistake 67; counts in `results/clip-lengths/summary.json`: 301 clips a frame short, 4 HiFi-AVDF clips with short sound, 23 with none). Apply it under a new amendment, since it changes which clips are kept.
- Finish neutralizing LAV-DF's dev and train sets (`runs/p001-resume2.sh`, last step), for H3. It stopped in the 11-16 crash and resumes from its cut log. 13 LAV-DF train files written before the crash cannot be read (ffprobe: invalid mvhd, found 11-19); redo them.
- Fix the `data/legacy-team/ffpp` links, which point at folders deleted with `team/`.
- Speed up the visual and audio cache build. It is CPU-bound at about 340 clips an hour when shared.
- Clear the remaining lint findings, mostly in the slide helpers.
- Write the full paper for a venue (ICASSP or Interspeech 2027, or a CVPR or ICCV forensics workshop).
