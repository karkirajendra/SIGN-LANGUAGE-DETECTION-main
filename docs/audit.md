# Phase 1: repository audit and implementation plan

Scope of this audit: what the repository contains today, what has been measured, what is missing for the
multimodal communication platform described in the brief, and what can be built next. Nothing below is a
benchmark result unless it says so. Accuracy numbers from the earlier experiments are noted as small-sample
results, not as performance claims.

## 1. Current state

### Stack

| Layer | Technology | Notes |
| --- | --- | --- |
| Pose, hand and face landmarks | MediaPipe Tasks 0.10.21 (`pose_landmarker_lite`, `hand_landmarker`, `face_landmarker`) | Models are downloaded on first use and checked by SHA-256 (`signlang/config.py`). |
| Sign classifier | TensorFlow / Keras 2.16 LSTM or Conv1D+GRU over 30-frame windows | `signlang/model_utils.py`. Output layer is float32. |
| Training | Keras, sklearn stratified splits, early stopping, augmentation | `signlang/commands/train.py`, `signlang/data_utils.py`. |
| Evaluation | Held-out test split, cross-validation, confusion matrices | `evaluate.py`, `cv.py`. |
| Storage | Files (`MP_Data/<sign>/<n>/<frame>.npy`) or SQL (`sign_samples`, `model_runs`) via SQLAlchemy | `signlang/storage.py`. Database mode is not yet exercised against Postgres. |
| Web app 1 | Streamlit 1.39 | `signlang/webapp/app.py`. Sidebar navigation. |
| Web app 2 | Django 5.1.4 with accounts, jobs and a browser camera path | `django_app/`. |
| Configuration | YAML plus environment overrides | `configs/default.yaml`, `signlang/config.py`. |
| Tests | pytest (`tests/`, 55 tests), Django tests (`django_app/recognition/`, 31 tests) | Both run in CI after this phase. |

### Code size

About 5,080 lines of Python across `signlang/`, `django_app/recognition/` and `tests/` (excluding migrations).
Eleven commits on `feature/signlang-package`.

### Existing algorithms

- **Feature extraction.** Per frame: 33 pose points (x, y, z, visibility), 21 points per hand, and optionally
  468 face points. Coordinates are normalised to the shoulder centre and width when
  `normalize_landmarks` is on. Feature size is 258 without the face and 1,662 with it.
- **Classifier.** Stacked LSTM (64, 128, 64 units) or Conv1D (64, 128) followed by GRU (64), then Dense
  layers of 64 and 32 units, and a softmax head. The window is fixed at 30 frames.
- **Augmentation.** Gaussian noise, scale jitter, and time warping for training only.
- **Quality check.** Share of frames with hands and pose detected. Used to warn about poor recordings.
- **Live recognition.** A sliding window with smoothing (`smoothing_window`) and a confidence threshold.
- **Golden ratio analysis (added in this project).** Fixed geometric formula on face landmarks. It has no
  training component.

### Measured results

- The only trained run on record (`runs/20261130-150343`) has test accuracy 1.0. Its test split is about
  3 videos, so this is not a meaningful measurement. The dashboard now warns about this.
- No cross-validation or benchmark has been run on a dataset of realistic size.
- No latency, FPS or memory measurements exist.

## 2. Limitations and problems found

### Recognition scope

- Isolated classification of a few named signs only. No continuous recognition, no sign language translation,
  no lip reading, no speech recognition, no text-to-speech and no multilingual support.
- Fixed 30-frame windows. Gesture duration is not adaptive.
- Only one hand or two hands are handled through a single feature vector. Handedness is swapped when the image
  is mirrored (`swap_hand_labels`), which needs testing with left-handed signers.
- No "no sign" or "unknown sign" class. Unclear input is forced into one of the known signs.

### Data

- Training data is collected by the project team. Participant count is unknown and probably one or two people.
  Test results therefore say little about other signers.
- Recordings are landmark sequences, not video. Video is not stored, so mouth-based or appearance-based models
  cannot be trained from existing data.
- No dataset versioning, no consent records, no participant pseudonyms, no duplicate detection beyond
  per-sequence quality checks.
- Storage has two modes that behave slightly differently (file mode renumbers after deletion; database mode
  does not need to). Both are covered by tests, but database mode has not been run against Postgres.

### Security

- Django: debug mode is on by default. The secret key now has to be set when debug is off (done in this
  phase). Staff permissions are the only role model.
- Streamlit: no authentication unless `SIGNLANG_APP_PASSWORD` is set. Anyone who can reach the app can delete
  recordings.
- Model loading uses Keras `.keras` files. These are trusted only because they are produced locally; there is
  no checksum for model artifacts yet.
- Face photos uploaded to the golden ratio page are processed in memory and not saved. The page should say so.

### Performance

- Streamlit reruns the whole script on each interaction. The review section reads every recording of a sign on
  each rerun.
- Live recognition in Streamlit runs in the Python process. The Django version sends browser frames to the
  server; that path has not been measured.

### Dependencies and configuration

- Pinned versions are old and interdependent (mediapipe 0.10.21, TensorFlow 2.16.2, NumPy 1.26.4). Upgrading
  any one of them needs the others to be checked.
- Django is only listed as an optional extra, not in `requirements.txt`.
- `django_app/db.sqlite3` is correctly ignored by git and not tracked.

### Duplicate and unnecessary parts

- Two web interfaces implement the same pages (dashboard, dataset, training, evaluation, cross-validation,
  settings). Each feature has been written twice.
- `signlang/webapp/theme.py` and the Django CSS hold separate styling.
- No hardcoded or simulated recognition results were found. The golden ratio score is computed from landmarks,
  not invented.

## 3. Implementation matrix

Status key: **Done** (working and tested), **Partial** (works but limited), **Not started**.

| Feature | Current implementation | Algorithm | Current limitation | Recommended improvement | Required data | Compute | Priority | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Isolated sign recognition (landmarks) | LSTM / Conv1D+GRU, 30 frames | Keras sequence classifier | Few signs, one signer set, fixed window | Benchmark MLP, SVM, Random Forest and BiLSTM on the same features | Participant-independent sign dataset | CPU (small models) | High | Partial |
| Dynamic / variable-length signs | Fixed 30-frame window | None | No adaptive length or sliding-window decoding | Sliding-window inference with masks; TCN or ST-GCN benchmark | Recorded signs of varied length | CPU / single GPU | High | Not started |
| Static sign and "no sign" detection | Not implemented | — | Forced prediction on unclear input | Add a rejection class and an entropy threshold | Negative (no-sign) samples | CPU | High | Not started |
| Continuous sign recognition | Not implemented | — | Users must trigger each sign | CTC decoder over a temporal encoder; start/end detection | Continuous annotated sentences | GPU | Medium | Not started |
| Sign language translation | Not implemented | — | No gloss-to-sentence step | Seq2seq model after recognition works | Aligned gloss and spoken-language pairs | GPU | Low | Not started |
| Lip reading | Not implemented | — | Lip landmarks not stored; no video | Auto-AVSR or similar pretrained model, after a licence check | Licensed visual speech data (see §4) | GPU for training, CPU/GPU inference | Medium | Not started |
| Speech recognition | Not implemented | — | No audio capture | Faster-Whisper with VAD, after a hardware check | None for inference | CPU/GPU | Medium | Not started |
| Multimodal fusion | Not implemented | — | — | Confidence-weighted late fusion | Aligned multimodal data for learned fusion | CPU | Low | Not started |
| Dataset management | Files or SQL; deletion and review in both apps | — | No versioning, consent or pseudonyms | Manifests with version, consent and pseudonymous participant IDs | — | CPU | High | Partial |
| Training pipeline | Keras script, one run per command | — | No experiment tracking, no seed control across runs | Reproducible config, seeds, MLflow or a run log | — | CPU/GPU | High | Partial |
| Model evaluation | Held-out split, cross-validation | sklearn metrics | Tiny test sets; no latency or per-signer results | Participant-independent splits; per-class and latency reports | Held-out participants | CPU | High | Partial |
| Golden ratio analysis | Streamlit and Django pages | Fixed geometric formula | Landmark jitter causes variation for camera captures | Repeatability test on real photos | Face photos (privacy-sensitive) | CPU | Low | Done (repeatability open) |
| Real-time recognition (web) | Streamlit live page; Django browser frames | Same classifier | Not measured | Measure FPS and latency; move feature extraction to the browser | — | CPU/browser | Medium | Partial |
| Offline recognition | Possible on one machine | Local model | No packaged offline build | Export to ONNX or TensorFlow Lite | — | CPU | Medium | Not started |
| Accessibility (UI) | Standard Streamlit and plain Django pages | — | Not audited against WCAG | Keyboard and screen-reader audit of both apps | — | — | Medium | Not started |
| Authentication and roles | Django accounts with staff flag; optional Streamlit password | — | Two roles only | Role model for contributors, annotators, reviewers, ML engineers | — | — | High | Partial |
| Model registry | `runs/` folders and `model_runs` table | — | No approval or rollback | Versioned registry with checksums and stages | — | — | Medium | Not started |
| Nepali Sign Language | Not started | — | Only the alphabet has public data (NSL23, CC BY 4.0) | Start with NSL23 for fingerspelling; collect words with fluent signers | NSL23 (public); fluent-signer recordings for words | CPU | Medium | Not started |

## 3A. Architecture assessment

Phase 1 also asks for an architecture recommendation. The assessment below is based on the code as it is,
not on the target stack in the brief.

### What works well and should be kept

- **Separation of concerns in `signlang/`.** Feature extraction (`mediapipe_utils`), storage (`storage`),
  quality checks (`quality`), model building and metadata (`model_utils`, `model_meta`) and commands are separate
  modules. Both web apps call the same functions.
- **Model metadata.** Every model is saved with its sign order, feature layout and landmark settings, and loading
  is refused when they differ. This prevents the silent mismatch that would otherwise corrupt predictions.
- **Tests and CI.** 86 tests (55 pytest, 31 Django) run in CI. `pip check` reports no broken requirements.

### What should change

1. **Duplicate web interfaces.** Pages are implemented twice (Streamlit and Django). Recommendation: put the
   page logic (what to show, which actions are allowed) in one place, in `signlang/webapp/` or a service layer,
   and keep each interface thin. Longer term, choose one primary interface.
2. **Training and inference share one package.** Training code imports TensorFlow even when only inference is
   needed. Recommendation: lazy imports for training-only modules, so the web app starts faster and smaller.
3. **Storage has two behaviours.** File mode renumbers on delete; database mode does not. Recommendation: move
   renumbering behind one interface so both modes behave the same, and add a database-mode test run against
   Postgres in CI once a test database is available.
4. **No dataset layer.** Recordings are keyed only by sign and number. Recommendation: a manifest per recording
   (participant pseudonym, session, language, consent flag, quality) stored next to the data, which the
   versioned dataset layout in the brief requires.
5. **Single-process inference.** Streamlit runs camera processing inside the page session. Recommendation: keep
   this for the local app; move heavy inference to a separate worker only when a second user needs it.

### Framework choice

- **Keep TensorFlow / Keras for now.** The existing model, metadata format and tests all depend on it, and it
  works on this machine. Moving to PyTorch would be a rewrite with no measured benefit yet.
- **Consider PyTorch later** only if the advanced models in §3 (ST-GCN, Transformers, CTC) are needed and
  their PyTorch implementations are clearly better on the same benchmark.
- **Do not split into microservices yet.** One Python package and one or two web apps are enough for the current
  workload.

### Stack from the brief (Vue, Laravel, FastAPI)

Not adopted. The brief asks for it, but no measured need exists yet. The migration would replace working code
(about 5,000 lines plus tests) and needs a decision from you (§5).

## 4. Datasets: inventory and licensing

Licence status was checked with web searches on the dates of this phase. Search results are secondary
evidence: each row says how well the licence is supported, and every row must be confirmed on the official
page before use. Nothing here is legal advice.

Confidence key: **Supported** (official page or several consistent sources), **Conflicting** (sources
disagree), **Unclear** (no reliable statement found).

| Dataset | Task | Licence as found | Confidence | Commercial use | Notes and sources |
| --- | --- | --- | --- | --- | --- |
| WLASL | Isolated ASL signs | Microsoft Computational Use of Data Agreement (C-UDA) | Supported | Not allowed | Academic and non-commercial only. [GitHub](https://github.com/dxli94/WLASL), [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/WLASL). One mirror shows CC BY 4.0, which conflicts with its own text. |
| MS-ASL | Isolated ASL signs | C-UDA v1.0 | Supported (one source) | Check the terms | [2026 evaluation paper](https://www.scitepress.org/Papers/2026/142405/142405.pdf), [Kaggle copy](https://www.kaggle.com/datasets/nadayoussefamrawy/ms-asl). An individual's Kaggle upload says Apache 2.0, which is not the official licence. |
| ASL Citizen | Isolated ASL signs | Microsoft Research licence, research use; commercial use needs contact | Conflicting | Ask Microsoft | [Microsoft datasheet](https://www.microsoft.com/en-us/research/project/asl-citizen/datasheet/). The licence text was not found. Derived keypoint sets carry CC BY-NC-SA. |
| How2Sign | Continuous ASL, translation | CC BY-NC 4.0 | Supported | Not allowed | [Project page](https://how2sign.github.io/), [ELRA catalogue](https://catalogue.elra.info/en-us/repository/browse/ELRA-S0416/). The project page says the How2 data cannot be redistributed. |
| PHOENIX-2014T | Continuous German sign translation | Creative Commons, probably non-commercial (BY-NC-SA); not confirmed | Unclear | Probably not allowed | [RWTH page](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/). Some catalogues say no licence provided. Confirm with RWTH. |
| **NSL23** | **Nepali Sign Language alphabet (36 consonants, 13 vowels)** | CC BY 4.0 on Zenodo (record 10478554) | Supported (one source for the licence) | Allowed with attribution | [Data in Brief article](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10847474/), [Zenodo record](https://zenodo.org/records/10478554). Recorded by 14 volunteers: 5 native signers and 9 learners. Covers only the alphabet, not words or sentences. |
| LRS2, LRW | Visual speech (BBC data) | Not checked in this phase | Not checked | Unknown | Believed to need a BBC data agreement. Verify before any use. |
| LRS3-TED | Visual speech | CC BY-NC-ND 4.0 (most sources); one page says CC BY 4.0 | Conflicting | Not allowed | Non-commercial. No derivatives under the common reading. TED terms also apply. [KAIST page](https://mm.kaist.ac.kr/datasets/lip_reading/) |
| GRID | Visual speech | Free for research use; Zenodo record lists CC BY 4.0 | Supported (research use) | Check the Zenodo record | [Sheffield page](https://spandh.dcs.shef.ac.uk/gridcorpus/), [ELG catalogue](https://live.european-language-grid.eu/catalogue/corpus/7769) |
| FLEURS | Multilingual speech | CC BY 4.0 (confirmed by a Google maintainer) | Supported | Allowed with attribution | [Hugging Face discussion](https://huggingface.co/datasets/google/fleurs/discussions/2). CS-FLEURS is a separate dataset with NC terms. |
| Mozilla Common Voice | Speech recognition | CC0 for the data; the software is MPL 2.0 | Supported | Allowed | [Mozilla blog](https://www.mozillafoundation.org/en/blog/common-voice-18-dataset-release/), [GitHub](https://github.com/common-voice/common-voice). Check each dataset release. |
| LibriSpeech | English speech | Not checked in this phase | Not checked | Unknown | Verify before use. |

### What this means for the project

- **Nepali Sign Language:** NSL23 is the first usable public source found. It covers only the alphabet, so it
  supports fingerspelling recognition, not sentences or everyday words. The earlier audit said no Nepali dataset
  existed; that was wrong.
- **Commercial use:** the sign datasets (WLASL, How2Sign, PHOENIX, ASL Citizen) are research-only or unclear.
  A commercial product needs its own data, or written permission from the owners.
- **Lip reading:** the common datasets (LRS3, LRS2, LRW) are non-commercial or have restrictive agreements.
  GRID and FLEURS-style speech data are easier to use, but GRID is not Nepali.
- **Speech:** Common Voice (CC0) and FLEURS (CC BY 4.0) allow commercial use. They are the safest starting points
  for speech recognition.

## 5. Blockers that need a decision or resource

These cannot be resolved from the repository.

1. **Stack.** The brief asks for Vue 3, Laravel 12 and FastAPI services. The project today is Python with
   Streamlit and Django. Rewriting would replace working code without a measured reason. Recommendation: keep
   the Python stack, and move to a separate API only when the browser needs to call inference over the network.
   This needs a decision from you.
2. **Hardware.** No GPU is available here: TensorFlow lists no GPU devices and `nvidia-smi` is not installed. Lip reading and continuous recognition training are
   impractical on CPU.
3. **Datasets.** The public datasets above need downloading, licence checks and, for some, approval forms.
4. **Participants.** Participant-independent evaluation needs recordings from several people, with consent.
   Nepali Sign Language needs fluent signers.
5. **Pretrained models.** Auto-AVSR and similar checkpoints need their licences checked before use.

## 6. Recommended roadmap

The brief lists ten phases. These are the first four, in order, because each one makes the next measurable.

**Phase 2: Benchmark the existing classifier (no new data needed).**
- Compare the current LSTM with MLP, Random Forest, SVM and a BiLSTM on the same landmark features,
  using cross-validation.
- Report accuracy, balanced accuracy, macro F1 and per-class results, and inference latency on this machine.
- Add a "no sign" class and measure its effect.
- Output: a comparison report with measured numbers.

**Phase 3: Dataset management.**
- Add manifests with dataset version, pseudonymous participant ID, session, language, consent flag and
  recording quality.
- Add duplicate detection and a split function that keeps each participant in one split only.
- Keep data out of git; store manifests and checksums.

**Phase 4: Dynamic sign recognition.**
- Sliding-window inference and variable-length input.
- Benchmark a temporal convolutional network against the current LSTM on the same split.

**Later phases** (continuous recognition, lip reading, speech, multimodal fusion, training studio, model
registry, inference optimisation, accessibility audit, deployment) depend on the decisions and resources in
§5. Phase 2 can start now.

## 7. Items completed in this phase

- Repository audit (this document), including the architecture assessment (§3A).
- Dataset licence check by web search, with sources (§4). NSL23 identified as the first public Nepali dataset.
- Dependency check: `pip check` reports no broken requirements.
- Secret-key guard in the Django settings.
- A warning when a run's test set has fewer than 20 videos.

## 8. Known limitations of this audit

- Dataset licences were checked by web search only. Several are conflicting or unclear, and each needs confirmation on the official page. Nothing here is legal advice.
- No benchmark was run. The only accuracy figure in the repository comes from a test split of about three
  videos.
- The Vue, Laravel and FastAPI architecture in the brief was not evaluated in depth, because it requires a
  decision on the stack first (§5).
