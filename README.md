Liveness Detection Research Platform

This repository implements a passive liveness detection research prototype for evaluating rPPG-based signal extraction under realistic device and lighting stress conditions.

Overview

- Backend: Python + Flask
- Frontend: React + TypeScript + Material UI
- Core research workflow: dataset indexing -> device simulation -> lighting simulation -> rPPG detection -> statistical analysis

Research configuration

- Device resource profiles: high, mid, low
- Lighting profiles: normal, dim, bright, backlit, noisy
- rPPG detector: CHROM-based liveness extraction
- Statistical post-hoc test: Tukey HSD
- Dataset reference: FaceForensics++-style local dataset and manipulated video index

The shared device and lighting profile definitions are in `backend/src/simulation_profiles.json`; both simulators and the experiment runner load this file. The older lighting names `optimal`, `moderate`, and `poor` remain accepted as aliases for `bright`, `normal`, and `dim`. Device simulation applies resolution scaling, timestamp-based frame resampling, seeded noise, brightness/contrast, saturation, and configured JPEG frame compression before MP4V output through OpenCV's FFmpeg backend. OpenCV's VideoWriter quality control is unavailable in the tested build, so compression quality is implemented with JPEG encoding and decoding per frame. Lighting simulation applies brightness/contrast, seeded noise, and a radial backlight approximation. Both simulators reopen their output and verify the measured resolution, frame rate, frame count, and duration where applicable; the effective parameters and measurements are returned with each processed result.

Factorial experiment batches create linked child experiments for selected device, lighting, and detector configurations. The batch selects the video sample once, then stores that same seed and exact video-ID list in every child. Each child remains subject to the existing completion, integrity, and explicit-review gates. Pooled analysis refuses cancelled, incomplete, unapproved, or incorrectly linked children; it reports condition-specific bypass/inconclusive rates, REAL false-rejection rates, paired Friedman tests with Kendall's W, and exact paired sign tests with Holm correction for binary post-hoc comparisons. Friedman comparisons require the same video blocks in each condition; the binary outcomes have many ties, which can limit power. The results page includes the pooled estimates and a device-by-lighting table suitable for heatmap plotting. Cancellation does not make a batch or child eligible for analysis.

Named detector configurations are `CHROM-default`, `CHROM-strict`, and `CHROM-lenient`. The default preserves the existing prototype limits: 42-240 BPM, signal quality >=0.35, SNR >=0 dB, and consistency >=0.4. The proposed strict profile uses 60-180 BPM, quality >=0.50, SNR >=3 dB, and consistency >=0.60; the lenient profile uses 42-240 BPM, quality >=0.20, SNR >=-3 dB, and consistency >=0.20. These are sensitivity-analysis settings, not clinically validated thresholds. Each new experiment stores its selected profile, all parameter values, and a SHA-256 parameter hash in its configuration. Results store heart rate, SNR, signal quality, consistency, extracted signal length, face-detection rate, and a `bvp_present` flag; measurements that cannot be computed remain NULL. `bvp_present` only indicates that a non-empty CHROM signal was extracted; it does not establish a genuine physiological BVP or prove liveness. This prototype reports `LIVE` or `INCONCLUSIVE`, not an independent `FAKE` classification.

For new experiment rows, the detector outcome is `LIVE`, `INCONCLUSIVE`, or `ERROR`; the detector does not classify `FAKE`. A `LIVE` outcome on a known FAKE video maps to `attack_outcome: BYPASS`; an `INCONCLUSIVE` outcome remains `INCONCLUSIVE`. On a REAL video, `LIVE` maps to `ACCEPTED`, while `INCONCLUSIVE` remains separate. Detection errors are stored as `ERROR` and excluded from rates. The `policy_decision` JSON records both interpretations: fail-closed treats an inconclusive FAKE as `BLOCKED` and an inconclusive REAL as `STEP_UP_OR_REJECTED`; fail-open treats either as `ACCEPTED`. `BLOCKED` is a policy interpretation only, never a stored attack outcome. Statistics report these policies side by side, with 95% Wilson intervals and denominators. A missing or weak signal is not proof of synthetic origin.

Dataset

The primary dataset is FaceForensics++, an open-source REAL and FAKE facial-video benchmark (Rössler et al., 2019). The loader supports the official nested layout for original YouTube videos and the `c23` DeepFakes, Face2Face, FaceSwap, NeuralTextures, and FaceShifter manipulation sets. See [documentation/dataset_notes.md](documentation/dataset_notes.md) for access, preparation, mapping, and citation details.

After receiving approved access, extract the dataset without flattening it and configure the root before starting the backend:

```powershell
$env:FACEFORENSICS_ROOT = 'C:\FaceForensicsData'
```

Then scan and inspect it:

```powershell
Invoke-RestMethod -Method Post http://localhost:5001/api/dataset/scan
Invoke-RestMethod http://localhost:5001/api/dataset/info
```

The dataset manager also provides optional DFDC indexing through `scan_dfdc(root)` for a separately designed comparison experiment. FaceForensics++ citation: Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Nießner, M. (2019). *FaceForensics++: Learning to detect manipulated facial images*. Proceedings of the IEEE/CVF International Conference on Computer Vision. https://doi.org/10.1109/ICCV.2019.00009

Project structure

- backend/: Flask API, experiment runner, simulators, dataset manager, rPPG logic
- frontend/: React interface for datasets, simulation, statistics, and experiment execution
- data/: original, manipulated, processed, and results folders

Setup

1. Create and activate a Python virtual environment.
2. Install backend dependencies:

	pip install -r backend/requirements.txt

3. Install frontend dependencies:

	cd frontend
	npm install

4. Start the backend:

	cd backend
	python app.py

5. Start the frontend:

	cd frontend
	npm start

Usage notes

- The backend exposes simulation, dataset, statistics, and attack-generation endpoints through Flask.
- The frontend is designed to run locally against the backend API on port 5001.
- OBS virtual camera and DeepFaceLab/FaceSwap generation helpers are included as optional tooling hooks and will fail gracefully when not configured.

Supervised OBS Virtual Camera capture (Windows)

The separate live-camera workflow enumerates DirectShow devices by friendly name and can select `OBS Virtual Camera` explicitly. The isolated capture worker rechecks that the selected name still maps to the enumerated index (and device path, when available) before opening it. First list available devices:

```powershell
Invoke-RestMethod http://127.0.0.1:5001/api/live-camera-devices
```

Start a bounded capture by using the exact returned device name:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:5001/api/live-camera-tests `
  -ContentType 'application/json' `
  -Body '{"device_name":"OBS Virtual Camera","duration_seconds":20,"max_frames":600}'
```

The live-camera endpoints accept loopback requests only. Capture runs in a child process with open/read watchdogs; a blocked DirectShow call can be terminated, but driver behaviour is not guaranteed. Live-camera records are stored in `data/live_camera_tests.db`, separately from dataset experiment results, and camera frames are not saved. A `LIVE` result is the existing rPPG detector outcome only; it is not evidence that a virtual-camera injection attack succeeded or bypassed liveness.

DeepFaceLab and FaceSwap are optional external GPU tools. This machine currently reports Intel UHD graphics and no NVIDIA CUDA tooling, so these wrappers are detection/launch hooks only. Install the external project and configure `backend/deepfake_config.json` on a compatible GPU machine before attempting generation.

Validation

Run the focused persistence regression tests:

python -m pytest backend/tests/test_experiment_persistence.py

This project is intended for academic research prototyping and not production deployment.

Phase 7 evidence and exports

- The Objectives page summarizes the four research objectives and reads approved, valid experiment and batch evidence. Live virtual-camera records are displayed separately as supervised proof-of-concept evidence; the source check is name-based only.
- Download a reproducibility export for one approved experiment at `/api/export/experiments/<experiment_id>/csv` or `/json`, or one approved batch at `/api/export/batches/<batch_id>/csv` or `/json`. The existing validity and review gates apply; the JSON includes computed statistics and run metadata.
- Dataset video search and pagination are provided by `/api/dataset/videos?search=<text>&page=<number>&per_page=<number>`.
- The backend binds to `127.0.0.1` by default. Set `HOST` to override the bind address and `FRONTEND_ORIGIN` to configure the single allowed browser origin (default `http://localhost:3000`).
- Research log entries added through `/api/logs` are held in a bounded in-memory list and are cleared when the backend process restarts.
