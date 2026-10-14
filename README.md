Liveness Detection Research Platform

This repository implements a passive liveness detection research prototype for evaluating rPPG-based signal extraction under realistic device and lighting stress conditions.

Overview

- Backend: Python + Flask
- Frontend: React + TypeScript + Material UI
- Core research workflow: dataset indexing -> device simulation -> lighting simulation -> rPPG detection -> statistical analysis

Research configuration

- Device resource profiles: high, mid, low
- Lighting conditions: optimal, moderate, poor
- rPPG detector: CHROM-based liveness extraction
- Statistical post-hoc test: Tukey HSD
- Dataset reference: FaceForensics++-style local dataset and manipulated video index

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

DeepFaceLab and FaceSwap are optional external GPU tools. This machine currently reports Intel UHD graphics and no NVIDIA CUDA tooling, so these wrappers are detection/launch hooks only. Install the external project and configure `backend/deepfake_config.json` on a compatible GPU machine before attempting generation.

Validation

Run the focused persistence regression tests:

python -m pytest backend/tests/test_experiment_persistence.py

This project is intended for academic research prototyping and not production deployment.
