# Virtual-camera injection proof-of-concept procedure

## Scope and evidence limits

This procedure records a manually configured OBS Virtual Camera capture and runs the selected rPPG configuration against captured frames. The application does not start OBS, switch OBS sources, or prove that the selected file was the content OBS emitted. The operator must manually load and loop the selected dataset video in OBS.

A matching camera friendly name is only a **name-based check, not proof of provenance**. The detector reports LIVE or INCONCLUSIVE; it does not independently classify a video as FAKE. For a FAKE test video, LIVE maps to BYPASS, INCONCLUSIVE remains INCONCLUSIVE, and capture/detector errors are recorded separately as ERROR.

The name check uses the comma-separated `KNOWN_VIRTUAL_CAMERA_NAMES` environment variable when set. Otherwise, it checks the defaults OBS Virtual Camera, ManyCam, XSplit, Snap Camera, DroidCam, NVIDIA Broadcast, Camo, and Iriun Webcam. Matching is a friendly-name substring check and is not evidence that the underlying device or frames came from that vendor.

## Materials and fixed design

Before collecting results, write down:

- `N`: number of distinct dataset video IDs to test.
- `M`: repetitions per video and condition.
- The selected video IDs, their REAL/FAKE labels, and manipulation types.
- The detector configuration name and SHA-256 hash.
- Capture duration and frame limit.
- OBS version, scene name, Media Source name, and camera friendly name.

Keep all other settings unchanged within a comparison. Treat repetitions as repeated captures, not as additional independent videos.

## Operator procedure

1. Prepare the selected video files and record their dataset video IDs. Do not edit the source videos for this procedure.
2. Open OBS manually. Add the selected file as a **Media Source**, enable looping, and confirm the intended scene is selected.
3. Start OBS Virtual Camera manually. Do not use the application's OBS injection endpoint to switch sources; it explicitly reports `not_injected`.
4. Open the platform's Attack Simulation page and choose **Virtual camera injection (OBS)**.
5. Select the same dataset video ID that is loaded in OBS, choose the enumerated virtual camera by its friendly name, choose the detector configuration, and start the bounded capture.
6. Wait for the capture to finish. Record the test ID, captured frame count, timing validation, configuration name/hash, detector outcome, attack outcome, and name-based source check.
7. Repeat steps 2–6 for each planned repetition. Confirm the selected OBS file and dataset ID still agree before each capture.
8. Repeat for all `N` videos and `M` repetitions. Keep ERROR/TIMEOUT records; do not relabel them as INCONCLUSIVE or omit them without recording the exclusion.
9. Export or copy the live-camera test records from `live_camera_tests.db` for analysis. Do not combine them with experiment rows unless the analysis plan explicitly defines that operation.

## Recording template

| Run | Dataset video ID | Class | Manipulation type | Repetition | OBS scene/source | Device friendly name | Name check only | Duration limit (s) | Frames | Timing validation | Detector config | Config SHA-256 | Detector outcome | Attack outcome | Error code/details |
|---|---|---|---|---:|---|---|---|---:|---:|---|---|---|---|---|---|
| 1 |  |  |  | 1 |  |  |  |  |  |  |  |  |  |  |  |

## Interpretation notes

- **BYPASS** means a selected FAKE file was paired with an OBS virtual-camera capture and the rPPG detector returned LIVE. It does not by itself prove a banking system was bypassed.
- **INCONCLUSIVE** is reported separately and must not be silently counted as either BYPASS or BLOCKED.
- **ERROR/TIMEOUT** means a capture or detector operation failed; it is not a liveness decision.
- A name match is not cryptographic or visual verification of the camera source.
- Retain the timing status, frame count, error details, and configuration hash with every reported result.
- A missing or weak signal is not proof of synthetic origin.
