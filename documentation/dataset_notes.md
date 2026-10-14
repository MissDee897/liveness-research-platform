# FaceForensics++ Dataset Notes

## Dataset identity

- Name: FaceForensics++
- Release: FaceForensics++ benchmark release, using the approved `c23` compressed videos
- Citation key: Rössler et al. (2019)
- Official project and access instructions: https://github.com/ondyari/FaceForensics
- Dataset access is controlled by the authors. Request access through the official project, accept the research terms, and download only the portions approved for this study.

## Local preparation

Set `FACEFORENSICS_ROOT` to the extracted dataset root. For example:

```powershell
$env:FACEFORENSICS_ROOT = 'C:\FaceForensicsData'
```

The expected layout is:

```text
C:\FaceForensicsData\
|-- original_sequences\
|   `-- youtube\c23\videos\             REAL
`-- manipulated_sequences\
    |-- DeepFakes\c23\videos\           FAKE / DeepFakes
    |-- Face2Face\c23\videos\            FAKE / Face2Face
    |-- FaceSwap\c23\videos\             FAKE / FaceSwap
    |-- NeuralTextures\c23\videos\      FAKE / NeuralTextures
    `-- FaceShifter\c23\videos\          FAKE / FaceShifter
```

Run the API scan after extraction:

```powershell
Invoke-RestMethod -Method Post http://localhost:5001/api/dataset/scan
Invoke-RestMethod http://localhost:5001/api/dataset/info
```

The manager labels the original YouTube videos `REAL`. Every supported directory below `manipulated_sequences` is labelled `FAKE`; its directory name is stored as `manipulation_type`, and `c23` is stored as `compression`. The generated `data/dataset_index.json` retains these fields for each video.

## Optional DFDC support

The manager also exposes `scan_dfdc(root)`. It expects `real/` and `fake/` directories and is intended for a separate complementary benchmark, not for merging DFDC into the primary FaceForensics++ index without an explicit experiment design decision.

## Reproducible download procedure

1. Request FaceForensics++ access from the official project page.
2. Download the approved original YouTube videos and the approved `c23` manipulation sets.
3. Extract them without flattening the directory hierarchy.
4. Set `FACEFORENSICS_ROOT` to the extraction root.
5. Start the backend and call `/api/dataset/scan`.
6. Record the generated counts and manipulation types from `/api/dataset/info` in the experiment log.

## Citation

APA:

Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Nießner, M. (2019). FaceForensics++: Learning to detect manipulated facial images. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 1-11. https://doi.org/10.1109/ICCV.2019.00009

BibTeX:

```bibtex
@inproceedings{rossler2019faceforensicspp,
  title={FaceForensics++: Learning to Detect Manipulated Facial Images},
  author={Rössler, Andreas and Cozzolino, Davide and Verdoliva, Luisa and Riess, Christian and Thies, Justus and Nießner, Matthias},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={1--11},
  year={2019},
  doi={10.1109/ICCV.2019.00009}
}
```

## Complementary DFDC benchmark

The Deepfake Detection Challenge (DFDC) dataset is a complementary large-scale benchmark. It should be downloaded and indexed as a separate experiment because its collection protocol and distribution differ from FaceForensics++.

APA:

Dolhansky, B., Bitton, J., Pflaum, B., Lu, J., Howes, R., Wang, M., & Ferrer, C. C. (2020). The deepfake detection challenge (DFDC) dataset. *arXiv preprint arXiv:2006.07397*.

BibTeX:

```bibtex
@article{dolhansky2020dfdc,
  title={The Deepfake Detection Challenge (DFDC) Dataset},
  author={Dolhansky, Brian and Bitton, Joanna and Pflaum, Ben and Lu, Jiku and Howes, Russell and Wang, Menglin and Ferrer, Cristian Canton},
  journal={arXiv preprint arXiv:2006.07397},
  year={2020}
}
```
