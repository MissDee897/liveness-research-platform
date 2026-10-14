# Thesis Dataset Additions

## Chapter 2: Literature Review

### FaceForensics++

FaceForensics++ is a widely used benchmark for manipulated facial-video detection. It provides genuine YouTube facial videos together with manipulated counterparts generated using multiple face-manipulation techniques, including DeepFakes, Face2Face, FaceSwap, NeuralTextures, and FaceShifter. The benchmark also provides different compression levels, allowing detection methods to be evaluated under conditions that more closely resemble practical video distribution. In this study, the `c23` compressed release is used to evaluate passive liveness detection under controlled device and lighting conditions. The benchmark's standardized manipulation categories and metadata make it suitable for comparing liveness performance across real and attack samples (Rössler et al., 2019).

### DFDC as a complementary benchmark

The Deepfake Detection Challenge (DFDC) dataset provides a complementary large-scale benchmark for manipulated facial-video research. Unlike FaceForensics++, DFDC was collected through a challenge-oriented pipeline with a broader set of subjects, recording conditions, and manipulation examples. It can therefore provide an external validation set for assessing whether findings observed on FaceForensics++ generalize to a different data-collection protocol. In the present platform, DFDC is supported as an optional separate dataset and should not be merged with FaceForensics++ without a predefined cross-dataset experimental design (Dolhansky et al., 2020).

## Chapter 3: Research Design and Methodology

### 3.9 Dataset Description

The primary dataset is FaceForensics++, an open-source benchmark containing genuine and manipulated facial videos. Genuine samples are obtained from the `original_sequences/youtube/c23/videos/` directory. Manipulated samples are obtained from the `manipulated_sequences/` directories for DeepFakes, Face2Face, FaceSwap, NeuralTextures, and FaceShifter, with each manipulation category using its corresponding `c23/videos/` directory. The dataset manager maps genuine videos to the `REAL` class and all manipulation categories to the `FAKE` class. For each fake video, the manipulation category is retained as `manipulation_type`; the compression level is retained as `compression` and is set to `c23` for this study.

The experimental pipeline indexes the videos, applies one of three device resource profiles (high, mid, or low), applies one of three lighting conditions (optimal, moderate, or poor), and evaluates CHROM-based remote photoplethysmography (rPPG) liveness detection. Performance is summarized using accuracy, false acceptance rate, false rejection rate, ANOVA, and Tukey's honestly significant difference post-hoc comparisons. DFDC may be indexed separately as a complementary benchmark for future cross-dataset validation.

### 3.9.3 Ethical Compliance

The FaceForensics++ data are used under the access conditions and research license specified by the dataset authors. The dataset is accessed only for the approved academic research purpose, is not redistributed, and is stored in a controlled local environment. The study reports aggregate experimental results rather than identifying or profiling individuals. Any future use of DFDC will follow its corresponding access conditions and terms. The platform does not use the dataset to make decisions about real banking customers or other operational subjects.

## References

Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Nießner, M. (2019). FaceForensics++: Learning to detect manipulated facial images. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 1-11. https://doi.org/10.1109/ICCV.2019.00009

Dolhansky, B., Bitton, J., Pflaum, B., Lu, J., Howes, R., Wang, M., & Ferrer, C. C. (2020). The deepfake detection challenge (DFDC) dataset. *arXiv preprint arXiv:2006.07397*.

## BibTeX

```bibtex
@inproceedings{rossler2019faceforensicspp,
  title={FaceForensics++: Learning to Detect Manipulated Facial Images},
  author={Rössler, Andreas and Cozzolino, Davide and Verdoliva, Luisa and Riess, Christian and Thies, Justus and Nießner, Matthias},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={1--11},
  year={2019},
  doi={10.1109/ICCV.2019.00009}
}

@article{dolhansky2020dfdc,
  title={The Deepfake Detection Challenge (DFDC) Dataset},
  author={Dolhansky, Brian and Bitton, Joanna and Pflaum, Ben and Lu, Jiku and Howes, Russell and Wang, Menglin and Ferrer, Cristian Canton},
  journal={arXiv preprint arXiv:2006.07397},
  year={2020}
}
```