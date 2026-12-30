# Testing for shortcut learning in facial image classification

A pretrained ResNet-18 scored 100% on a public stroke / non-stroke face dataset. This repository asks why.

**The labels of all 315 test images can be predicted from image width and height alone.** The results
below describe agreement with this dataset's labels. They do not show that any model detects stroke,
and nothing here is fit for clinical use.

## Data

[Annotated Facial Images for Stroke Classification](https://www.kaggle.com/datasets/abdussalamelhanashy/annotated-facial-images-for-stroke-classification)
(Kaggle). No images are included here. The collection method and the clinical basis of the labels are unknown to us.

3,749 images (1,249 stroke, 2,500 non-stroke) were reduced to 2,094 face crops by removing conflicting
records and near-duplicates (perceptual hash) and images with no detected face.

## Results

| Experiment | Correct | Accuracy |
|---|---|---|
| ResNet-18, colour | 315 / 315 | 100% |
| ResNet-18, grayscale | 315 / 315 | 100% |
| ResNet-18, without cleaning or cropping | 315 / 315 | 100% |
| ResNet-18, 30% of the data for training | 313 / 315 | 99.37% |
| CNN trained from scratch | 299 / 315 | 94.92% |
| ResNet-18, five folds (pooled) | 1,779 / 1,779 | 100% |
| Lookup on width and height only | 315 / 315 | 100% |
| ResNet-18, 10 image resolutions held out | 243 / 314 | 77.39% |

With resolutions held out, sensitivity was 46.09%. Full metrics are in `results/metrics.csv`.

## Limits

* Patient identities are unavailable, so the same person may appear on both sides of a split.
* One dataset and one random seed for the main experiments.
* The held-out-resolution test uses a different split from the others, so the drop is not a controlled
  comparison of resolution alone.
* No independent clinical data.

## Files

* `audit.py`: the audit (grouped splits, all experiments above, size-only lookup).
* `original/ai-detect-cnn.ipynb`: the first pipeline, where the 100% score appeared. Outputs are removed
  because they showed faces. It also contains HOG baselines and Grad-CAM.

## Running

`audit.py` was written to run as Kaggle notebook cells with a GPU and the dataset attached. It checks the
image files against fixed fingerprints and stops if the dataset has changed. Package versions of the
reported run are in `requirements.txt`; seed 42. Retraining on other hardware may give slightly different numbers.

Undergraduate research with Prof. Abdul Rasool, CSE (AI & ML), Lords Institute of Engineering and Technology.

**Use of AI tools:** AI tools helped with code and documentation. I reviewed the results."
