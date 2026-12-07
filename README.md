# Pneumonia Detection from Chest X-rays Using Deep Learning
 
A comparative study of 16 deep learning models for three-class chest X-ray classification (Normal, Bacterial Pneumonia, Viral Pneumonia), including 9 hybrid architectures that combine VGG19 with a second network.
 
This work was presented at:
 
- **NACORE-26**, Amal Jyothi College of Engineering (March 2026): *Comparative Study of Deep Learning Models for Pneumonia Classification*
- **2nd International Conference on Artificial Intelligence and Machine Learning**, Bharata Mata College (January 2026): *Comprehensive Evaluation of Hybrid Deep Learning Models for Multi-Class Pneumonia Detection Using Chest X-Ray Images*
 
> **Status: development-stage results.** The accuracies below come from the original experiments. A review of the evaluation pipeline found issues that can make them optimistic and make some comparisons uneven (see [Limitations and Evaluation Notes](#limitations-and-evaluation-notes)). A controlled re-evaluation on a single fixed split is planned.
 
## Overview
 
The project asks two questions:
 
1. How well do standard pre-trained CNNs classify chest X-rays into Normal, Bacterial and Viral pneumonia?
2. Do hybrid models that combine VGG19 with another network (DenseNet, ResNet, Inception, EfficientNet, a Transformer block or a custom CNN) improve on them?
 
Classes: **Normal**, **Bacterial Pneumonia**, **Viral Pneumonia**.
 
## Dataset
 
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) on Kaggle.
 
The original binary labels (Normal / Pneumonia) were reorganized into three classes by splitting the pneumonia images into **Bacterial** and **Viral** using the image filenames. The original train, validation and test folders were merged and re-split 70:20:10.
 
| Pipeline | How classes were handled | Test set |
|---|---|---|
| Base models | Classes capped at 3,000 images each (the classes are smaller than this, so they were not balanced). 4,107 train / 1,172 validation / 590 test images | 590 images (280 Normal, 159 Bacterial, 151 Viral) |
| Hybrid models | Minority classes oversampled with image augmentation to match the largest class, then split 70:20:10 | 840 images (280 per class) for most models; 453 images (151 per class) for the Transformer and custom CNN hybrids |
 
## Models
 
**Base models (7):** VGG16, VGG19, DenseNet121, DenseNet201, MobileNetV2, InceptionV3, InceptionResNetV2.
Each uses a frozen ImageNet backbone, then Flatten, Dense(256, ReLU), Dropout(0.5) and a 3-class softmax. Trained with Adam (learning rate 1e-4) for 20 epochs. No fine-tuning.
 
**Hybrid models (9):** VGG19 combined with ResNet50V2, InceptionV3, DenseNet121, DenseNet201, EfficientNetV2B0, a Transformer block, a custom CNN or InceptionResNetV2, plus EfficientNetV2B0 + DenseNet201.
 
Hybrid architecture (example: VGG19 + DenseNet201):
 
1. A shared input feeds two pre-trained branches (VGG19 and DenseNet201).
2. Each branch is pooled with Global Average Pooling.
3. The two feature vectors are concatenated.
4. Classifier head: Dense(1024, Swish), BatchNormalization, Dropout(0.5), 3-class softmax.
 
**Hybrid training (two stages):**
 
1. **Stage 1:** both backbones frozen, train the classifier head (AdamW, learning rate 1e-3, up to 20 epochs).
2. **Stage 2:** unfreeze the top layers of each backbone and fine-tune (AdamW, learning rate 1e-5, up to 25 epochs).
 
Both stages use early stopping on validation loss (patience 10) and checkpointing on validation accuracy. Training augmentation: rotation, shifts, shear, zoom and horizontal flip.
 
## Results
 
### Base models
 
Test accuracy from `model.evaluate` on the 590-image test set. InceptionResNetV2 was evaluated on a different 1,119-image test set.
 
| Model | Test accuracy (%) |
|---|---|
| VGG16 | 79.66 |
| VGG19 | 82.71 |
| DenseNet121 | 78.81 |
| DenseNet201 | 78.31 |
| MobileNetV2 | 78.98 |
| InceptionV3 | 77.97 |
| InceptionResNetV2 | 78.64 |
 
Per-class reports and confusion matrices for the base models are not shown, because they were generated with a shuffled test generator and are not reliable (see below).
 
### Hybrid models
 
| Hybrid model | Test accuracy (%) | Test images | Viral recall |
|---|---|---|---|
| VGG19 + ResNet50V2 | 84.17 | 840 | 0.65 |
| VGG19 + InceptionV3 | 84.40 | 840 | 0.62 |
| VGG19 + DenseNet121 | 85.83 | 840 | 0.68 |
| **VGG19 + DenseNet201** | **88.33** | 840 | 0.78 |
| VGG19 + EfficientNetV2B0 | 85.83 | 840 | 0.68 |
| EfficientNetV2B0 + DenseNet201 | 87.14 | 840 | 0.73 |
| VGG19 + Transformer | 82.34 | 453 | 0.73 |
| VGG19 + Custom CNN | 77.04 | 453 | 0.57 |
| VGG19 + InceptionResNetV2 | **[TO ADD]** | **[TO ADD]** | **[TO ADD]** |
 
### Best model: VGG19 + DenseNet201
 
Test accuracy 88.33% on 840 images (280 per class). Macro-average precision, recall and F1: 0.88.
 
| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Bacterial | 0.85 | 0.88 | 0.86 |
| Normal | 0.91 | 0.99 | 0.95 |
| Viral | 0.89 | 0.78 | 0.83 |
 
ROC AUC: Bacterial 0.96, Normal 1.00, Viral 0.95.
 
Confusion matrix (rows are true labels, columns are predictions):
 
| True \ Predicted | Bacterial | Normal | Viral |
|---|---|---|---|
| **Bacterial** | 246 | 10 | 24 |
| **Normal** | 0 | 278 | 2 |
| **Viral** | 45 | 17 | 218 |
 
### Observations
 
- **Normal X-rays are easy to identify.** Normal recall was 96 to 99% across the hybrid models.
- **Viral pneumonia is the hardest class.** Viral recall ranged from 0.57 to 0.78 across the hybrids, and viral cases were most often predicted as bacterial (45 of 280 in the best model).
- **Among the hybrids tested on the same-size 840-image test set, VGG19 + DenseNet201 scored highest (88.33%), followed by EfficientNetV2B0 + DenseNet201 (87.14%).** Differences of one to three points are within the uncertainty of a test set this size (roughly plus or minus 2 points at 95% confidence), so the ranking among the top models should not be treated as conclusive.
- **Base and hybrid models are not directly comparable.** The hybrids scored higher in these runs, but they differ from the base models in training setup (two-stage fine-tuning vs a frozen backbone) and in test set, so the comparison is not controlled.
 
## Limitations and Evaluation Notes
 
- **Possible train/test leakage in the hybrid pipeline.** Class balancing by augmentation was applied before the train/validation/test split, so an augmented copy of an image can fall in the test set while its source image is in the training set. This can inflate test accuracy.
- **No fixed random seed and no patient-level split.** Each experiment created its own random split, so models were not tested on identical images. The dataset can contain several images per patient, so images from the same patient may appear in both training and test sets.
- **Different test sets.** Test sets differ in size and class balance between the base models (590 images, imbalanced), most hybrids (840, balanced) and two hybrids (453, balanced).
- **Unreliable base-model reports.** The base notebooks computed classification reports and confusion matrices with a shuffled test generator, so predictions and labels were misaligned. Only the accuracy from `model.evaluate` is reported for the base models.
- **Single data source.** The dataset consists of pediatric chest X-rays from one source, so results may not generalize to other populations or imaging equipment.
- **Not a clinical tool.** This is a research prototype. It has not been clinically validated and must not be used for diagnosis.
 
## Planned Re-evaluation and Future Improvements
 
- Re-run the strongest models on **one fixed split**, with a fixed random seed and, where possible, a patient-level split.
- Apply augmentation or oversampling to the **training data only**, or use class weights.
- Use `shuffle=False` for all evaluation generators and regenerate every classification report and confusion matrix.
- Report all models in a single table on the **same test images**, with confidence intervals.
- Add explainability (for example Grad-CAM) to check that the models focus on lung regions.
- Evaluate on an external dataset to test generalization.
- Optimize the best model for lighter deployment.
 
 
 
## How to Run
 
The notebooks were written for **Google Colab** with the dataset stored in Google Drive.
 
1. Clone the repository:
```bash
git clone https://github.com/NazreenShanavaz/pneumonia-detection-chest-xray.git
cd pneumonia-detection
```
2. Download the dataset from Kaggle and place it in your Google Drive (for example `MyDrive/chest_xray`).
3. Open a notebook in Colab and update the dataset path in the data preparation cell.
4. Run the cells from top to bottom.
 
To run locally, install the dependencies and replace the Google Drive mount with a local path:
 
```bash
pip install tensorflow scikit-learn numpy matplotlib seaborn
```
 
## Technologies Used
 
- Python
- TensorFlow / Keras
- scikit-learn
- NumPy
- Matplotlib, Seaborn
- Google Colab
 
## Author
 
**Nazreen Shanavaz**
B.Tech in Computer Science and Engineering, Amal Jyothi College of Engineering
[GitHub](https://github.com/NazreenShanavaz) | [LinkedIn](https://linkedin.com/in/nazreens)
 
## License
 
This project is licensed under the MIT License.
 