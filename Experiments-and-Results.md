# Experiments & Results: Turkish Lip Reading Models

## Introduction
Automatic lip reading, also known as visual speech recognition (VSR), is the task of decoding speech from visual information alone, without relying on audio signals. This technology has broad applications in assistive communication for hearing-impaired individuals, silent speech interfaces, and robust speech recognition systems in noisy environments. In this study, five distinct deep learning architectures are explored and evaluated for Turkish word-level lip reading using a dataset of 55 words spoken by multiple speakers.
The models investigated range from hybrid 3D CNN-Conformer networks designed to simultaneously capture spatial and temporal lip features, to dual-stream Transformer-based architectures, self-supervised Vision Transformer (ViViT) backbones, large-scale pre-trained models such as DINOv2, and modern ConvNeXt-Transformer hybrids. Each model is trained and evaluated on the same 55-class Turkish lip reading dataset, enabling a fair comparison of performance across architectures. Key evaluation metrics include Top-1 accuracy, F1-score, precision, and recall.
The following sections present the experimental setup, architectural details, training strategies, and quantitative results for each model. A summary comparison table is provided at the beginning to offer a high-level overview of performance across all five approaches.


| Name of The Model | F1 Score | Validation Accuracy | Train Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3DCNN + Conformer** | 80.81% | 80.67% | 83.13% | 83.26% | 80.67% |
| **ResNet18 + 3DCNN + Transformer** | 51.17% | 49.70% | 80.51% | 62.97% | 49.70% |
| **DinoV2 Small Patch 14** | 37.32% | 40.51% | 80.08% | 34.83% | 69.13% |
| **ViVit** | 38.00% | 45.43% | 80.50% | 48.00% | 37.00% |
| **Hybrid ConvNeXt + Transformer** | 57.15% | 61.21% | 96.44% | 64.00% | 56.00% |

## 1. 3D CNN + Conformer Model

### 1.1 Architectural Strategy and Motivation

The core of this model choice lies in a hybrid architecture that synergizes spatial-temporal feature extraction with long-range dependency modeling.

#### 1.1.1 3D Convolutional Neural Networks (3D CNN)

Standard 2D CNNs process images as static entities. In lip reading, the "meaning" is stored in the transition between frames.

Mechanism: By using 3D kernels, the model confluences spatial information (lip shape) and temporal information (velocity of movement) simultaneously.

Role: It acts as a "frontend" to capture micro-motions like the rounding of lips or dental contact.

#### 1.1.2 The Conformer Block

While 3D CNNs are excellent for local patterns, they struggle with long-range context. The Conformer bridges this gap by integrating:

- Multi-Head Self-Attention (MHSA): Captures global dependencies (e.g., how the start of a word influences the end).
- Convolution Modules: Enhances the model's ability to pick up local, fine-grained temporal features that attention might smooth over.

---

### 1.2 Model Workflow

The data flows through a sophisticated hierarchy:

Feature Extraction: 3D CNN + Residual Blocks extract high-level spatio-temporal representations.

Dimensionality Reduction: Temporal Pooling reduces the frame rate to the most salient features.

Contextual Encoding: Positional Encoding adds a sense of "time" before the Conformer layers process the sequence globally.

Classification: Masked Temporal Pooling ensures the model ignores padded frames during the final decision-making in the Fully Connected layer.

---

### 1.3 Diagnostic Analysis: Confusion Matrix Evaluation

The overall performance of the 3D CNN + Conformer model is visually validated through the provided Confusion Matrix for the 55 Turkish words.
[text](
<img width="792" height="618" alt="image" src="https://github.com/user-attachments/assets/eb29cef5-ce73-4d7e-bc0a-2b700721d8ba" />
)

Figure 1: [Confusion Matrix of the model]
[text](
<img width="291" height="115" alt="image" src="https://github.com/user-attachments/assets/6db2dde0-7034-478f-8dba-e973c3ac5c08" />
)
Figure 2: [Screenshot of the last epoch]

#### 1.3.1 Key Observations from the Matrix

Strong Diagonal Dominance: The matrix shows a clear, dark blue diagonal line spanning from the top-left to the bottom-right. This indicates that the vast majority of test samples were correctly classified into their respective categories, aligning with our 80.67% validation accuracy.

Minimal Off-Diagonal Scatter: The areas outside the diagonal are mostly white or very light blue, signifying low misclassification rates across most word pairs. This is a strong indicator of high Precision (83.26%).

#### 1.3.2 Phonetic and Visual Confusion Analysis

Despite the high accuracy, the matrix reveals small "clusters" of confusion which provide valuable insights into the lip-reading task:

Viseme Similarity: Minor confusion is observed between words like "ben", "bir", and "biz". Since these words start with the same labial consonant (/b/), their initial visual cues are identical. The model relies on the subsequent Conformer layers to distinguish them via temporal context.

Short Word Dynamics: Words with fewer frames (e.g., "ve", "bir") show slightly more scattered predictions compared to longer, more visually distinct words like "televizyon" or "buzdolabı".

#### 1.3.3 Conclusion on Matrix Results

The concentration of values on the diagonal proves that the model has successfully moved beyond simple pattern matching and has learned the complex spatio-temporal semantics of Turkish lip movements. The low variance in the distribution of errors suggests that the model is ready for real-world application or can be further refined using a Language Model (LM) to resolve the remaining minor phonetic ambiguities.

---

### 1.4 Conclusion and Future Directions

The 3D CNN + Conformer approach proves to be a highly effective solution for lip reading. The 3D CNN handles the "physics" of the movement, while the Conformer handles the "grammar" of the temporal sequence.

Suggested Enhancements:

- Data Diversification: Introduce varying lighting conditions and profile angles to test robustness of MediaPipe-based ROI extraction.
- Language Modeling: Integrating a CTC (Connectionist Temporal Classification) loss or a language model decoder could further improve results for continuous speech tasks.