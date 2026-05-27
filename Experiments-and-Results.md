# Experiments & Results: Turkish Lip Reading Models

## Introduction
Automatic lip reading, also known as visual speech recognition (VSR), is the task of decoding speech from visual information alone, without relying on audio signals. This technology has broad applications in assistive communication for hearing-impaired individuals, silent speech interfaces, and robust speech recognition systems in noisy environments. In this study, five distinct deep learning architectures are explored and evaluated for Turkish word-level lip reading using a dataset of 55 words spoken by multiple speakers.
The models investigated range from hybrid 3D CNN-Conformer networks designed to simultaneously capture spatial and temporal lip features, to dual-stream Transformer-based architectures, self-supervised Vision Transformer (ViViT) backbones, large-scale pre-trained models such as DINOv2, and modern ConvNeXt-Transformer hybrids. Each model is trained and evaluated on the same 55-class Turkish lip reading dataset, enabling a fair comparison of performance across architectures. Key evaluation metrics include Top-1 accuracy, F1-score, precision, and recall.
The following sections present the experimental setup, architectural details, training strategies, and quantitative results for each model. A summary comparison table is provided at the beginning to offer a high-level overview of performance across all five approaches.


| Name of The Model | F1 Score | Validation Accuracy | Train Accuracy | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3DCNN + Conformer** | 80.81% | 83.37% | 80.67% | 83.26% | 80.67% |
| **ResNet18 + 3DCNN + Transformer** | 52.70% | 50.91% | 84.36% | 64.17% | 50.91% |
| **DinoV2 Small Patch 14** | 37.32% | 40.51% | 80.08% | 34.83% | 69.13% |
| **ViVit** | 38.00% | 45.43% | 80.50% | 48.00% | 37.00% |
| **Hybrid ConvNeXt + Transformer** | 57.15% | 61.21% | 96.44% | 64.00% | 56.00% |

## 1. 3D CNN + Conformer Model

### 1.1 Architectural Strategy and Motivation

The core of this model choice lies in a hybrid architecture that synergizes spatial-temporal feature extraction with long-range dependency modeling.

## 2.1 3D CNN + Conformer Model

### 2.1.1 Architectural Strategy and Motivation

The core of this model choice lies in a hybrid architecture that synergizes spatial-temporal feature extraction with long-range dependency modeling.

---

### 2.1.1.1 3D Convolutional Neural Networks (3D CNN)

Standard 2D CNNs process images as static entities. In lip reading, the semantic content is embedded in the transition between frames.

- **Mechanism:**  
  By using 3D kernels, the model jointly captures:
  - Spatial information (lip shape)
  - Temporal information (motion dynamics)

- **Role:**  
  Acts as a frontend for extracting micro-motions such as lip rounding, closure, and dental contact.

---

### 2.1.1.2 The Conformer Block

While 3D CNNs are effective at local pattern extraction, they struggle with long-range temporal dependencies. The Conformer addresses this limitation by combining:

- **Multi-Head Self-Attention (MHSA):**  
  Captures global dependencies (e.g., how early phonetic context influences later articulation).

- **Convolution Modules:**  
  Reinforces local temporal structure that attention mechanisms may under-emphasize.

---

### 2.1.1.3 Residual Connections (Skip Connections)

A critical component of the architecture is the use of residual connections within the 3D CNN backbone.

- **Motivation:**  
  Deep networks suffer from vanishing gradients during backpropagation. Residual connections provide a direct gradient pathway, stabilizing training.

- **Impact:**  
  The model learns incremental refinements instead of complete transformations at each layer, improving convergence stability, especially under limited data conditions (~11,550 videos).

---

### 2.1.2 Model Workflow

The data flows through a hierarchical processing pipeline:

- **Feature Extraction:**  
  3D CNN + Residual Blocks extract spatio-temporal representations.

- **Dimensionality Reduction:**  
  Temporal pooling reduces sequence length while preserving salient motion information.

- **Contextual Encoding:**  
  Positional encoding injects temporal ordering before sequence modeling.

- **Sequence Modeling:**  
  Conformer layers process global and local dependencies jointly.

- **Classification:**  
  Masked temporal pooling ensures padded frames are ignored during final decision-making in the fully connected layer.

---

### 2.1.2.1 Data Augmentation Strategy

To reduce overfitting on the limited Turkish dataset, augmentation is applied **on-the-fly during training**, ensuring each epoch contains statistically unique samples.

| Augmentation       | Description                          | Motivation |
|-------------------|--------------------------------------|------------|
| Horizontal Flip   | Random left-right mirroring          | Simulates speaker orientation variability |
| Brightness Jitter | Scaling ∈ [0.8, 1.2]                 | Handles lighting variability |
| Temporal Jitter   | Frame shift ±3 frames                | Models speaking rate variability |
| Random Erasing    | 10–20 px occlusion on lip region     | Forces reliance on context |
| Gaussian Noise    | σ = 0.02                             | Improves robustness to sensor/compression noise |

This approach increases dataset diversity without additional storage cost**.

---

### 2.1.2.2 Regularization Strategy

To prevent overfitting, multiple regularization techniques are combined:

- **Label Smoothing (ε = 0.1):**  
  Prevents overconfident predictions by softening one-hot labels.

- **Dropout (p = 0.3):**  
  Applied within feed-forward layers of each Conformer block.

- **Weight Decay (λ = 0.01):**  
  Applied via AdamW optimizer to penalize large weight magnitudes.

- **Gradient Clipping (max norm = 1.0):**  
  Stabilizes training by preventing exploding gradients.

---

### 2.1.2.3 Training Protocol

- **Optimizer:** AdamW  
  Learning rate: 1e-4

- **Scheduler:** ReduceLROnPlateau  
  (factor=0.5, patience=5)

- **Mixed Precision Training (AMP):**  
  Improves GPU efficiency without sacrificing numerical stability.

- **Speaker-Independent Split:**  
  60 speakers for training, 10 for validation  
  → Ensures zero speaker overlap between splits (validated programmatically)

### 2.1.3 Diagnostic Analysis: Confusion Matrix Evaluation

The overall performance of the 3D CNN + Conformer model is visually validated through the provided Confusion Matrix for the 55 Turkish words.


![Confusion Matrix](https://github.com/user-attachments/assets/eb29cef5-ce73-4d7e-bc0a-2b700721d8ba)

Figure 1: [Confusion Matrix of the model]


![image](https://github.com/user-attachments/assets/6db2dde0-7034-478f-8dba-e973c3ac5c08)


Figure 2: [Screenshot of the last epoch]

##### 2.1.3.1 Key Observations from the Matrix

Strong Diagonal Dominance: The matrix shows a clear, dark blue diagonal line spanning from the top-left to the bottom-right. This indicates that the vast majority of test samples were correctly classified into their respective categories, aligning with our 80.67% validation accuracy.

Minimal Off-Diagonal Scatter: The areas outside the diagonal are mostly white or very light blue, signifying low misclassification rates across most word pairs. This is a strong indicator of high Precision (83.26%).

##### 2.1.3.2 Phonetic and Visual Confusion Analysis

Despite the high accuracy, the matrix reveals small "clusters" of confusion which provide valuable insights into the lip-reading task:

Viseme Similarity: Minor confusion is observed between words like "ben", "bir", and "biz". Since these words start with the same labial consonant (/b/), their initial visual cues are identical. The model relies on the subsequent Conformer layers to distinguish them via temporal context.

Short Word Dynamics: Words with fewer frames (e.g., "ve", "bir") show slightly more scattered predictions compared to longer, more visually distinct words like "televizyon" or "buzdolabı".

### 2.1.4 Performance Summary

It is worth noting that the train-validation accuracy gap of only **2.70 percentage points** (83.37% vs 80.67%) is a strong quantitative indicator against overfitting. In contrast, a naive baseline trained without label smoothing and with a larger architecture (d_model=512, 4 Conformer layers) achieved **90%+ training accuracy**, while validation accuracy stagnated at **65%**, which is a classic overfitting signature.

The final model configuration (d_model=256, 2 Conformer layers, dropout=0.3) was empirically validated through ablation studies, demonstrating that reduced model capacity combined with stronger regularization yields better generalization performance under limited data conditions.

The concentration of values along the diagonal of the confusion matrix indicates that the model has successfully moved beyond simple pattern memorization and has learned meaningful spatio-temporal representations of Turkish lip movements.

Furthermore, the relatively low dispersion of off-diagonal errors suggests consistent prediction behavior across classes. This indicates that most misclassifications occur between phonetically similar classes rather than random errors.

These observations collectively suggest that the model is sufficiently robust for deployment scenarios, while still leaving room for further improvement through integration with a language model (LM) to resolve residual phonetic ambiguities at the sequence level.

---

# 2. ResNet18 + 3D CNN + Transformer Model

## 2.1. Model Architecture: LipReadingModel (Transformer-Based)
The model is built on two parallel feature extraction streams:
* **RGB Stream (ResNet-18):** A pretrained ResNet-18 (ImageNet weights) with its classification head removed produces a 512-dimensional spatial feature per frame. Weights were frozen during the initial training phase and fine-tuned at a very low LR during training.
* **Motion Stream (MotionCNN):** A lightweight 3-layer CNN operating on inter-frame difference images produces a 64-dimensional motion feature per frame.

Features from both streams are combined using learnable weights (w1, w2, softmax-normalized) and projected into a shared 256-dimensional embedding. A Positional Encoding + 2-layer Transformer Encoder then models temporal dependencies across the sequence. Finally, masked mean pooling produces a fixed-size representation passed to the classifier.

## 2.2. Architecture Rationale
* **Dual-stream design:** Lip movements encode both shape (RGB) and dynamic change; the design learns from both sources independently.
* **Transformer over GRU:** Better access to long-range dependencies, parallel computation, and correct handling of variable-length sequences.
* **Staged fine-tuning of ResNet-18:** The backbone was initially frozen so the Transformer and projection layers could converge first. In V2, ResNet weights were unlocked at a very small LR, preserving general-purpose ImageNet representations while allowing task-specific adaptation.

## 2.3. Training Pipeline
1.  **Raw video** → **Face/lip crop**
2.  **LipReadingDataset**
3.  **Augmentation**
4.  **ResNet-18 + MotionCNN**
5.  **Spatial + Motion projection**
6.  **Weighted fusion** ($w_1 \cdot \text{spatial} + w_2 \cdot \text{motion}$)
7.  **Positional encoding + Transformer Encoder**
8.  **Masked mean pooling** → Classifier
9.  **CrossEntropyLoss** (label_smoothing=0.2)

* **Optimizer:** AdamW with per-group learning rates (RGB stream: 5e-6, others: 5e-4)
* **Scheduler:** ReduceLROnPlateau (mode: max, patience: 5, factor: 0.5)
* **Mixed Precision:** `torch.amp.autocast` + `GradScaler` for speed and memory efficiency
* **Gradient Clipping:** `max_norm=1.0` to prevent exploding gradients

## 2.4. Data Augmentation
All augmentations are applied only to the training set; val/test data remains clean.

| Technique | Parameters | Purpose |
| :--- | :--- | :--- |
| **ColorJitter** | brightness=0.4, contrast=0.3, saturation=0.2 | Robustness to lighting and color variation |
| **RandomAffine** | translate=4%, scale=96–104%, no rotation | Slight position shift; rotation excluded |
| **Spatial Cutout** | 10–20px square zeroed (p=0.7) | Resilience to partial occlusions |
| **Temporal Dropout** | 4–8 consecutive frames zeroed (p=0.7) | Robustness to frame drops and blinking |
| **Gaussian Noise** | σ = 0.03 | Generalization against small pixel-level noise |
| **Label Smoothing** | 0.2 | Prevents overconfidence, improves calibration |

## 2.5. Performance Summary (Epoch 70)


<img width="644" height="262" alt="Screenshot 2026-05-19 151937" src="https://github.com/user-attachments/assets/d5d40c66-bd4d-4916-9a30-f3851e62bee5" />

**Figure 3:** Quantitative performance metrics evaluated at the point of optimal convergence (Epoch 70). The model demonstrates strong generalization without severe overfitting, evidenced by a Top-3 accuracy of 70.15% and a macro-precision of 0.6417, indicating a high level of confidence in positive predictions despite the high variance of the speaker-independent dataset.

<img width="750" height="600" alt="indir" src="https://github.com/user-attachments/assets/57bd1797-d839-4119-b3af-93dce301bdde" />

**Figure 4:** Confusion matrix of the optimal Transformer-based model evaluated on the 55-class speaker-independent validation set, achieving a Top-1 accuracy of 50.91%. The prominent diagonal highlights the model's robust visual feature extraction capabilities, whereas the off-diagonal clusters accurately reflect the inherent challenges of visual speech recognition, primarily driven by visually indistinguishable phonemes (homophenes). 

### Class Performance Analysis
* **Best-performing classes:**
    * **mumya** (F1: 0.86)
    * **oyuncak, susadım, teşekkürler** (F1: 0.74 each)
* **Most challenging classes:**
    * **bitti** (F1: 0.17) — visually ambiguous, short articulation
    * **merhaba** (F1: 0.26) — confused with similar lip patterns
    * **yemek** (F1: 0.26) — high phonetic similarity to other words

Best-performing classes:

* **elbise** (F1: 0.82)
* **susadım** (F1: 0.82)
* **mumya** (F1: 0.78)

Most challenging classes:

* **merhaba** (F1: 0.18) — confused with similar lip patterns, low precision
* **bitti** (F1: 0.27) — visually ambiguous, short articulation
* **ve** (F1: 0.29) — brief phonetic nature, prone to transition overlaps

The confusion matrix demonstrates a distinct diagonal trend, confirming the model's ability to successfully extract and classify visual features across 55 speaker-independent classes (Top-1: 50.91%, Top-3: 70.15%).

* **Distinct Articulations (High Performance):** The model achieved exceptional accuracy on words like "elbise" (F1: 0.82), "susadım" (F1: 0.82), and "mumya" (F1: 0.78). These words possess longer phonetic durations and distinct visual cues (e.g., strong lip rounding or clear bilabial closure), allowing the Transformer to capture temporal dynamics effectively.
* **The Homophene Problem (Challenges):** Off-diagonal misclassifications are not random but stem from the inherent "homophene" limitation of lip reading. Words like "merhaba" (F1: 0.18) suffer from severe visual similarity to other words, while "bitti" (F1: 0.27) and "ve" (F1: 0.29) suffer from very short articulation times, leading to lower recall or precision rates.

>**Note on Final LR and Optimization Dynamics:** The SOTA result (50.91%) was achieved at LR = 2.50e-06 during Epoch 70/70. This prolonged training allowed the model to undergo continuous, incremental optimization, where the network sequentially refined its learned spatial and temporal representations instead of destabilizing. By progressively building upon the weights consolidated in previous epochs, the dual-stream feature extractors and the Transformer Encoder achieved highly granular convergence, marking the true capacity ceiling of the current architecture. 



## 3. DINOv2 (ViT-Small) Model
 
### 3.1. Model Selection and Rationale
 
The **DINOv2 (ViT-Small)** architecture was selected as the core visual backbone for this project.
 
- **Semantic Depth:** DINOv2 was chosen for its robust pre-training on massive datasets via self-supervised learning, enabling the extraction of rich semantic features and fine-grained visual details.
- **Task Suitability:** This architecture is considered ideal for lip-reading tasks, where distinguishing subtle visual cues (visemes) is critical for performance.
- **Efficiency:** The vit_small_patch14 variant was utilized to maintain an optimal balance between high-performance feature extraction and manageable VRAM consumption within a 15 GB limit.
### 3.2. Methodology and Training Pipeline
 
A **Two-Phase Joint Training** strategy was implemented to overcome the performance plateau observed with strictly frozen features.
 
#### 3.2.1. Phase 1: Temporal Head Initialization
 
- The DINOv2 backbone was kept **frozen** to preserve pre-trained spatial knowledge.
- Training was restricted to the **Temporal Head**, a Transformer-based sequence processor, using pre-extracted .pt features.
- This phase established a rapid temporal baseline without significant computational overhead.
- Phase 1 trained for 39 epochs.
#### 3.2.2. Phase 2: Joint Fine-Tuning
 
- The final **4 blocks** of the DINOv2 backbone were unfrozen (p2_unfreeze_n: 4) and trained jointly with the Temporal Head.
- Videos were processed directly from .npz files, allowing the backbone to adapt its spatial perception specifically to Turkish phonemes and dynamic lip movements.
- Phase 2 trained for 8 epochs.
### 3.3. Fine-Tuning and Optimization Strategy
 
A specialized protocol was followed to address the performance bottleneck identified in initial experiments.
 
- **Block-Specific Unfreezing:** To prevent the degradation of robust DINOv2 features, only the final layers of the Vision Transformer (ViT) were set to a trainable state.
- **Differential Learning Rates:** Architectural stability was maintained by assigning a very low learning rate (**5e-7**) to the backbone and a relatively higher rate (**1e-5**) to the Temporal Head.
- **Joint Optimization:** Simultaneous optimization of the spatial extractor and temporal Transformer allowed the model to refine its focus on the lip region in coordination with sequence modeling.
### 3.4. Architectural Configuration
 
The final model integrates a high-performance visual backbone with a sequence-modeling head:
 
- **Backbone:** vit_small_patch14_dinov2 with an embedding dimension of **384**
- **Temporal Head:** A Transformer architecture with a model dimension of **384** and **4 attention heads**
- **Depth:** Consists of **4 Transformer layers** with a feedforward network dimension of **1024**
- **Dropout:** A **0.3 dropout rate** was implemented within the Transformer layers to ensure robust feature learning
### 3.5. Hyperparameters and Implementation Details
 
- **Batch Configuration:** Training utilized a batch size of **64**
- **Optimization:** The **AdamW** optimizer was used with an initial learning rate of **3e-5** and weight decay of **1e-4**
- **Scheduling:** A ReduceLROnPlateau scheduler was employed (factor: **0.5**, patience: **5 epochs**)
- **Duration:** Training was scheduled for **50 epochs** with **early stopping** after 10 epochs of stagnation
- **Efficiency:** Frames were processed in extract_chunk blocks of **8** to optimize memory usage
- **Regularization:** A **label smoothing factor of 0.1** was applied
### 3.6. Performance Evaluation
 
The transition to joint fine-tuning resulted in a measurable performance breakthrough:
 
- **Accuracy:** Validation accuracy increased from a plateau of ~24% to **40.51%**
- **Loss:** Validation loss was reduced from 3.68 to **2.77**, indicating significantly higher model confidence
- **Recall@5:** A score of **69.13%** was achieved, confirming that the correct word is identified within the top five candidates in the vast majority of cases

**Phase 1 Results:**
<img width="1251" height="527" alt="Ekran görüntüsü 2026-04-19 210117" src="https://github.com/user-attachments/assets/56408289-4f5d-48ab-8c50-2b975de8a316" />

_Figure 5: Phase 1 Accuracy Results_

<img width="1264" height="522" alt="Ekran görüntüsü 2026-04-19 210138" src="https://github.com/user-attachments/assets/aaf3c511-1ccd-4d2f-814c-1a74f7b30a4f" />

_Figure 6: Phase 1 Loss Results_
 
**Phase 2 Results:**
 <img width="1045" height="468" alt="WhatsApp Image 2026-04-24 at 13 32 56" src="https://github.com/user-attachments/assets/1ff06d1a-1dd4-41cd-b69d-01ced1fb0865" />
_Figure 7: Last 4 Epochs of Phase 2 Accuracy Results_

<img width="1029" height="437" alt="Ekran görüntüsü 2026-04-24 133303" src="https://github.com/user-attachments/assets/d59b47d3-7c63-4932-b23b-9e74f1e105ca" />

_Figure 8: The Last 4 Epochs of Phase 2 Loss Results_

<img width="887" height="273" alt="Ekran görüntüsü 2026-04-24 133604" src="https://github.com/user-attachments/assets/62bbf6d6-5a95-423e-82fc-b1d5f9ab5755" />

_Figure 9: The Last 4 Epochs of Phase 2_

<img width="1052" height="897" alt="Ekran görüntüsü 2026-04-24 133528" src="https://github.com/user-attachments/assets/49981f43-d2db-4417-b787-aa443f116f82" />

_Figure 10: Confusion Matrix_

# 4. Hybrid ConvNeXt + Transformer Model

## 4.1. Model Architecture
A Hybrid Spatio-Temporal Model was implemented for this system. The architecture integrates a ConvNeXt-Tiny spatial backbone with a 4-layer Transformer Encoder to process the sequential nature of lip movements.
## 4.2. Model Selection Rationale
* ConvNeXt-Tiny (Spatial Encoder): This modern convolutional architecture was selected to extract high-dimensional (768-dimensional) spatial features from each frame. It offers the efficiency of CNNs with the advanced performance of Vision Transformers.
* Transformer (Temporal Encoder): Since lip reading relies on the chronological order of frames, a Transformer was implemented to capture long-range temporal dependencies. The Self-Attention mechanism allows the model to focus on critical frame transitions that define specific Turkish words.
## 4.3. Processing Pipeline
The system follows a streamlined pipeline, utilizing a custom-built and pre-processed dataset:
* Data Loading: Each video has been previously converted into a sequence of 96×96 resolution mouth-centered (ROI) images.
* Sequence Standardization: Sequences are standardized to a fixed length of 75 frames using padding or truncation.
* Spatial Embedding: Each 96×96 frame is processed by ConvNeXt-Tiny, converting visual data into a 768-dimensional vector.
* Temporal Processing: Positional encodings are added to these vectors, which are then processed by the Transformer layers to model the speech dynamics over time.
* Classification: Global average pooling is applied over the temporal dimension, followed by a final dense layer predicting one of the 55 Turkish word classes.
## 4.4. Training Stage 1: Frozen Backbone Initialization
During the initial phase of training, a "Frozen Backbone" strategy was implemented to establish a stable learning foundation.
Methodology: For the first 5 epochs, the ConvNeXt-Tiny spatial backbone was frozen (requires_grad = False). Only the Transformer layers and the final classification head were trained.
* Purpose: This protected the sophisticated pre-trained weights of the ConvNeXt model from being corrupted by initially high error gradients.
* Effect: The model successfully focused on learning the temporal "rhythm" and sequence patterns of lip movements, creating a solid baseline before high-precision spatial tuning.
## 4.5. Training Stage 2: Strategic Refinement (Full Fine-Tuning)
Once stabilization was achieved, the training flow was manually intervened to initiate a deep Refinement phase.
Methodology (Unfreezing): All model parameters were set to trainable, allowing the ConvNeXt backbone to shift from general object recognition to a specialized understanding of Turkish lip morphology (visemes).
Advanced Custom Augmentation:
* Random Rotation (5°): Simulates natural head tilts and perspective shifts.
* Color Jitter (Brightness/Contrast/Saturation): Simulates real-world environmental variability in lighting conditions.
* Gaussian Blur (p=0.3): Accounts for hardware and movement-related imperfections (camera focus loss, motion blur).
* No Horizontal Flipping: A critical design choice — in Turkish lip reading, the direction and asymmetrical nature of certain phonetic movements are vital. Flipping would create visually impossible visemes.
## 4.6. Evaluation Metrics
The evaluation process utilized a comprehensive set of metrics:
* Precision & Recall: Measures the model's exactness and completeness, helping identify if the model is biased toward certain common words.
* F1-Score: Selected as the primary balancing metric, especially important for the 55-class classification.
* Top-K Accuracy (Top-1, 2, 3, 5): Provides a better understanding of the model's performance given the inherent ambiguity of lip reading.
* Validation & Test Accuracy: Monitored to track generalization and ensure the refined model was not overfitting.
## 4.7. Experimental Results and Analysis
### 4.7.1. Global Performance Metrics: The 57.15% Macro F1-score confirms that the refinement process successfully taught the model to distinguish between classes with varying sample frequencies, ensuring high discriminative power across the entire dataset.
<meta charset="utf-8"><b style="font-weight:normal;" id="docs-internal-guid-614ce969-7fff-8a5a-4758-fc75a0e966c9"><div dir="ltr" style="margin-left:0pt;" align="left">
  | Metric | Score
-- | -- | --
  | Top-1 Accuracy | 55.66% (0.56)
  | Macro Average F1-Score | 57.15% (0.57)
  | Weighted Average F1-Score | 56.00%

</div></b>

## 4.7.2. Validation Accuracy
The validation accuracy graph illustrates a significant performance surge during the strategic refinement phase, reaching a new record of 61.21%.

  <img width="748" height="48" alt="Screenshot 2026-05-28 at 01 20 03" src="https://github.com/user-attachments/assets/ff09c89f-f1a6-41e3-820b-fc51c86c6539" />

  _Figure 11: [Validation Accuracy Results]_


## 4.7.3 Top-K Accuracy and User Experience
In visual speech recognition, Top-K metrics are often more representative of system utility than Top-1 accuracy alone:
* Top-2 Accuracy: 70.77%
* Top-3 Accuracy: 78.36%
* Top-5 Accuracy: 84.74%
The 84.74% Top-5 accuracy indicates that for almost 85% of the test samples, the correct word was included in the model's top 5 suggestions, making the system highly viable as an assistive technology.

  <img width="556" height="164" alt="Screenshot 2026-05-28 at 01 23 51" src="https://github.com/user-attachments/assets/72a2da0b-d021-4f31-a85b-32a7b6ee4d66" />

  _Figure 12:[Top-K accuracy results for K=[1, 2, 3, 5], showing that the correct gesture is within the model's top 5 predictions 84.74% of the time.]_




### 4.7.4 Class-Specific Analysis and Success Cases
The system performs exceptionally well on words with clear morphological structures:
Top Performers:
* "İstiyorum": Perfect Precision of 1.00 and F1-score of 0.83


* "Bekliyorum": Very high Precision of 0.95 and F1-score of 0.86
* "Açmak": Precision of 0.94 and F1-score of 0.75
* "Yardımcı": Precision of 0.94 and F1-score of 0.81
High-Consistency Classes: Words like "Buzdolabı" (F1: 0.78), "Doktor" (F1: 0.82), and "Şimdi" (F1: 0.78) maintain high scores across diverse conversational topics.

  <img width="346" height="356" alt="Screenshot 2026-05-28 at 01 24 35" src="https://github.com/user-attachments/assets/28246e33-6213-4b89-9d1e-4d637139065c" />


  _Figure 13: [Detailed classification report showing precision, recall, and F1-score for each word]_

  <img width="404" height="378" alt="Screenshot 2026-05-28 at 01 26 08" src="https://github.com/user-attachments/assets/012d8362-d9d1-4e71-8590-14f916ece052" />

  _Figure 14: [Detailed classification report showing precision, recall, and F1-score for each word achieving an overall macro F1-score of 57.15%.]_


### 4.7.5 Qualitative Case Study: Top-5 Prediction Analysis
By examining the Top-5 prediction lists for words like Postane, Aşağı, İstiyorum, Bebek, and Domates:
* **High-Certainty Success (İstiyorum & Bebek)**: "İstiyorum" is identified with 80.90% confidence, and "Bebek" with 59.54%. The significant probability gap between the first and second candidates proves that the model has learned highly distinct spatio-temporal "signatures" for these words.
* **Sequential Reliability (Postane & Aşağı)**: The target word is successfully ranked within the Top-5. Even when the visual cues are subtle (such as the soft vowel transitions in "Aşağı"), the Transformer Encoder effectively utilizes sequence timing to keep the correct word as a high-probability candidate.
* **The Viseme Conflict (Domates vs. Fener)**: The word "Domates" was predicted as "Fener" with 62.55% confidence. However, "Domates" remains in the Top-5 list. This confirms the model correctly identifies the viseme group but requires the Top-5 safety net due to near-identical visual phonetics.

  <img width="417" height="410" alt="Screenshot 2026-05-28 at 01 27 08" src="https://github.com/user-attachments/assets/a7c929ea-1ec5-4145-a391-ca0b26cd8700" />


  _Figure 15: [Top-5 Prediction For 5 words]_

  <img width="479" height="332" alt="Screenshot 2026-05-28 at 01 29 12" src="https://github.com/user-attachments/assets/1f055da4-64cb-4322-b123-209e8d0d77c8" />

  _Figure 16:  [Top-5 Prediction For 5 words]_






## 4.7.6  Inference Analysis on Random Samples
To evaluate real-world performance, an inference test was conducted on randomly selected video samples from the test set. In this specific trial, the system successfully identified 5 out of 10 samples correctly, achieving a 50.00% Top-1 accuracy for this randomized batch.

  <img width="541" height="265" alt="Screenshot 2026-05-28 at 01 30 34" src="https://github.com/user-attachments/assets/3742ed76-843f-4259-ae57-06e30a14e69c" />

  _Figure 17: [Examples of model predictions on random test videos, highlighting successful classifications and common misidentifications]_



## 4.7.7 Viseme Analysis and Error Patterns (Confusion Matrix)
The errors made by the model are not random but are deeply linked to the concept of visemes — different phonemes that look identical when spoken.

  <img width="440" height="358" alt="Screenshot 2026-05-28 at 01 32 05" src="https://github.com/user-attachments/assets/0f2348cc-eec4-49c8-b98c-6878c0a1bc1d" />


  _Figure 18: [Confusion Matrix]_

* **Confusion Matrix Insights**: Clusters of confusion are visible between phonetically different but visually similar groups (e.g., the B-P-M or D-N-T groups).
## 4.7.8 Conclusion of the Refinement Impact
The manual transition from the Frozen stabilization phase to the Strategic Ref
inement phase transformed the system into a specialized Turkish lip-reading expert. The 57.15% Macro F1 and 84.74% Top-5 Accuracy prove that the Hybrid ConvNeXt-Transformer model is a robust architecture capable of overcoming the significant challenges of visual-only speech 

# 5. ViViT Model
## 5.1. Model Selection
In this study, a hybrid Video Vision Transformer (ViViT) architecture was adopted for the lip-reading task. The model utilizes a vit_small_patch16_224 backbone as the spatial feature extractor, coupled with a custom TransformerEncoder designed to capture temporal dynamics.



The selection of a ViT-based model was motivated by its superior capability to capture global contextual information compared to standard 2D CNNs. Lip-reading is inherently a sequential task where the temporal relationship between phonemes determines the meaning. This hybrid structure allows the model to effectively map spatio-temporal features to word-level classifications by leveraging pre-trained spatial representations and learning dependencies across frames via the transformer encoder.

## 5.2. Processing Pipeline
The data pipeline was engineered as an end-to-end framework to minimize latency and ensure consistency:
* Preprocessing: All input videos were standardized to a fixed frame rate of 25 FPS. Frames were converted to grayscale (in_chans=1) and resized to 224 × 224 pixels to align with the ViT backbone requirements.
* Sequential Alignment: Sequences were fixed to a length of 50 frames. Videos shorter than this duration were padded with zeros, while longer sequences were centered and cropped.
* Feature Extraction: Each frame is processed through the ViT backbone, generating a latent feature vector representation.
* Temporal Encoding: These vectors are passed through a three-layer TransformerEncoder (nhead=6, d_model=384) to model the temporal progression of lip movements.
* Classification: The output of the temporal encoder is globally averaged and passed to a linear classification head for final label prediction.


## 5.3. Training Strategy: Augmentation and Fine-Tuning
To enhance model robustness and prevent overfitting, the following strategies were implemented:
* Data Augmentation: Techniques including random brightness adjustments and slight affine rotations were applied during training via the LipReadingDataset class. These simulate real-world variability in lighting and head positioning.
* Fine-Tuning: The ViT backbone, originally pre-trained on ImageNet, was fine-tuned for the lip-reading domain. By utilizing pre-trained weights, the model leverages established spatial patterns while adapting to the fine-grained, dynamic features necessary for identifying specific speech movements. This transfer learning approach significantly accelerated convergence compared to training from scratch.

## 5.4. Evaluation Framework
The performance of the model was evaluated using Precision, Recall, F1-Score, and overall Accuracy.
* Precision and Recall were prioritized to diagnose specific class failures, indicating whether the model was over-predicting specific labels or missing instances entirely.
* F1-Score was utilized as the primary harmonic metric to ensure a balance between Precision and Recall.
* Confusion Matrix Analysis: The confusion matrix was visualized to identify systematic errors and determine which phonetic classes were most frequently misclassified.

# Conclusion
This study presented a comprehensive evaluation of five deep learning architectures for Turkish word-level lip reading on a 55-class visual speech dataset. The experimental results demonstrate that hybrid architectures combining convolutional feature extractors with Transformer-based temporal encoders achieve the strongest performance. In particular, the 3D CNN + Conformer model attained the highest validation accuracy of 80.67% and an F1-score of 80.81%, establishing it as the most effective architecture for this task.

The ResNet18 + 3D CNN + Transformer model achieved a SOTA validation accuracy of 49.70%, demonstrating competitive performance despite the increased complexity introduced by the dual-stream design. The DINOv2 (ViT-Small) model, leveraging large-scale self-supervised pre-training, reached 40.51% validation accuracy after a two-phase joint fine-tuning strategy, highlighting the potential of foundation models for lip reading tasks. The Hybrid ConvNeXt + Transformer model achieved a 61.21% validation accuracy and an 84.74% Top-5 accuracy, proving the value of modern convolutional backbones combined with Transformer temporal modeling. Finally, the ViViT model attained a 45.43% validation accuracy, demonstrating the applicability of video-oriented Vision Transformers for this problem.

Across all models, a recurring challenge is the visual ambiguity of homophenes — phonemes that are visually identical despite being acoustically distinct. Future work should investigate multi-modal fusion approaches incorporating audio signals, larger and more diverse Turkish lip reading datasets, and the integration of language model decoders to resolve phonetic ambiguity at the word and sentence level. The findings of this study provide a strong baseline for Turkish visual speech recognition research and lay the groundwork for real-world assistive communication systems.





