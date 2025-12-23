
# 1. System Overview and Problem Definition 
## 1.1. System Overview
![3D CNN + LSTM](https://github.com/user-attachments/assets/101a3127-65e0-4254-8723-3a672d8a9d59)

## 1.2. Problem Definition 
* Limited Turkish datasets compared to global standards. 
* Characteristics of Turkish Language, including viseme ambiguity, vowel harmony, rich in suffixes, regional dialects, and verb abbreviations.  
* The inability of standard 2D models to capture the motion of speech. The system addresses these challenges by integrating preprocessing, feature extraction, sequence modeling, and a Turkish language model to resolve vowel ambiguity and provide contextual constraints.  


# 2. Model Selection and Architectural Motivation 
The primary architecture of the system is a hybrid 3D Convolutional Neural Network (3D CNN) + Long Short-Term Memory (LSTM) architecture.  
## 2.1. Justification of 3D CNN + LSTM  
While 2D CNNs are efficient for static images, they process frames in isolation. 3D CNNs can process both the temporal and spatial dimensions. Therefore, they can capture dynamic patterns of visual speech.  

## 2.2. Alternative Architectures 
* Restricted Boltzmann Machines (RBM) + Bidirectional Long Short-Term Memory (Bi-LSTM) 
* 3D CNN + Bidirectional Gated Recurrent Unit (Bi-GRU) 

|Feature|RBM + Bi-LSTM| 3D CNN + BiGRU|
|---|---|---|
|Front-End| RBM | 3D CNN |
|Back-End| Bidirectional LSTM | Bidirectional GRU|
|Feature Focus| Deep bottleneck visual representations | Spatiotemporal patterns |
|Main Advantage| Efficient end-to-end training from raw pixels | Captures short-term temporal dynamics in the front-end |
|Complexity | High (Deep LSTMs can be parameter-heavy) | Moderate (GRUs are more efficient than LSTMs) |
|Reported Accuracy| 91.8% (Sentence level on AVIC/OuluVS2) [2] | 80% (Word level on Indonesian dataset) [3] |

## 2.3. Conclusion
While both are compatible, the 3D CNN + Bi-GRU is significantly strong for viseme ambiguity problem in Turkish because the 3D CNN explicitly models the movement required to distinguish it. On the other hand, RBM + Bi-LSTM and Bi-LSTM architectures are superior for handling the rich morphology (long suffix chains) because LSTMs generally have a slightly more robust memory capacity for very long sequences. [4] 

# 3. Data Representation and Input Design
In this study, lip reading problems were addressed using video data obtained during speech.
Since lip movements contain both spatial and temporal information, the input data was
prepared to include both dimesions.

## 3.1 Video Format
Video-based data was used as model input. Each video consists of short clips showing the
face from the front during speech. The videos were processed by normalizing them to a fixed
frame rate (25 or 30 FPS). This frame rate was chosen as it is sufficient to capture rapid lip
movements while avoiding redundant temporal information. This reduced inconsistencies in
the time axis and enabled the model to learn movements between consecutive frames more
accurately.

Each video has been treated as a sequence of consecutive frames and represented in color
(RGB) or grayscale format. Grayscale format has generally been preferred to reduce
computational cost and focus on the lip region.

## 3.2 Temporal Window
During speech, meaningful lip movements at the word or phoneme level occur within a
specific time interval. Therefore, each video was presented to the model using a fixed-length
time window.
* Longer videos were cropped to a specific maximum number of frames,
* Shorter videos were padded with zero padding to achieve a fixed length.

This approach enables mini-batch-based training while allowing the LSTM layer to learn
variable-length sequences through masking or padding.

## 3.3 Input Tensor Structure
After the preprocessing steps, the model input is defined as a multidimensional tensor.
During training, the input tensor is extended with a batch dimension, resulting in a shape of
(B, T, H, W, C). The general structure of the input tensor is as follows:
* T: Time dimension (number of frames),
* H: Image height,
* W: Image width,
* C: Number of channels (1: grayscale, 3: RGB).

This architecture enables 3D CNN layers to learn both spatial and temporal features
simultaneously. The resulting feature maps are then passed to LSTM layers for
temporal modeling.

# 4. Preprocessing Pipeline
Raw video data can negatively impact the learning process when fed directly into the model
due to noise, background complexity, and variability in face position. Therefore, a multi-stage
preprocessing pipeline has been designed to improve model performance.

## 4.1 Face and Lip Detection
In the first stage, face detection was performed on each video frame. A deep learning-based
face detector was preferred due to its robustness to variations in pose and illumination.
Specifically, MTCNN was used to reliably detect face regions across consecutive frames.

Following face detection, the lip region within the face was identified using landmark-based
methods. Landmark-based detection provides consistent lip localization across frames,
which is critical for maintaining temporal coherence. The region directly related to speech
was identified by referencing the corners of the lips and the upper and lower lip points.

## 4.2 ROI (Region of Interest) Extraction
Using the detected lip coordinates, the lip region was cropped as the ROI for each frame.
This process ensured that:
* Background and areas of the face unrelated to speech were eliminated,
* The model focused solely on lip movements.

All ROI images were resized to a fixed resolution (e.g., 64×64 or 112×112) to standardize the
input dimensions. Maintaining a consistent ROI across frames helps the model focus on
motion patterns rather than positional changes. These resolutions were selected to preserve
sufficient lip detail while keeping computational cost manageable.

## 4.3 Normalization and Data Augmentation
Cropped lip images have been normalized in terms of pixel values. Typically, pixel values
have been scaled to the range [0,1] or mean–standard deviation normalization has been
applied. This step ensures a faster and more stable training process by increasing gradient
stability.

Data augmentation techniques have been applied to increase the model's generalization
ability and reduce overfitting. The augmentation methods used include:
* Small angular rotations,
* Random brightness and contrast changes,
* Slight scaling and horizontal shifts.

Data augmentation processes were limited so as not to distort the natural structure of lip
movements.

# References
[1] C. Sheng et al., “Deep Learning for Visual Speech Analysis: A Survey,” arXiv e-prints, 2024, Art. no. arXiv:2205.10839v2. 

[2] S. Petridis, Y. Wang, Z. Li, M. Pantic End-to-End Audiovisual Fusion with LSTMs The 14th International Conference on Auditory-Visual Speech Processing. International Speech Communication Association (2018), pp. 36-40 Google Scholar 

[3] A. Kurniawan, S. Suyanto, Syllable-Based Indonesian Lip Reading Model, in: 2020 8th Int Conf Inf Commun Technol ICoICT 2020, 2020. https://doi.org/10.1109/ICOICT49345.2020.9166217. 

[4] Y. Ma and X. Sun, “Spatiotemporal Feature Enhancement for Lip-Reading: A Survey,” Appl. Sci., vol. 15, no. 8, art. no. 4142, Apr. 2025, doi: 10.3390/app15084142.
