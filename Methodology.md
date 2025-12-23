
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

# 5. Spatio-Temporal Feature Extraction with 3D CNN
## 5.1 Motivation for Using 3D CNN in Lip Reading
The fundamental challenge in visual speech recognition (lip reading) problems is that the changes occurring in the lip region during speech contain not only spatial but also temporal information. Analyses based on individual images can represent the instantaneous state of the lip shape, but they cannot sufficiently model the movement continuity that is a distinctive component of speech. Therefore, there has been an increasing trend in the literature towards methods that can capture short-term movement dynamics.
In this context, 3-dimensional convolutional neural networks (3D CNNs) are widely preferred in lip reading systems because they can handle spatial and temporal dimensions simultaneously. Previous studies have reported that 3D CNN-based structures offer stronger representations than 2D CNN-based models in learning the relationships between consecutive video frames.[5][6]
## 5.2 Spatio-Temporal Feature Learning with 3D Convolutions
3D CNNs apply the convolution operation not only across the height and width of the image but also along the time axis. This enables the model to directly learn short-term motion patterns such as opening, closing, rounding, and direction changes in lip movements. It is known that such spatio-temporal representations play a critical role in revealing differences at the viseme level.
Studies in the literature show that 3D convolutional layers can effectively encode the flow of motion occurring within short time windows, and that these features form a powerful input for subsequent sequential models.[7]
## 5.3 Input Structure and Temporal Window Design
In the proposed system, the 3D CNN module takes video clips consisting of sequential frames of fixed length as input. Each clip consists of images belonging to the lip region detected in the preprocessing stage. The input data is represented in a multidimensional tensor structure containing time, height, width, and channel dimensions.
The temporal window length is determined to cover a meaningful portion of lip movements without creating unnecessary computational load. This approach aims to capture short-term speech dynamics while preserving the model's generalizability.

# 6. Temporal Modeling with LSTM
Lip reading is inherently a sequence modeling problem, as individual video frames do not provide sufficient information to infer speech content. The semantic meaning of an utterance emerges from the temporal evolution of lip movements, including opening–closing patterns, articulation speed, and co-articulation effects between adjacent phonemes. Consequently, static frame-based models are insufficient for capturing the dynamics required for accurate visual speech recognition.

To model these temporal dependencies, the spatio-temporal features extracted by the 3D CNN are fed into Long Short-Term Memory (LSTM) layers. LSTMs are specifically designed to handle sequential data and are capable of retaining relevant historical information over long time spans through gated memory mechanisms. This property makes them particularly suitable for lip reading tasks, where visual cues must be interpreted in a broader temporal context.
## 6.1 Temporal Modeling of Lip Movements
In the Turkish language, phoneme-to-viseme mappings frequently result in visually similar lip configurations for acoustically different sounds. This phenomenon introduces significant visual ambiguity when relying solely on instantaneous spatial features. For example, several consonant and vowel combinations produce nearly indistinguishable lip shapes in isolation, making frame-level classification unreliable.

LSTM networks address this challenge by modeling motion patterns and temporal transitions rather than isolated visual states. By maintaining a memory of past frames through input, forget, and output gates, the LSTM learns how lip shapes evolve over time and how specific motion trajectories correspond to linguistic units in Turkish.

The sequential feature vectors produced by the 3D CNN are provided as input to the LSTM, where each time step represents a compact spatio-temporal description of the lip region. Through this process, the LSTM captures:

* temporal dependencies between consecutive articulatory movements,

* co-articulation effects across phonemes,

* long-range contextual information necessary for disambiguating visually similar visemes.


As a result, the model can distinguish between utterances that are visually ambiguous at the frame level but separable when temporal context is considered.

## 6.2 Handling Variable-Length Sequences
In natural speech, utterance duration varies significantly due to differences in speaking rate, word length, sentence complexity, and individual articulation styles. This variability is particularly pronounced in Turkish because of its agglutinative structure, which allows long words to be formed by attaching multiple suffixes to a root.

To accommodate this variability, the proposed system supports variable-length input sequences. Video sequences are either padded to a predefined maximum length or processed using masking mechanisms that prevent padded time steps from contributing to the learning process. This ensures that:
* the model does not learn from artificial or non-informative frames,

* temporal dependencies are learned only from valid visual information,

* the system remains robust to real-world variations in speech duration.

This design choice enhances generalization and allows the model to operate effectively on unconstrained video data. [8]

# 7. Hybrid 3D CNN–LSTM Architecture
The proposed system employs a hybrid 3D CNN–LSTM architecture that integrates spatial, short-term temporal, and long-term temporal modeling within a single unified framework. 
This architecture is specifically designed to address the complex spatio-temporal nature of visual speech signals.
## 7.1 CNN–LSTM Integration
The 3D CNN component functions as a spatio-temporal feature extractor, applying three-dimensional convolutional filters across spatial dimensions and short temporal windows. This enables the network to capture fine-grained visual details such as lip contours, mouth opening patterns, and local motion dynamics between adjacent frames.

The output of the 3D CNN is a sequence of high-level feature representations that preserve temporal ordering. These features are reshaped and passed to the LSTM layers, which model long-range temporal dependencies across the entire utterance.
This clear separation of roles allows:

* CNNs to focus on extracting robust local visual and motion features,

* LSTMs to focus on modeling the global temporal structure of speech and capturing contextual dependencies across time.

By decoupling local feature extraction from long-term sequence modeling, the architecture achieves both representational richness and temporal coherence.
## 7.2 End-to-End Learning Framework
The entire hybrid architecture is trained jointly in an end-to-end learning framework, from raw video input to final prediction. This approach eliminates the need for hand-crafted features and allows the network to automatically learn representations that are optimally suited for Turkish lip reading.

End-to-end training enables:

* adaptation to language-specific articulation patterns,

* joint optimization of spatial and temporal components,

* improved robustness to speaker and environmental variability.

Previous studies have demonstrated that hybrid architectures combining CNNs and recurrent networks outperform standalone CNN-only or RNN-only models, particularly in sentence-level visual speech recognition tasks. Building on these findings, the proposed 3D CNN–LSTM architecture provides a powerful and flexible solution for modeling the complex visual speech dynamics of the Turkish language.

# 8. Output Design, Loss Function and Optimization

## 8.1 Output Design
The model's output layer is designed to predict characters letter by letter rather than words as a whole. Since Turkish is an agglutinative language, a word can take many different suffixes (e.g., “gel,” “geliyorum,” “geleceklermiş”). Character-based modeling ensures that the system can correctly predict even word derivatives it has never seen in the training set by combining letters.

To handle mismatches between number of frames and the length of the text, a Connectionist Temporal Classification (CTC) algorithm will be used. CTC is an algorithm used to train deep neural networks in sequential data problems such as speech or handwriting recognition, where there is no clear alignment data between input and output. Additionally, CTC plays an important role in gap management, by converting raw predictions into meaningful sentences by managing the gaps between lip movements and transitions between letters.[9]

## 8.2 Loss Function
The biggest challenge in lip reading is that it is impossible to know, on a millisecond basis, which lip movement corresponds to which letter. CTC Loss is used to overcome this problem.

CTC Loss function does not require a predefined time alignment between the images in the video and the text labels. It automatically tolerates changes in speech rate whether it is  fast or slow, enabling the model to learn end-to-end. Unlike standard cross-entropy, CTC Loss enables end-to-end training of the model without requiring pre-aligned data. By calculating the probability of all possible sequences that can be derived from the visual input, it makes the model resilient to variations in speech rate and pause durations commonly seen in “real-world” YouTube videos. 

## 8.3 Optimization and Learning Rate Strategy
To minimize errors and achieve the highest accuracy during the model's training process, the Adam (Adaptive Moment Estimation) optimization algorithm was chosen. The Adam algorithm utilizes both RMSprop and Momentum techniques to individually and automatically optimize learning rates for each parameter throughout model training.[10] Its efficient use of memory and compatibility with complex models on large datasets provide a significant advantage, especially when processing noisy data from natural environments such as YouTube. This allows the model to undergo a more balanced and faster learning process on a large and diverse data pool.

To make this process smarter, the ReduceLROnPlateau strategy has been integrated in addition to the Adam algorithm. Since lip reading data is quite complex, the model can sometimes reach a “plateau” stage where learning stalls. This strategy continuously monitors the model's error rate (validation loss) and automatically reduces the learning rate when performance improvement stalls for a certain period. [11] This reduction in speed allows the model to work more meticulously by taking smaller steps. Thus, the model learns to distinguish micro-differences between very similar lip movements more accurately, escaping local minima traps and achieving the highest success rate.

# 9. Training and Inference Strategy
## 9.1 Training Strategy and Dataset Integration
The training process progresses in stages to enable the model to acquire both general and language-specific skills:

* **Stepwise Pre-training & Fine-tuning:** In the first stage, the model is trained on large-scale English datasets such as the GRID Corpus and LRW to learn general lip morphology and temporal movement patterns. After acquiring this general skill, it undergoes a fine-tuning process using a Turkish dataset collected from YouTube and automatically labeled with Whisper. This strategy allows the model to quickly adapt to the phonetic structure and agglutinative language features specific to Turkish.

* **Data Standardization (Batching & Padding):** Since videos obtained from the YouTube platform vary in length, the “Frame Alignment & Padding” step is applied. This process ensures efficient model training by bringing all visual data into a uniform structure of the same length.

* **Robustness and Generalization (Data Augmentation):** Various interventions are made to the images during training to increase the model's robustness against different camera angles, lighting changes, and speaker diversity in real-world conditions. This aims to ensure that the model performs well not only under specific conditions but also against all variations in natural environments.

* **Performance Monitoring (Validation):** To prevent the risk of overfitting during the training process, the model's success is monitored using a validation set at the end of each epoch (training step). This monitoring ensures that the model does not memorize data and that the learning process progresses healthily.

## 9.2 Inference Path and Real-Time Operation
The system has a workflow capable of processing both uploaded videos and real-time images from the camera:

* **Visual Preprocessing:** Face detection is performed on each frame, and only the lip region (ROI) is cropped to remove noise.
* **Feature Extraction:** 3D CNN converts spatial and temporal changes in lip movements into numerical data.
* **Sequence Processing:** LSTM/GRU layers analyze this data to resolve long-term connections between movements.
* **Final Output:** The CTC decoder combines the highest probability character sequence to display the real-time text result to the user.


# 10. Implementation and Evaluation Setup
## 10.1 Planned Implementation Environment
This lip reading system to be developed as part of this final project is planned to be implemented using the Python programming language. For the implementation of the deep learning-based model architecture, it is anticipated that a modern deep learning framework (e.g., TensorFlow or PyTorch) widely preferred in the literature will be utilized. Such frameworks provide the modular and flexible development environment required for 3D convolutional neural networks and recurrent neural network-based structures.
Considering the high computational cost of video-based inputs, the use of GPU-supported hardware is planned during the model training process. This approach is consistent with the practices followed in similar visual speech recognition studies in the literature and aims to keep the model training time at reasonable levels.[5]
## 10.2 Planned Experimental Setup
In order to objectively evaluate model performance, the dataset to be used will be divided into training, validation, and test subsets. This data splitting strategy is a widely used approach in the literature to measure the model's generalization ability.
During the experimental setup phase, it is intended to ensure that speaker-specific visual features do not affect the evaluation results by avoiding the inclusion of samples from the same speaker in different data subsets. It is anticipated that the batch size and number of epochs to be used in the training process will be determined based on the performance on the validation set. Furthermore, regularization strategies such as early stopping are planned to be applied to prevent overfitting.[7]
## 10.3 Planned Evaluation Metrics
In evaluating the performance of the system to be developed, it is planned to use quantitative metrics commonly used in the field of visual speech recognition. The accuracy metric will be considered as the primary performance indicator. However, considering that relying solely on the accuracy value may be insufficient, it is also aimed to include error-based metrics in the evaluation.
In this context, it is planned to use the Word Error Rate (WER) and Character Error Rate (CER) metrics. Particularly due to the agglutinative structure of the Turkish language, it is anticipated that evaluations performed at the character level will reflect model performance in a more detailed manner. These metrics are frequently preferred in the literature for evaluating speech and visual speech recognition systems.



# References
[1] C. Sheng et al., “Deep Learning for Visual Speech Analysis: A Survey,” arXiv e-prints, 2024, Art. no. arXiv:2205.10839v2. 

[2] S. Petridis, Y. Wang, Z. Li, M. Pantic End-to-End Audiovisual Fusion with LSTMs The 14th International Conference on Auditory-Visual Speech Processing. International Speech Communication Association (2018), pp. 36-40 Google Scholar 

[3] A. Kurniawan, S. Suyanto, Syllable-Based Indonesian Lip Reading Model, in: 2020 8th Int Conf Inf Commun Technol ICoICT 2020, 2020. https://doi.org/10.1109/ICOICT49345.2020.9166217. 

[4] Y. Ma and X. Sun, “Spatiotemporal Feature Enhancement for Lip-Reading: A Survey,” Appl. Sci., vol. 15, no. 8, art. no. 4142, Apr. 2025, doi: 10.3390/app15084142.

[5] Y. M. Assael, B. Shillingford, S. Whiteson, and N. de Freitas,
“LipNet: End-to-End Sentence-Level Lipreading,” arXiv preprint, arXiv:1611.01599, 2016.

[6] J. S. Chung, A. Senior, O. Vinyals, and A. Zisserman,
“Lip Reading Sentences in the Wild,” Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 3444–3453, 2017.

[7] T. Stafylakis and G. Tzimiropoulos,
“Combining Residual Networks with LSTMs for Lipreading,” Proc. Interspeech 2017, pp. (paper), 2017.

[8] T. Stafylakis and G. Tzimiropoulos, “Combining Residual Networks with LSTMs for Lipreading,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2017

[9]GeeksforGeeks, “Connectionist Temporal Classification,” GeeksforGeeks, 23 Temmuz 2025. [Online]. Available: https://www.geeksforgeeks.org/nlp/connectionist-temporal-classification/. [Accessed: Dec. 21, 2025].

[10]GeeksforGeeks, “What is Adam Optimizer?,” GeeksforGeeks, 04 Ekim 2025. [Online]. Available: https://www.geeksforgeeks.org/deep-learning/adam-optimizer/. [Accessed: Dec. 21, 2025].

[11]GeeksforGeeks, “Adjusting Learning Rate of a Neural Network in PyTorch,” GeeksforGeeks, 22 Ocak 2021. [Online]. Available: https://www.geeksforgeeks.org/deep-learning/adjusting-learning-rate-of-a-neural-network-in-pytorch/. [Accessed: Dec. 21, 2025].

