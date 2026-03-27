# CENG 408 METHODOLOGY 
# 1. System Overview and Problem Definition  
## 1.1. System Overview
![IMG_5062](https://github.com/user-attachments/assets/cba27e8a-e92f-4a55-838c-d546b1f7143f)
## 1.2. Problem Definition  
* Limited Turkish datasets compared to global standards. 
* Characteristics of Turkish Language, including viseme ambiguity, vowel harmony, rich in 
suffixes, regional dialects, and verb abbreviations.  
* The inability of standard 2D models to capture the motion of speech. The system 
addresses these challenges by integrating preprocessing, feature extraction, sequence 
modeling, and a Turkish language model to resolve vowel ambiguity and provide contextual 
constraints.  
# 2. Model Selection and Architectural Motivation  
The system is currently undergoing a comparative evaluation between traditional recurrent 
architectures and modern attention-based models to determine the most effective approach 
for Turkish visual speech recognition. 
## 2.1. Justification of Transformer Architecture 
The primary focus of our current development is the Transformer architecture. While 3D 
CNNs and LSTMs have been the historical standard for spatiotemporal tasks, Transformers 
offer critical advantages:
* **Self-Attention Mechanism:** Unlike LSTMs, which process frames sequentially and 
often struggle with long-term dependencies, Transformers use self-attention to weigh 
the importance of every frame simultaneously across the entire video sequence. 
* **Parallel Processing:** Transformers allow for the parallelization of sequence data, 
significantly increasing training efficiency compared to the step-by-step nature of 
RNNs. 
* **Global Context:** Transformers provide a global receptive field, which is essential for 
resolving the ambiguity of similar-looking Turkish visemes by analyzing the entire 
word structure at once. 
## 2.2. Alternative Architectures  
In addition to the Transformer-based approach, we are concurrently testing several hybrid 
architectures to establish a performance benchmark: 
* **3D CNN + Long Short-Term Memory (LSTM):** This model is evaluated for its ability 
to extract spatiotemporal features while handling sequential dependencies through 
recurrent layers. 
* **3D CNN + Bidirectional Gated Recurrent Unit (Bi-GRU):** A computationally 
efficient alternative used to observe if a reduced parameter count improves 
generalization on Turkish-specific phonetic structures.


|**Feature**|**3D CNN + LSTM**|**3D CNN + Bi-GRU**|**Transformer (Ongoing)**|
|---|--- |---| ---|
|Front-End|3D CNN|3D CNN|Visual Frontend / Patch Embedding|
|Back-End| LSTM| Bidirectional GRU| Transformer Encoder|
|Learning Approach| Sequential (Recurrent)| Sequential (Recurrent)|Parallel (Self-Attention) |
|Experimental Status |Under Testing |Under Testing |Primary Focus / Active Development |

## 2.3. Dual-Dataset Integration and Comparative Testing 
Our experimental methodology utilizes two distinct datasets to ensure both high accuracy 
and real-world robustness: 
* **Proprietary Controlled Dataset:** We are utilizing a specialized dataset consisting of 
approximately 150 unique participants performing a vocabulary of 55 specific Turkish 
words. This controlled environment allows us to isolate and address the 
morphological challenges of Turkish, such as complex suffix chains and vowel 
harmony. 
* **Web-Sourced Dataset:** In parallel, the models are being tested on a secondary 
dataset harvested from YouTube (YT) videos. This dataset provides a diverse range 
of speakers, lighting conditions, and camera angles, serving as a stress test for the 
models' robustness in unpredictable, real-world scenarios. 
## 2.4. Conclusion of Architectural Strategy 
Our methodology is rooted in a continuous comparative analysis. By training both 
Transformer and recurrent models on these two separate datasets, we aim to empirically 
determine which architecture provides the best balance of accuracy, inference speed, and 
robustness. The final selection will be based on performance metrics obtained from both the 
controlled 55-word dataset and the diverse YT-sourced data. 

# 3. Data Representation and Input Design
In this study, lip reading problems were addressed using video data obtained during speech. Since lip movements contain both spatial and temporal information, the input data was prepared to include both dimensions.
## 3.1 Video Format
Video-based data was used as model input. Each video consists of short clips showing the face from the front during speech. The videos were processed by normalizing them to a fixed frame rate (25 or 30 FPS). This frame rate was chosen as it is sufficient to capture rapid lip movements while avoiding redundant temporal information. This reduced inconsistencies in the time axis and enabled the model to learn movements between consecutive frames more accurately.
Each video has been treated as a sequence of consecutive frames and represented in color (RGB) or grayscale format. Grayscale format has generally been preferred to reduce computational cost and focus on the lip region.
## 3.2. Temporal Window and Sequence Alignment
In visual speech recognition, meaningful lip movements occur within a specific time interval. For our word-level classification task involving 55 specific Turkish words, maintaining a consistent temporal structure is vital for the Transformer's attention mechanism:
* **Fixed-Length Sequences**:Every video segment is normalized to a fixed number of frames. Longer recordings from both our proprietary dataset and YT-sourced data are cropped at a maximum frame threshold.
* **Padding and Masking**: Shorter sequences are padded with zero-padding to reach the required length. Unlike recurrent models, our Transformer-based approach utilizes padding masks to ensure that the self-attention mechanism ignores these padded time steps during training and inference.
* **Temporal Consistency**: This fixed-length approach allows for efficient mini-batch processing while ensuring the model learns the specific duration and transition patterns of the 55 target words.
## 3.3. Input Tensor Structure and Positional Encoding
Following the preprocessing and feature extraction stages, the input is represented as a multidimensional tensor. The input tensor is organized with a batch dimension, resulting in a shape of (B, T, H, W, C);
* **B**: Batch size,
* **T**: Time dimension (number of frames per word),
* **H & W**: Height and Width of the cropped lip region,
* **C**: Number of channels (3 for RGB, providing rich visual features).

In our current methodology, this tensor is processed through a visual frontend to extract spatiotemporal features. These features are then augmented with Positional Encodings before being fed into the Transformer Encoder. This is a critical step because, unlike LSTMs, Transformers process all frames in parallel; positional encodings provide the model with the necessary information regarding the chronological order of the lip movements. The final output is then mapped to one of the 55 word-level classes via a Softmax layer.



# 4. Preprocessing Pipeline
To prevent noise, background complexity, and variability in facial positions from hindering the learning process, a multi-stage preprocessing pipeline has been designed for both YouTube-sourced data and our proprietary dataset of approximately 150 participants. This pipeline normalizes diverse lighting and camera angles from the YouTube videos while ensuring a standardized scale for our 55-word vocabulary recordings. Crucially, these datasets are not merged; they are maintained as distinct test environments to separately evaluate the model's performance in both controlled laboratory conditions and unpredictable real-world scenarios. By transforming these heterogeneous sources into a unified format, the system enables the Transformer model to focus exclusively on the temporal dynamics of lip movements across both domains.

## 4.1. Face and Lip Detection
In the first stage of our pipeline, face and lip detection are performed on each video frame to isolate the speech-relevant regions. We utilize MediaPipe for this purpose, as it provides a highly robust and efficient deep learning-based solution for real-time facial landmark detection[9]. Unlike traditional detectors, MediaPipe allows for the precise identification of 468 3D facial landmarks, ensuring reliable tracking across consecutive frames even under varying illumination or pose changes. Following face detection, the lip region is specifically localized by referencing the coordinates of the lip contours. This landmark-based approach is applied to both the YouTube data and our proprietary dataset of approximately 150 participants to maintain temporal coherence[1],[5].
## 4.2. ROI (Region of Interest) Extraction and Scaling
Using the detected lip coordinates, the mouth region is cropped as the ROI for each frame. This process ensures that background noise and facial areas unrelated to speech are eliminated, allowing the model to focus solely on lip movements. All ROI images are resized to a fixed resolution (e.g., 64×64 or 112×112) to standardize the input dimensions. Maintaining a consistent ROI across frames helps the model prioritize motion patterns over positional changes, while the selected resolutions preserve sufficient detail without exceeding computational limit [4].
## 4.3. Normalization and Data Augmentation
To ensure numerical stability and faster convergence during training, the cropped lip images undergo a normalization process where pixel values are scaled to the [0, 1] range or standardized using mean and standard deviation. Furthermore, data augmentation techniques are applied to improve the model's generalization and prevent overfitting. These methods—including small angular rotations, random brightness/contrast adjustments, and slight horizontal shifts—are carefully limited to preserve the natural morphological structure of Turkish lip movements.
## 4.4. Temporal Alignment via Fixed-Length Padding
Since video durations vary across both the YouTube data and our proprietary 150-person dataset, a Fixed-Length Padding strategy is implemented as the final preprocessing step. To meet the uniform tensor requirements of the Transformer architecture, all sequences are normalized to a specific maximum number of frames:
* **Zero-Padding**: Shorter sequences are padded with zero-value frames to reach the target length.
* **Temporal Cropping**: Sequences exceeding the threshold are cropped to maintain a consistent temporal window. This standardization allows for efficient mini-batch processing while ensuring that the self-attention mechanism can effectively distinguish between actual speech dynamics and the padded segments.

# 5. Sequence Modeling and Feature Integration with Transformers
## 5.1. Motivation for Using Transformers in Lip Reading
The fundamental challenge in visual speech recognition is that lip movements contain complex dependencies that span across both short and long time intervals. While traditional 3D CNNs are limited by their local receptive fields, the Transformer architecture excels by utilizing a Self-Attention mechanism[10]. This allows the model to capture global dependencies across the entire video sequence simultaneously. Instead of only focusing on adjacent frames, the Transformer can relate a lip movement at the beginning of a sequence to one at the end, which is a critical advantage for resolving the morphological ambiguities of the Turkish language[1],[4].
## 5.2. Global Temporal Modeling via Self-Attention
Unlike recurrent or convolutional models that process data in a constrained linear or local fashion, the Transformer Encoder treats the video as a set of features where every frame can "attend" to every other frame. This enables the model to:
* **Identify Keyframes:** Automatically assign higher weights to the most informative frames, such as the peak of a viseme or specific articulatory movements.
* **Capture Long-Range Dynamics:** Model the continuity of speech over longer sequences without the risk of vanishing gradients, ensuring that complex linguistic structures are fully captured.
* **Parallelize Computation:** Process the entire temporal window at once, leading to more efficient training and inference compared to sequential models.
## 5.3. Input Representation and Positional Encoding
In the proposed system, the Transformer module receives a sequence of visual features extracted from the preprocessed lip regions. To maintain the chronological order of speech—which is inherently lost in the parallel nature of Transformers—we integrate Positional Encodings into the input embeddings[10].

This ensures that the model understands the exact timing and sequence of visemes. The input structure is designed to handle both our proprietary dataset of approximately 150 participants and the YouTube-sourced data, which are maintained as distinct test environments. By applying this attention-based approach to a fixed temporal window, the system effectively maps complex spatiotemporal patterns into a high-dimensional feature space for robust word-level classification.

But also along the time axis. This enables the model to directly learn short-term motion patterns such as opening, closing, rounding, and direction changes in lip movements. It is known that such spatio-temporal representations play a critical role in revealing differences at the viseme level.
Studies in the literature show that 3D convolutional layers can effectively encode the flow of motion occurring within short time windows, and that these features form a powerful input for subsequent sequential models.
## 5.4. Attention Masking for Padded Sequences
To handle the variable lengths of the original videos from both our proprietary 150-participant dataset and YouTube sources, we implement a Padding Mask mechanism within the Transformer's self-attention layers[10]. Since shorter videos are extended via zero-padding to reach a uniform tensor shape, it is crucial that the model does not treat these artificial frames as meaningful speech data.
* **Mechanism:** The padding mask assigns a value of negative infinity to the attention scores of the padded time steps before the Softmax operation.
* **Effect:** This forces the attention weights of those frames to zero, effectively "blinding" the model to the padding.

By utilizing these masks, the Transformer focuses its computational resources and "attention" exclusively on the actual lip movements, ensuring that the final high-dimensional feature space represents genuine spatiotemporal dynamics for robust word-level classification.

# 6. Output Design, Loss Function and Optimization
## 6.1. Comparative Output Design: Word-Level vs. Character-Based
The model's output strategy is built on a comparative analysis between two distinct decoding approaches to determine the most effective method for Turkish visual speech recognition:
* **Word-Level Classification (Primary Focus):** In this approach, the system maps the Transformer's high-dimensional features directly to a discrete set of target words. Each word is treated as a single class, which simplifies the decoding process and allows the model to capture the unique spatiotemporal "signature" of complete Turkish words[3]. A Softmax layer is utilized to predict the probability distribution over the target vocabulary.
* **Character-Based Modeling (Experimental Benchmark):** Concurrently, we evaluate a character-based approach where the model predicts individual letters. This method is particularly relevant for the agglutinative nature of Turkish, as it theoretically allows for the recognition of unseen word derivatives by combining phonetic units. To handle the alignment between video frames and character sequences, a Connectionist Temporal Classification (CTC) algorithm is employed in this branch of the testing[6].

## 6.2. Comparative Loss Functions and Training Objectives
The biggest challenge in lip reading is the inherent difficulty in establishing a precise temporal correspondence between specific lip movements and their linguistic labels. To address this, our methodology employs two distinct training objectives across different data environments:
* **Categorical Cross-Entropy (Word-Level Evaluation):** This loss function is applied to our primary classification task, which encompasses both the proprietary dataset of approximately 150 participants and the YouTube-sourced data. Since both of these datasets are evaluated at the word level, the model is trained to map the high-dimensional Transformer features directly to a discrete target vocabulary. This approach ensures that the system learns a robust "visual signature" for each word, allowing for high-accuracy recognition in both controlled and noisy environments[5],[6].
* **Connectionist Temporal Classification (CTC) Loss (Character-Based Testing):** Separately from the word-level datasets, we utilize a distinct character-based dataset to evaluate the model’s ability to decode speech letter-by-letter. For this specific data, CTC Loss is employed because it does not require predefined time alignment between video frames and text labels[6]. It automatically handles variations in speech rate and transitions, providing a benchmark for how well the system can manage the complex, suffix-heavy morphology of the Turkish language compared to holistic word recognition[1].

By maintaining this separation, the system is trained end-to-end using the most appropriate loss function for each specific task. This dual-track approach allows us to empirically compare the efficiency of direct word classification against the granular flexibility of character-based decoding across different data sources.

## 6.3. Optimization and Learning Rate Strategy
To minimize error rates and achieve high classification accuracy, the Adam (Adaptive Moment Estimation) optimization algorithm was selected. Adam effectively combines the advantages of RMSprop and Momentum, automatically tuning the learning rates for each parameter. This efficiency is critical for our dual-dataset approach: it allows the model to handle the high-variance, noisy data from YouTube while simultaneously maintaining a balanced learning process on our proprietary dataset of approximately 150 participants. By utilizing Adam, the Transformer model can more effectively navigate the large and diverse data pool, ensuring that features from both controlled and environments are optimized.

To further refine the training process, the ReduceLROnPlateau strategy has been integrated. Given the complexity of Turkish visual speech, the model may encounter "plateaus" where validation loss ceases to improve. This strategy continuously monitors the validation loss and automatically reduces the learning rate when a performance stall is detected. For our approximately 150-person controlled dataset, this is particularly vital; as the learning rate decreases, the model can perform more meticulous updates to distinguish micro-differences between very similar lip movements (visemes) across the 55 target words. This granular optimization helps the model escape local minima and achieve a higher success rate by precisely mapping the subtle spatiotemporal dynamics unique to the Turkish language.[7],[8]

## 6.4. Post-Processing and Linguistic Refinement via LLM Integration
The final stage of the output pipeline involves a Linguistic Refinement layer to ensure the predicted sequences are contextually and grammatically coherent. Since visual speech recognition can occasionally produce ambiguities between visually similar words (homophenes), the raw word-level predictions are passed to a Large Language Model (LLM) for post-processing[11].
* **Contextual Correction:** The LLM analyzes the predicted word sequence as a whole, utilizing its deep understanding of Turkish syntax and semantics to correct potential misidentifications. For instance, if a predicted word does not fit the logical flow of a sentence, the LLM suggests the most probable alternative based on the surrounding context.
* **Semantic Smoothing:** This integration transforms raw classification outputs into natural-sounding sentences, effectively bridging the gap between isolated visual features and fluent linguistic communication.

By incorporating this LLM-based refinement, the system moves beyond simple pattern recognition, ensuring that the final output is not only accurate at the word level but also linguistically reliable for real-world applications.

# 7. Training and Inference Strategy
## 7.1. Training Strategy and Dataset Integration
The training process is structured to enable the model to acquire both general visual speech
patterns and specific Turkish linguistic features through a multi-stage approach:
* **Stepwise Fine-Tuning and Domain Adaptation:** The model is initially exposed to
large-scale datasets to learn general lip morphology and temporal movement
patterns. Following this, a specialized fine-tuning process is conducted using our
proprietary dataset of approximately 150 participants and a separate
YouTube-sourced dataset. This strategy allows the Transformer to adapt its
self-attention weights to the specific phonetic structures and vowel harmony of the
Turkish language.
* **Data Standardization (Batching & Masking):** Since videos from YouTube and our
controlled recordings vary in length, a uniform temporal window is applied. Unlike
traditional padding, our Transformer-based training utilizes padding masks to ensure
that the attention mechanism ignores non-speech frames, leading to more efficient
and accurate gradient updates.
* **Robustness and Generalization (Data Augmentation):** To ensure the model
performs reliably under diverse conditions, data augmentation techniques—such as
random cropping, horizontal flipping, and brightness adjustments—are applied. This
is particularly crucial for maintaining high accuracy when transitioning from the
controlled environment of our 150-person dataset to the unpredictable conditions of
YouTube videos.
* **Performance Monitoring (Validation):** To prevent overfitting, the model’s success is
monitored using separate validation sets for each data source. This ensures that the
Transformer generalizes well across both the 55-word vocabulary and the more
complex character-based sequences without memorizing the training samples.
## 7.2. Inference Path and Comparative Operation
The system is designed with a streamlined workflow capable of processing video inputs in
real-time through the following stages:
* **Visual Preprocessing:** Using MediaPipe, the system performs real-time face
detection and isolates the lip region (ROI). This ensures that only the relevant
spatiotemporal data is passed to the model, effectively removing environmental
noise.
* **Transformer-Based Feature Processing:** The extracted visual features are
augmented with Positional Encodings and processed through the Transformer
Encoder. The self-attention mechanism analyzes the entire sequence to resolve the
global context of the lip movements.
* **Comparative Decoding (Final Output):** The inference path supports two distinct
outputs based on our experimental methodology:
    1. **Word-Level Path:** The features are passed through a Softmax layer to
directly predict one of the target words with the highest probability.
    2. **Character-Based Path:** For sequences requiring granular decoding, a CTC
Decoder is utilized to combine the highest probability character sequences
into meaningful text.

By maintaining this dual-inference capability, the system provides a robust framework for
evaluating the trade-offs between holistic word recognition and character-level flexibility in
Turkish visual speech recognition.
# 8. Implementation and Evaluation Setup
## 8.1. Planned Implementation Environment
The lip reading system developed as part of this graduation project is implemented using the
Python programming language, leveraging its extensive ecosystem for artificial intelligence
and computer vision. For the development of the model architecture, a modern deep
learning framework—specifically PyTorch or TensorFlow—is utilized. These frameworks
provide the necessary modularity and flexibility to build complex Transformer-based
structures and integrate the MediaPipe library for high-performance facial landmark
detection.
Considering the high computational cost of processing video-based inputs and the
memory-intensive nature of the Self-Attention mechanism, the model training and inference
processes are conducted on GPU-supported hardware. This approach is consistent with
state-of-the-art visual speech recognition studies and is essential for keeping training times
within reasonable limits while maintaining the high-dimensional feature space required for
our 150-participant proprietary dataset and YouTube data. The development environment is
further optimized for efficiency, ensuring that the preprocessing pipeline and the Transformer
encoder operate seamlessly across both controlled and unpredictable real-world scenarios.
## 8.2 Planned Experimental Setup
In order to objectively evaluate model performance, the dataset to be used will be divided
into training, validation, and test subsets. This data splitting strategy is a widely used
approach in the literature to measure the model's generalization ability.
During the experimental setup phase, it is intended to ensure that speaker-specific visual
features do not affect the evaluation results by avoiding the inclusion of samples from the
same speaker in different data subsets. It is anticipated that the batch size and number of
epochs to be used in the training process will be determined based on the performance on
the validation set. Furthermore, regularization strategies such as early stopping are planned
to be applied to prevent overfitting.[7]
## 8.3. Planned Evaluation Metrics
To rigorously evaluate the performance of the proposed lip reading system, a
multi-dimensional set of quantitative metrics is utilized. Since our methodology primarily
focuses on high-accuracy word-level recognition across two distinct test environments, the
following metrics are implemented:
* **Classification Accuracy & F1-Score:** For the primary task involving the 55 target
Turkish words, standard Accuracy is supplemented with Precision, Recall, and the
F1-Score. These metrics are essential for identifying potential confusion between
visually similar words (homophenes) and ensuring the model performs consistently
across our proprietary dataset of approximately 150 participants. The F1-score, in
particular, provides a balanced view of the model's ability to correctly identify each
word class without being biased by sample distribution.[12]
* **Word Error Rate (WER):** As the standard error-based metric in visual speech
recognition literature, WER is utilized to evaluate the holistic recognition of word
sequences. This allows us to benchmark our system against existing state-of-the-art
studies and provides a clear indicator of the model's performance in "real-world"
scenarios, such as the YouTube-sourced data, where temporal alignment and word
transitions are critical.
* **Confusion Matrix:** A confusion matrix is planned to visualize the classification
performance across the proprietary dataset. This tool will allow for a detailed analysis
of which specific Turkish words are most frequently confused by the Transformer
model, offering insights into the visual similarities of certain visemes.

By combining these metrics, the evaluation process covers both the statistical success of the
Transformer-based architecture and its practical reliability in distinguishing complex
spatiotemporal patterns within the Turkish language.

## References
[1] C. Sheng et al., “Deep Learning for Visual Speech Analysis: A Survey,” arXiv e-prints, 2024, Art. no. arXiv:2205.10839v2.

[2] A. Kurniawan, S. Suyanto, Syllable-Based Indonesian Lip Reading Model, in: 2020 8th Int Conf Inf Commun Technol ICoICT 2020, 2020. https://doi.org/10.1109/ICOICT49345.2020.9166217.

[3] Y. Ma and X. Sun, “Spatiotemporal Feature Enhancement for Lip-Reading: A Survey,” Appl. Sci., vol. 15, no. 8, art. no. 4142, Apr. 2025, doi: 10.3390/app15084142.

[4] Y. M. Assael, B. Shillingford, S. Whiteson, and N. de Freitas,
“LipNet: End-to-End Sentence-Level Lipreading,” arXiv preprint, arXiv:1611.01599, 2016.

[5] J. S. Chung, A. Senior, O. Vinyals, and A. Zisserman,
“Lip Reading Sentences in the Wild,” Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 3444–3453, 2017.

[6] GeeksforGeeks, “Connectionist Temporal Classification,” GeeksforGeeks, 23 Temmuz 2025. [Online]. Available: https://www.geeksforgeeks.org/nlp/connectionist-temporal-classification/. [Accessed: Dec. 21, 2025].

[7] GeeksforGeeks, “What is Adam Optimizer?,” GeeksforGeeks, 04 Ekim 2025. [Online]. Available: https://www.geeksforgeeks.org/deep-learning/adam-optimizer/. [Accessed: Dec. 21, 2025].

[8] GeeksforGeeks, “Adjusting Learning Rate of a Neural Network in PyTorch,” GeeksforGeeks, 22 Ocak 2021. [Online]. Available: https://www.geeksforgeeks.org/deep-learning/adjusting-learning-rate-of-a-neural-network-in-pytorch/. [Accessed: Dec. 21, 2025].

[9] C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines," arXiv preprint arXiv:1906.08172, 2019.

[10] A. Vaswani et al., "Attention is All You Need," Advances in Neural Information Processing Systems (NeurIPS), 2017. 

[11] T. Brown et al., "Language Models are Few-Shot Learners," Advances in Neural Information Processing Systems (NeurIPS), 2020. 

[12] D. M. Powers, "Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness and Correlation," Journal of Machine Learning Technologies, 2011. 




