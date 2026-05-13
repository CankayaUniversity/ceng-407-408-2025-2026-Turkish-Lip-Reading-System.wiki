# Conclusion and Future Work
## 1. Conclusion 
The comprehensive evaluation of the Turkish Lip Reading System confirms that the 3D CNN + Conformer architecture is the most effective solution for visual-only speech recognition. 

This model achieved a peak performance with an 80.81% F1-score and 80.67% validation accuracy, significantly outperforming other tested benchmarks. The success of this approach lies in its ability to balance the physics of lip movement through spatial-temporal feature extraction with the grammar of speech through long-range dependency modeling. The diagnostic analysis proves that the system has moved beyond simple pattern matching to learn complex spatio-temporal semantics across a 55-word Turkish vocabulary. 

## 2. Contributions 
This research provides several key contributions to the field of Turkish visual speech recognition: 
* **Proprietary Dataset Development:** Successfully curated a comprehensive, self-recorded dataset consisting of over 11,000 video samples. This dataset includes 55 distinct Turkish words recorded with 3 repetitions by 74 unique participants, ensuring a speaker-independent foundation for the model. 

* **Hybrid Architecture Design:** Developed a sophisticated pipeline that integrates 3D CNN-based spatial-temporal frontends with Conformer-based temporal encoders to capture both local micro-motions and global context. 

* **Localized Preprocessing Pipeline:** Implemented a specialized data loading framework that utilizes standardized 96x96 resolution mouth-centered region-of-interest (ROI) images to ensure consistency across variable inputs. 

* **Comparative Model Benchmarking:** Conducted an extensive analysis of various state-of-the-art architectures, including ViViT, DINOv2, ConvNeXt and 3DCNN+ResNet+Transformer establishing a performance baseline for Turkish lip reading.

* **Strategic Refinement Methodology:** Demonstrated the efficacy of a two-stage training protocol—initial stabilization with frozen backbones followed by strategic refinement—which enabled a performance breakthrough reaching a record 61.21% validation accuracy in specific test cases. 

## 3. Lessons Learned
Several technical insights were gained throughout the experimental process:
* **Spatio-Temporal Dynamics**: Standard 2D CNNs are insufficient as they treat frames as static entities; 3D kernels are essential to capture the "meaning" stored in the transitions between frames.
* **The Homophene Challenge**: The primary limitation of the system remains the "homophene" problem, where visually identical lip patterns (such as those starting with labial consonants like /b/) cause phonetic confusion.
* **Word Length Sensitivity**: Long, visually distinct words like "herhangi" or "buzdolabı" yield higher accuracy, whereas short words with fewer frames like "ve" or "şey" exhibit more scattered predictions.
* **Fine-Tuning Stability**: Initial training requires freezing spatial backbones to prevent high error gradients from corrupting pre-trained visual knowledge, followed by low-learning-rate fine-tuning to adapt to specific Turkish visemes.


## 4. Applications

The high accuracy and robustness of the refined model suggest several practical applications:

- **Assistive Communication:** The system is highly viable as a communication tool for individuals with hearing or speech impairments.

- **Predictive Text Tools:** With a 84.74% Top-5 accuracy, the model can be integrated into mobile interfaces to provide real-time word suggestions for Turkish speakers.

- **Environmental Robustness:** Through advanced augmentations like color jitter and blur, the system is designed to maintain reliability in varying lighting conditions and hardware-related imperfections.

## 5. Next Steps
Future development will focus on scaling the system's intelligence and data diversity:
* **Language Model (LLM)** : Integrating a Large Language Model (LLM) will be a priority to resolve phonetic ambiguities by using linguistic context to choose the most probable word sequence.
* **YouTube-Sourced Dataset Expansion**: To improve real-world generalization, thousands of word-level video segments will be extracted from YouTube. This will specifically involve training the Conformer layers on a wider variety of speakers, backgrounds, and natural conversational speeds.
* **Scaling Dataset Capacity**: Future iterations will expand the dataset beyond the current 74 participants and 55-word vocabulary to encompass a broader demographic and a more comprehensive set of Turkish daily phrases.
* **Diversified Training Conditions**: Further training will introduce varying profile angles and lighting conditions to test the robustness of the ROI extraction and spatial perception.