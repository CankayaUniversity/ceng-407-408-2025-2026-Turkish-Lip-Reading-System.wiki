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

