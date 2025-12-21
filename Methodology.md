# 1. System Overview and Problem Definition: 
## 1.1. Problem Definition: 
* Limited Turkish datasets compared to global standards. 
* Characteristics of Turkish Language (Viseme ambiguity, vowel harmony, rich in suffixes, regional dialects, and verb abbreviations). 
* The inability of standard 2D models to capture the motion of speech. 
The system addresses these by integrating preprocessing, feature extraction, sequence modeling, and a Turkish language model to resolve vowel ambiguity and provide contextual constraints. 

# 2. Model Selection and Architectural Motivation: 
The primary architecture of the system is a hybrid 3D CNN + LSTM architecture. 
## 2.1. Justification of 3D CNN + LSTM:  
While 2D CNNs are efficient for static images, they process frames in isolation. 3D CNNs can process both the temporal and spatial dimensions. Therefore, they can capture dynamic patterns of visual speech.  

## 2.2. Alternative Architectures: 
* RBM + Bi-LSTM 
* 3D CNN + BiGRU 