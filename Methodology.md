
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


# References
[1] C. Sheng et al., “Deep Learning for Visual Speech Analysis: A Survey,” arXiv e-prints, 2024, Art. no. arXiv:2205.10839v2. 

[2] S. Petridis, Y. Wang, Z. Li, M. Pantic End-to-End Audiovisual Fusion with LSTMs The 14th International Conference on Auditory-Visual Speech Processing. International Speech Communication Association (2018), pp. 36-40 Google Scholar 

[3] A. Kurniawan, S. Suyanto, Syllable-Based Indonesian Lip Reading Model, in: 2020 8th Int Conf Inf Commun Technol ICoICT 2020, 2020. https://doi.org/10.1109/ICOICT49345.2020.9166217. 

[4] Y. Ma and X. Sun, “Spatiotemporal Feature Enhancement for Lip-Reading: A Survey,” Appl. Sci., vol. 15, no. 8, art. no. 4142, Apr. 2025, doi: 10.3390/app15084142.
