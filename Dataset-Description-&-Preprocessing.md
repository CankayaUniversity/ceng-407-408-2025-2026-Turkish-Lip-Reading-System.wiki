# 1. Datasets: 

|**Dataset**|**Language**|**Description**|
|---|--- |---|
| GRID Corpus [1] | English | Contains audio recordings, video files, and transcriptions of 34000 sentences spoken by 18 male and 16 female speakers. The dataset includes align files for time-aligned annotations, mpg files for video files, wav files for audio recordings. |
| BBC Lip Reading in the Wild Dataset (LRW) [2] | English | Contains 500 different words (1000 samples per word) spoken by hundreds of different speakers. The videos are sourced from BBC News. |
| Turkish Dataset | Turkish | Video content will be obtained from the YouTube platform: news, interviews, educational content. |


## 1.1 Ethics and Privacy: 
### 1.1.1. GRID Corpus: 
The dataset is publicly available for research purposes. 
### 1.1.2. BBC Lip Reading in the Wild Dataset (LRW): 
The dataset is used under a formal agreement with the BBC, which the permission is granted for 12 
months. The dataset is only available for non-commercial, academic research. In this project, the 
dataset will not be shared with third parties, and used solely for research on visual speech recognition.  
### 1.1.3. Turkish Dataset: 
The Turkish dataset will be constructed using video content obtained from official news and 
educational YouTube channels, which are publicly available. The collected videos will be used only 
for non-commercial, academic research purposes, and will not be redistributed or shared. During data 
preprocessing and model training, only the mouth region of the speakers will be extracted and used. 
This approach reduces privacy risks and prevents the identification of individuals in the videos. 

## 2. Data Set Provision and Description of Turkish Dataset:
In this project, video content obtained from the YouTube platform is used to create a rich and natural data source for the Turkish spoken language. This approach aims to develop a more robust model that incorporates real-world challenges such as different camera angles, lighting conditions, and speaker diversity, compared to datasets recorded in controlled laboratory environments.
* Source: YouTube Video Content
* Language: Turkish
* Content: News, interviews, educational content
Storage: The raw video files, extracted frames, and transcripts of the dataset are stored on cloud system to ensure high accessibility and scalability.

## 3. Preprocessing and Labeling:
Two main stages are applied to make raw video data suitable for training the lip-reading model: Visual Preprocessing and Automatic Labeling.
###  3.1. Visual Preprocessing-Video to Frame:
********Frame Extraction:******** Videos are converted into sequential images (frames) at a fixed frame rate.

**Face & Lip Detection:** In each frame, the speaker's face is located using face detection algorithms. Then, the lip region is cropped to a standardized size based on the determined pixel dimensions. This cropping process allows the model to focus solely on lip movements and reduces spatial noise.

**Normalization:** The cropped lip images are converted to grayscale, and the pixel values are normalized to facilitate model training.
### 3.2. Automatic Labeling (Speech-to-Text Conversion) Rationale:
The biggest challenge in lip-reading projects is obtaining high-quality, time-stamped, and accurate transcripts. Manual labeling is time-consuming and costly. To solve this problem, we will use automatic speech recognition (ASR) tools.


## 4. Model Selection: OpenAI Whisper Large-v3 / v3.1
###  4.1.  Whisper: 
Whisper is a general-purpose speech recognition model. It is trained on a large dataset of diverse audio and is also a multitasking model that can perform multilingual speech recognition, speech translation, and language identification. [3]

**Timestamp Support:** whisper-timestamped is an extension of the openai-whisper Python package and is meant to be compatible with any version of openai-whisper. We chose it because it provides the highest accuracy rate in automatically matching which word was spoken at which second of the video by looking at the start and end times.

<img width="279" height="255" alt="image" src="https://github.com/user-attachments/assets/96745c0c-4238-4bec-80d4-065dbf555d57" />

Figure 1: Timestamp Labelling [1]

**Robustness:** It is more resilient than other models to different accents and low audio quality, particularly excelling at accurately transcribing natural, spontaneous speech with background noise found in YouTube videos.


# References
[1] J. Baker, “The GRID Audiovisual Sentence Corpus,” University of Sheffield, 18 March 2013. [Online]. Available: https://spandh.dcs.shef.ac.uk/gridcorpus/. [Accessed 12 December 2025]. 

[2] J. S. Chung and A. Zisserman, “Lip Reading in the Wild,” Asian Conference on Computer Vision, 2016. [Accessed 12 December 2025]. 

[3] “OpenAI Whisper,” GitHub, [Online]. Available: https://github.com/openai/whisper. [Accessed 12 December 2025].