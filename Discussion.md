# Discussion 
## 1. Interpretation of Results 
Among the five architectures evaluated, the 3D CNN + Conformer model achieved the highest validation accuracy (80.67%) and F1 score (80.81%), establishing it as the clear best-performing approach. Its strength lies in the synergy between 3D convolutions — which capture local spatio-temporal lip motion simultaneously — and the Conformer block, which models long-range temporal dependencies via Multi-Head Self-Attention. Masked temporal pooling further prevents padded frames from interfering with classification. 

The Hybrid ConvNeXt + Transformer reached 61.21% validation accuracy with a strong Top-5 score of 84.74%, but showed a large gap between training (96.44%) and validation accuracy, indicating overfitting. The ResNet18 + 3D CNN + Transformer dual-stream model suffered from a similar generalization gap (50.91% val vs. 84.36% train). DINOv2 and ViViT models yielded the lowest Top-1 results, though DINOv2's Recall@5 of 69.13% confirms the potential of self-supervised pre-training when paired with a capable temporal head. 

## 2. Limitations

### 2.1 Data Constraints

- Speaker homogeneity: All models were trained on a limited speaker pool, reducing robustness to unseen speakers, accents, and age groups.

- Short words: Words with few frames (e.g., "ve", "bir", "biz") show systematically higher error rates due to insufficient temporal context for the model to disambiguate.

- Viseme ambiguity: Words sharing the same initial labial consonant (e.g., "ben", "bir", "biz") or similar mouth dynamics (e.g., "domates" vs. "fener") produce predictable confusion clusters that cannot be resolved through visual information alone.

---

### 2.2 Architectural Constraints

- Fixed-length input: Models use fixed sequence lengths (50–75 frames), which may discard or excessively pad natural speech variations.

- Visual-only input: Without audio or language model support, the system cannot leverage phonological context, limiting performance on inherently ambiguous viseme groups such as B-P-M or D-N-T.

- Overfitting tendency: Despite augmentation strategies, high train-validation accuracy gaps persist in several models, suggesting regularization headroom remains underutilized.

## 3. Ethical Concerns 
Lip reading systems pose significant privacy risks, as they can infer speech content from video without audio capture. This enables potential misuse including covert surveillance in public spaces, unauthorized extraction of speech from broadcast footage, or generating unverified transcripts attributed to public figures. Deployment must therefore be restricted to contexts with explicit user consent, robust access control, and clear disclosure policies. Demographic bias is also a concern: training on a homogeneous speaker pool may yield systematically lower accuracy for underrepresented groups, potentially disadvantaging non-native Turkish speakers or people with atypical articulation patterns. Fairness audits across diverse speaker demographics should be conducted before any real-world deployment. To mitigate privacy risks, we have implemented a rigorous protocol by obtaining signed informed consent forms from all participants. Furthermore, the dataset is stored in a de-identified format where only the lip regions have been cropped and preserved, ensuring that full facial identities are not retained in our records. 

## 4. Scalability 
### 4.1. Computational Requirements 
The 3D CNN + Conformer model requires significant computational power to run, which means it cannot realistically be deployed on standard laptops or mobile devices in real time. During development, cloud-based GPU resources were used to handle the training workload. For wider deployment, renting GPU instances from cloud providers such as Google Colab, AWS, or Azure would be a practical and cost-effective solution, as it avoids the need to invest in dedicated hardware. 

### 4.2. Scaling Strategies 
**• Language model integration:** Adding an n-gram language model would allow the system to resolve viseme ambiguities using linguistic context, substantially improving continuous speech recognition. 

**• Data augmentation and synthesis:** Synthetic video generation via MediaPipe-based ROI pipelines can reduce the data collection burden and extend speaker diversity without proportional annotation cost. 

**• Multi-task learning:** Training across multiple related tasks (e.g., phoneme recognition, speaker identification) enables shared representations that generalize better to low-resource settings. 

### 4.3. Deployment Outlook
The 84.74% Top-5 accuracy of the best hybrid model indicates that the system is already viable as an assistive communication tool — where presenting the top candidate list to the user is an acceptable interaction mode. For fully automated pipelines, further integration with a language model decoder and expanded training data remain the primary prerequisites for production-grade deployment. 

## 5. Conclusion 
This study demonstrates that hybrid spatio-temporal architectures are well-suited for Turkish lip reading, with the 3D CNN + Conformer model setting the performance benchmark at 80.67% validation accuracy. Remaining challenges are rooted in viseme ambiguity, limited speaker diversity, and the absence of linguistic context — all of which are tractable with targeted data and architectural improvements. Ethical deployment requires consent-driven access controls and ongoing fairness evaluation across speaker demographics. 