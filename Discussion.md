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

# 3. Ethical Concerns 
Lip reading systems pose significant privacy risks, as they can infer speech content from video without audio capture. This enables potential misuse including covert surveillance in public spaces, unauthorized extraction of speech from broadcast footage, or generating unverified transcripts attributed to public figures. Deployment must therefore be restricted to contexts with explicit user consent, robust access control, and clear disclosure policies. Demographic bias is also a concern: training on a homogeneous speaker pool may yield systematically lower accuracy for underrepresented groups, potentially disadvantaging non-native Turkish speakers or people with atypical articulation patterns. Fairness audits across diverse speaker demographics should be conducted before any real-world deployment. To mitigate privacy risks, we have implemented a rigorous protocol by obtaining signed informed consent forms from all participants. Furthermore, the dataset is stored in a de-identified format where only the lip regions have been cropped and preserved, ensuring that full facial identities are not retained in our records. 