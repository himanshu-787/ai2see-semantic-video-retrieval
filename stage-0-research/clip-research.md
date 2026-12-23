# Stage 0 — CLIP Research & Methodology

Notes synthesized from **Radford et al. (2021)**, *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021, PMLR 139), focused on the concepts that underpin semantic video retrieval in the AI2SEE Engineering Assessment.

## Reference Materials

- Primary paper: [Learning Transferable Visual Models From Natural Language Supervision (PMLR v139)](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)
- OpenAI overview: [CLIP: Connecting text and images](https://openai.com/index/clip/)
- GeeksforGeeks: [CLIP (Contrastive Language-Image Pretraining)](https://www.geeksforgeeks.org/deep-learning/clip-contrastive-language-image-pretraining/)
- OpenCV: [Introduction to CLIP](https://opencv.org/blog/clip/)
- Hugging Face: [CLIP in the Computer Vision Course](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/clip-and-relatives/clip)

---

## 1. Core Motivation

Traditional computer vision models train on fixed sets of crowd-labeled object categories (e.g., ImageNet's 1,000 classes). Adding a new visual concept requires collecting additional labeled data and retraining or fine-tuning a classifier.

**CLIP (Contrastive Language–Image Pre-training)** replaces fixed label supervision with raw natural-language supervision at web scale. By learning to match images with their paired text descriptions, natural language becomes a flexible interface for specifying arbitrary visual concepts at test time—enabling **zero-shot transfer** without dataset-specific training.

---

## 2. Dataset: WIT (WebImageText)

Prior public multimodal datasets were either too small or too noisy after filtering:
- **MS-COCO** and **Visual Genome**: ~100,000 crowd-labeled photos each.
- **YFCC100M**: 100M photos, but after filtering for English natural-language titles/descriptions, it shrank by 6x to ~15M photos (roughly ImageNet scale).

To scale natural-language supervision, Radford et al. constructed **WIT (WebImageText)**:
- **400 million** `(image, text)` pairs collected from publicly available internet sources.
- Queried using **500,000** base queries (words occurring ≥100 times in English Wikipedia, augmented with high-PMI bi-grams, popular Wikipedia article titles, and WordNet synsets).
- Approximately class-balanced with up to **20,000** `(image, text)` pairs per query.
- Total word count comparable to the WebText dataset used to train GPT-2.

---

## 3. Contrastive Pre-Training Objective

The authors initially tried predicting full image captions autoregressively (similar to VirTex), but found scaling inefficient:
- Predicting bag-of-words (BoW) text targets learned **3x faster** on zero-shot ImageNet than a 63M-parameter Transformer language model captioning baseline.
- Switching from a predictive BoW objective to a **contrastive objective** yielded another **4x efficiency gain** (12x faster overall than caption prediction).

### Symmetric Multi-Class N-Pair Loss

Given a minibatch of $N$ aligned `(image, text)` pairs:
1. Encode images and texts separately into L2-normalized vectors in a shared $d_e$-dimensional multimodal embedding space via learned **linear projections** $W_i$ and $W_t$ (no non-linear projection head).
2. Compute the $N \times N$ matrix of pairwise cosine similarities, scaled by a learned log-parameterized temperature $\tau$:
   $$\text{logits} = (I_e T_e^\top) \cdot \exp(t)$$
3. Optimize the average of image-to-text and text-to-image cross-entropy losses over the $N$ diagonal positive pairs vs. $N^2 - N$ off-diagonal negative pairs:
   $$\mathcal{L} = \frac{\mathcal{L}_{\text{image}} + \mathcal{L}_{\text{text}}}{2}$$

Data augmentation is deliberately minimal: a random square crop from resized images. Text augmentation $t_u$ (sampling a single sentence) is removed since most WIT captions are already single sentences.

### Reference Pseudocode (Paper Figure 3)

```python
# I[n, h, w, c] - minibatch of aligned images
# T[n, l]       - minibatch of aligned texts
# W_i[d_i, d_e] - learned linear projection for image features
# W_t[d_t, d_e] - learned linear projection for text features
# t             - learned log-parameterized temperature

I_f = image_encoder(I)                          # [n, d_i]
T_f = text_encoder(T)                           # [n, d_t]

I_e = l2_normalize(np.dot(I_f, W_i), axis=1)    # [n, d_e]
T_e = l2_normalize(np.dot(T_f, W_t), axis=1)    # [n, d_e]

logits = np.dot(I_e, T_e.T) * np.exp(t)         # [n, n]

labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss = (loss_i + loss_t) / 2
```

---

## 4. Model Architectures & Scaling

CLIP pairs an **Image Encoder** with a **Text Encoder**:

### Image Encoders (5 ResNets + 3 ViTs)
- **ResNet family**: `RN50`, `RN101`, `RN50x4`, `RN50x16`, `RN50x64`
  - Uses ResNet-D modifications and antialiased rect-2 blur pooling.
  - Replaces global average pooling with **attention pooling** (single-layer multi-head QKV attention conditioned on the global average-pooled feature).
  - Scaled with EfficientNet-style compound scaling across width, depth, and resolution.
- **Vision Transformer (ViT) family**: `ViT-B/32`, `ViT-B/16`, `ViT-L/14`, plus `ViT-L/14@336px` (fine-tuned one extra epoch at 336px resolution).
  - Adds an extra LayerNorm to the combined patch + position embeddings before the transformer.
  - ViTs proved roughly **3x more compute-efficient** than CLIP ResNets.

### Text Encoder
- **Transformer** (12-layer, 512-wide, 8 attention heads in the base model) with masked self-attention.
- Operates on lower-cased **byte-pair encoding (BPE)** tokens, bracketed by `[SOS]` and `[EOS]`.
- The highest-layer activation at `[EOS]` is layer-normalized and linearly projected into the joint embedding space.
- When scaling, only the width is scaled proportionally to the ResNet width; depth is kept fixed.

### Pre-training Cost (Largest Models)
- `RN50x64`: 18 days on 592 V100 GPUs.
- `ViT-L/14`: 12 days on 256 V100 GPUs.

---

## 5. Zero-Shot Transfer & Prompt Engineering

At inference time, CLIP synthesizes a zero-shot classifier by embedding text descriptions of candidate classes or queries:
1. Encode each video frame / image once with the image encoder and L2-normalize.
2. Encode the natural-language query with the text encoder and L2-normalize.
3. Rank frames by cosine similarity:
   $$\text{Similarity}(I, T) = \frac{I \cdot T}{\|I\| \|T\|}$$

The paper also highlights **prompt engineering and ensembling**: wrapping bare labels in templates such as `"A photo of a {object}."` provides context that aligns better with pre-training captions and reduces ambiguity.

---

## 6. Key Empirical Findings from the Paper

- **ImageNet Zero-Shot**: `ViT-L/14@336px` achieves **76.2% top-1** (and **95% top-5**) zero-shot accuracy—matching the original supervised ResNet-50 without using any of ImageNet's 1.28M training examples (up from 11.5% for Visual N-Grams).
- **27-Dataset Evaluation**: Zero-shot CLIP outperforms a supervised linear probe on ResNet-50 features on **16 of 27** datasets, including strong gains on **video action recognition**:
  - **Kinetics-700**: `+14.5%`
  - **UCF101**: `+7.7%`
  - (Attributed to natural language providing verb-level supervision vs. ImageNet's noun-centric labels.)
- **Few-Shot Comparison**: Zero-shot CLIP matches the average performance of a **4-shot** linear probe on the same CLIP feature space across 20 datasets.
- **Distribution Shift Robustness**: Across 7 natural distribution shifts (ImageNetV2, ImageNet-A, ImageNet-R, ObjectNet, ImageNet Sketch, etc.), zero-shot CLIP shrinks the robustness gap by up to **75%**. For example, on ImageNet-A, CLIP scores **77.1%** vs. **2.7%** for ResNet-101 (`+74.4%`).
- **Representation Learning**: Linear-probe `ViT-L/14@336px` outperforms the best prior model by **+2.6%** on Kornblith et al.'s 12 datasets and **+5%** across the broader 27-dataset suite.

---

## 7. Limitations & Direct Implications for This Assessment

The paper documents several weaknesses—alongside structural properties of dual-encoder image-text models—that directly explain the four stages of the AI2SEE Engineering Assessment:

| Limitation | Why It Happens | Assessment Stage |
|---|---|---|
| **Global frame embedding misses small objects** | Whole-frame resizing (e.g., 224×224 or 336×336) compresses small objects into very few patches/pixels. | **Stage 2** — Small objects & interactions |
| **Weak spatial / relational / counting reasoning** | CLIP underperforms on CLEVRCounts (`-18.2%`), KITTI Distance (`-34.0%`), and compositional queries; bag-of-concepts bias hurts object interactions. | **Stage 2** — Small objects & interactions |
| **Cosine similarity scores are uncalibrated** | Cosine similarity measures relative alignment in embedding space, not calibrated probability of presence. Negative/absent queries can still yield relatively high scores with background scenes. | **Stage 3** — Negative queries & rejection |
| **No native temporal / sequence understanding** | Encoding frames independently discards frame order, motion direction, and transitions (e.g., *"opens door then sits down"*). | **Stage 4** — Temporal reasoning & optimization |
| **Compute & scaling constraints** | High-FPS dense indexing and large ViT backbones increase indexing latency and memory footprint. | **Stage 4** — Temporal reasoning & optimization |
| **Prompt sensitivity & bias** | Query phrasing and candidate set design strongly affect scores (paper notes zero-shot biases in Section 5 and sensitivity to phrasing). | **Stages 1–3** — Retrieval & calibration |

---

## 8. Video Retrieval Mental Model (Preparing for Stage 1)

```mermaid
flowchart LR
    V["Input Video"] --> P["Frame Sampling + Timestamp Mapping"]
    P --> IE["CLIP Image Encoder"]
    IE --> N1["L2 Normalize"]
    N1 --> IDX["Searchable Vector Index + Metadata"]
    Q["Natural-Language Query"] --> TE["CLIP Text Encoder"]
    TE --> N2["L2 Normalize"]
    N2 --> SIM["Cosine Similarity Search"]
    IDX --> SIM
    SIM --> OUT["Ranked Timestamps & Frames"]
```

Key design principles carried into Stage 1:
- **Never lose timestamp mapping**: every indexed embedding must remain tied to `(video_id, frame_index, timestamp_sec)`.
- **L2-normalize both modalities** so inner product equals cosine similarity.
- **Treat similarity scores as ranking scores**, not calibrated probabilities.
- **Establish a clean, measurable baseline first** before adding Stage 2–4 complexity.
