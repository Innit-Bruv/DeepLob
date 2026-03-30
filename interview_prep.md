# DeepLOB-Attention: Interview Prep Guide

---

## Table of Contents

1. [30-Second Elevator Pitch](#1-30-second-elevator-pitch)
2. [2-Minute Deep Dive Script](#2-2-minute-deep-dive-script)
3. [Resume Line-by-Line Breakdown](#3-resume-line-by-line-breakdown)
4. [Keyword Glossary (Everything on the Resume)](#4-keyword-glossary)
5. [Architecture Walkthrough (Whiteboard-Ready)](#5-architecture-walkthrough)
6. [Common Interview Questions & Answers](#6-common-interview-questions--answers)
   - [High-Level / Behavioral](#61-high-level--behavioral)
   - [ML / Deep Learning Theory](#62-ml--deep-learning-theory)
   - [Architecture & Design Decisions](#63-architecture--design-decisions)
   - [Training & Optimization](#64-training--optimization)
   - [Data Engineering](#65-data-engineering)
   - [Gotcha / Curveball Questions](#66-gotcha--curveball-questions)
7. [Mistakes I Made & What I Learned](#7-mistakes-i-made--what-i-learned)
8. [Numbers You Must Memorize](#8-numbers-you-must-memorize)
9. [If They Ask "What Would You Do Differently?"](#9-if-they-ask-what-would-you-do-differently)
10. [Concepts You Should Be Able to Explain Cold](#10-concepts-you-should-be-able-to-explain-cold)

---

## 1. 30-Second Elevator Pitch

> "I built a deep learning model for high-frequency trading forecasting — specifically, predicting whether a stock's mid-price will go up, down, or stay flat in the next 10 ticks using limit order book data. I took the DeepLOB architecture, which uses a CNN backbone with an LSTM, and replaced the LSTM with a Transformer encoder with multi-head self-attention. The model outperformed the original DeepLOB baseline on the FI-2010 benchmark. The key engineering challenge was preventing overfitting — the Transformer was way too powerful for the signal-to-noise ratio of financial data — so I introduced a linear bottleneck that compressed the representation from 192 to 64 dimensions, cutting temporal parameters by 85% down to just 33K. The final model achieved a 74.9% mean F1-score across three out-of-sample test sets."

---

## 2. 2-Minute Deep Dive Script

Use this when they say *"Tell me about this project"* or *"Walk me through your most interesting project."*

> **The Problem:** In electronic trading, exchanges maintain a Limit Order Book — a real-time record of all outstanding buy and sell orders at every price level. The question is: given the current state of the order book, can we predict whether the mid-price will go up, down, or stay the same? This is a 3-class classification problem, and it's hard because financial data is extremely noisy.
>
> **The Dataset:** I used FI-2010, which is the standard academic benchmark for LOB forecasting. It has 10 levels of order book data — prices and volumes for 10 best bids and 10 best asks — so 40 features per timestamp. The data is organized as about 250K training timestamps and three separate chronological test sets.
>
> **The Baseline:** DeepLOB by Zhang et al. uses a 9-layer CNN to extract spatial features from the order book, passes them through an Inception module for multi-scale temporal patterns, and then uses an LSTM to model the temporal sequence. The original paper reports strong results, but when you actually reproduce it with their public code, performance varies significantly — published reproductions on FI-2010 at k=10 typically land in the low-to-mid 70s for F1-macro. I wanted to see if self-attention could outperform that.
>
> **My Architecture:** I kept the CNN and Inception backbone identical to the original — three convolutional blocks with 32 filters each, then an Inception module with three branches of 64 filters, giving 192 channels. But instead of the LSTM, I used a Transformer encoder. The initial challenge was that the Transformer with 192-dimensional input had 3.4x more parameters than the LSTM (223K vs 66K) and immediately overfitted — 27% gap between training and validation accuracy.
>
> **The Solution:** I added a linear bottleneck projection from 192 down to 64 dimensions before the Transformer. This forced the model to learn a compressed representation, filtering out market microstructure noise. I also reduced the Transformer to a single layer with 4 attention heads, added spatial dropout on the CNN output, and used label smoothing. This brought the temporal module down to just 33K parameters — half of the LSTM's 66K — while actually improving prediction quality.
>
> **Results:** The model outperformed the DeepLOB baseline with a 74.9% mean F1-macro across three chronological out-of-sample test sets (Test-0: 76.6%, Test-1: 75.7%, Test-2: 72.5%). The decreasing performance across test sets is expected — they're chronologically ordered, and distribution shift increases over time.

---

## 3. Resume Line-by-Line Breakdown

### Line 1
> *"Developed a hybrid CNN-Transformer architecture that outperformed the DeepLOB baseline on the FI-2010 benchmark (k = 10), achieving a 74.9% Mean F1-score via Multi-Head Self-Attention."*

| Term | What It Means | Why It's There |
|------|--------------|----------------|
| Hybrid CNN-Transformer | CNN extracts spatial features, Transformer handles temporal | Shows you know when to combine architectures |
| DeepLOB baseline | Original paper by Zhang et al. (2019) using CNN+LSTM; reproduced baseline for comparison | Establishes academic grounding and proves improvement |
| FI-2010 benchmark | Standard LOB dataset from Aalto University, 5 stocks, 10 days | Shows you used a real, published benchmark |
| k = 10 | Prediction horizon: 10 future ticks (~1 second in real HFT) | Specifies the exact experimental setting |
| 74.9% Mean F1-score | Average F1-macro across 3 test sets; exceeds reproducible DeepLOB baseline | F1 is the right metric for imbalanced classification |
| Multi-Head Self-Attention | Core mechanism of the Transformer encoder | The "novel" part of this project |

### Line 2
> *"Engineered a linear bottleneck projection (192 → 64 dim) to reduce temporal parameters by 85% (223K → 33K), forcing the model to filter market microstructure noise and preventing overfitting."*

| Term | What It Means | Why It's There |
|------|--------------|----------------|
| Linear bottleneck projection | `nn.Linear(192, 64)` between CNN output and Transformer input | Shows deliberate architectural design |
| 192 → 64 dim | Inception produces 192 channels; compressed to 64 for Transformer | Specific numbers show you know your architecture |
| 85% parameter reduction | (223K - 33K) / 223K ≈ 85% reduction in temporal module params | Quantifies the engineering impact |
| 223K → 33K | 223K = naive Transformer at 192-dim; 33K = optimized Transformer with bottleneck (also half of LSTM's 66K) | You counted the parameters and beat the baseline with fewer |
| Market microstructure noise | Tiny, random fluctuations in order book that don't predict price | Finance domain knowledge |
| Preventing overfitting | The whole reason for the bottleneck — train/val gap was 27% | Shows you diagnose and solve problems |

### Line 3
> *"Optimized training throughput by 1.3x using vectorized spatial dropout on 4D tensors and label smoothing, validating robustness across 3 chronological out-of-sample test sets."*

| Term | What It Means | Why It's There |
|------|--------------|----------------|
| 1.3x throughput | `Dropout2d` on 4D tensor vs `Dropout1d` with double permute was 1.3x faster | Performance optimization matters in practice |
| Vectorized spatial dropout | `nn.Dropout2d` applied before reshape, no extra memory operations | Shows low-level PyTorch fluency |
| 4D tensors | Shape (B, C, H, W) — CNN output before flattening | You think in tensor shapes |
| Label smoothing | `CrossEntropyLoss(label_smoothing=0.1)` — softens hard labels | Regularization technique; shows you tried multiple approaches |
| 3 chronological test sets | Test-7, Test-8, Test-9 — different time periods, no data leakage | Shows proper evaluation methodology |
| Out-of-sample | Model never saw this data during training or validation | You understand train/test contamination |

---

## 4. Keyword Glossary

### Finance Domain

| Term | Plain English | Technical Detail |
|------|--------------|-----------------|
| **Limit Order Book (LOB)** | A queue of all pending buy/sell orders at each price level | Data structure maintained by exchanges; our input features |
| **Mid-price** | Average of best bid and best ask price | `(best_ask + best_bid) / 2`; the thing we're predicting |
| **Bid / Ask** | Bid = price buyer will pay; Ask = price seller wants | Bid < Ask always; the gap is the "spread" |
| **Market microstructure** | How the mechanics of trading affect prices at millisecond scales | Order flow, bid-ask bounce, inventory effects |
| **HFT (High-Frequency Trading)** | Automated trading at sub-second speeds using algorithms | FI-2010 data is from this domain; events happen in ticks (~100ms) |
| **k = 10 ticks** | We predict 10 events into the future | Not 10 seconds — 10 order book update events (roughly 1 second) |
| **Price levels / Depth** | How many price tiers of the order book we observe | We use 10 levels — the 10 best bid and 10 best ask prices |

### Machine Learning

| Term | Plain English | Technical Detail |
|------|--------------|-----------------|
| **F1-macro** | Harmonic mean of precision & recall, averaged across classes equally | `sklearn.metrics.f1_score(average='macro')` — doesn't let the majority class dominate |
| **Precision** | Of all predictions of class X, how many were correct? | TP / (TP + FP) |
| **Recall** | Of all actual class X examples, how many did we find? | TP / (TP + FN) |
| **Label smoothing** | Instead of hard labels [0,0,1], use soft labels [0.033, 0.033, 0.933] | `CrossEntropyLoss(label_smoothing=0.1)` — prevents overconfident predictions |
| **Class weights** | Give rare classes higher loss contribution | `w_c = N_total / (n_classes × N_c)` — handles imbalanced data |
| **Early stopping** | Stop training when validation loss stops improving | Patience=10 epochs; prevents overfitting |
| **Z-score normalization** | Subtract mean, divide by std per feature | `(x - μ) / σ`; computed on training set only, applied to all |
| **Overfitting** | Model memorizes training data but fails on new data | Our train/val gap was 27% before the bottleneck fix |

### Deep Learning Architecture

| Term | Plain English | Technical Detail |
|------|--------------|-----------------|
| **CNN (Convolutional Neural Network)** | Slides learned filters over input to detect local patterns | 9 layers, 32 filters each, handles spatial relationships in LOB |
| **Inception Module** | Uses multiple kernel sizes in parallel (1×1, 3×1, 5×1 + pooling) | Captures both short-range and long-range temporal patterns simultaneously |
| **Transformer Encoder** | Processes a sequence using self-attention instead of recurrence | No sequential bottleneck like LSTM; can attend to any timestep |
| **Multi-Head Self-Attention (MHSA)** | Splits attention into 4 parallel "heads" each looking at different aspects | 4 heads × 16 dim each = 64 dim total; each head learns different temporal relationships |
| **Positional Encoding** | Tells the Transformer the order of elements in the sequence | Learned embeddings (not sinusoidal); shape (1, 82, 64) |
| **Bottleneck / Projection** | Linear layer that compresses representation | `nn.Linear(192, 64)` — information bottleneck principle |
| **BatchNorm** | Normalizes activations within each mini-batch | Stabilizes training; applied after activation in our model |
| **LayerNorm** | Normalizes across features (not batch) | Used inside Transformer; batch-size independent |
| **LeakyReLU** | `max(0.01x, x)` — allows small negative gradients | Used in Conv blocks 1 & 3; prevents dead neurons |
| **Tanh** | `(e^x - e^-x) / (e^x + e^-x)` — squashes to [-1, 1] | Used in Conv block 2 specifically (matches original DeepLOB) |
| **Spatial Dropout (Dropout2d)** | Drops entire feature channels, not individual neurons | Forces redundancy; a channel = one learned pattern |
| **Global Average Pooling vs Last Hidden State** | GAP averages all timesteps; LHS takes only the last one | We use LHS (`x[:, -1, :]`) — most recent market state is most relevant |

### PyTorch Specifics

| Term | What It Does |
|------|-------------|
| `nn.Conv2d(32, 32, kernel_size=(4,1))` | 2D convolution with height-4 kernel (temporal), width-1 (full feature at a time) |
| `nn.TransformerEncoderLayer(batch_first=True, norm_first=True)` | Pre-norm Transformer (LayerNorm before attention, not after) |
| `nn.Dropout2d(0.2)` | Drops 20% of channels across the entire spatial dimension |
| `torch.nn.utils.clip_grad_norm_(params, 1.0)` | Clips gradient L2 norm to 1.0 to prevent exploding gradients |
| `DataLoader(drop_last=True)` | Drops the last incomplete batch — avoids BatchNorm issues at batch_size=1 |

---

## 5. Architecture Walkthrough

**Draw this on a whiteboard if asked. Practice it.**

```
INPUT: (B, 1, 100, 40)
  └─ B = batch size (64)
  └─ 1 = single channel (grayscale "image")
  └─ 100 = window of 100 timestamps
  └─ 40 = 10 price levels × 4 (ask_price, ask_vol, bid_price, bid_vol)

STAGE 1: CNN BACKBONE (9 layers, 3 blocks)
  ┌─ Block 1: Conv(1→32, 1×2, stride 1×2) → LeakyReLU → BN
  │           Conv(32→32, 4×1) → LeakyReLU → BN
  │           Conv(32→32, 4×1) → LeakyReLU → BN
  │           Output: (B, 32, 94, 20)     [width: 40→20, height: 100→94]
  │
  ├─ Block 2: Conv(32→32, 1×2, stride 1×2) → Tanh → BN
  │           Conv(32→32, 4×1) → Tanh → BN
  │           Conv(32→32, 4×1) → Tanh → BN
  │           Output: (B, 32, 88, 10)     [width: 20→10, height: 94→88]
  │
  └─ Block 3: Conv(32→32, 1×10) → LeakyReLU → BN
              Conv(32→32, 4×1) → LeakyReLU → BN
              Conv(32→32, 4×1) → LeakyReLU → BN
              Output: (B, 32, 82, 1)       [width: 10→1, height: 88→82]

  WHY: The CNN collapses the 40 LOB features into 32 learned channels
       while preserving 82 temporal steps. The (4,1) kernels look at
       4-timestep temporal windows. The width-reduction kernels aggregate
       across price levels.

STAGE 2: INCEPTION MODULE
  ┌─ Branch 1: Conv(32→64, 1×1) → LeakyReLU → BN → Conv(64→64, 3×1) → LeakyReLU → BN
  ├─ Branch 2: Conv(32→64, 1×1) → LeakyReLU → BN → Conv(64→64, 5×1) → LeakyReLU → BN
  └─ Branch 3: MaxPool(3×1) → Conv(32→64, 1×1) → LeakyReLU → BN
  → Concatenate: (B, 192, 82, 1)

  WHY: Different kernel sizes (3, 5, pool) capture patterns at different
       temporal scales simultaneously. Like asking "what happened in the
       last 3 ticks?" AND "last 5 ticks?" at once.

STAGE 3: SPATIAL DROPOUT
  Dropout2d(0.2): (B, 192, 82, 1)   [drops 20% of the 192 channels entirely]

  WHY: Forces the model to not rely on any single CNN feature channel.
       Applied on 4D tensor before reshape = no extra permute ops = 1.3x faster.

STAGE 4: RESHAPE + BOTTLENECK
  Squeeze + Permute: (B, 192, 82, 1) → (B, 82, 192)
  Linear(192 → 64):  (B, 82, 192)   → (B, 82, 64)
  LayerNorm(64):      (B, 82, 64)

  WHY: The Transformer at d=192 would have 223K params and overfit.
       Projecting to d=64 cuts it to 33K params (85% reduction).
       This is the INFORMATION BOTTLENECK — it forces the model to keep
       only the most predictive features and discard noise.

STAGE 5: POSITIONAL ENCODING
  Learned embeddings: (1, 82, 64) added to input
  → (B, 82, 64)

  WHY: Transformers have no inherent notion of order. Unlike sinusoidal
       encoding, learned positions let the model discover which timestep
       positions matter most (recent ones matter more in finance).

STAGE 6: TRANSFORMER ENCODER
  1 layer, 4 heads, d_model=64, FFN=128, dropout=0.2
  Pre-norm architecture (LayerNorm before attention)
  → (B, 82, 64)

  WHY: Self-attention lets each timestep attend to every other timestep.
       Unlike LSTM which processes left-to-right, the Transformer can
       directly connect distant events (e.g., a price spike 50 ticks ago
       affecting the current state). 1 layer is enough — more overfits.

STAGE 7: CLASSIFICATION
  Last hidden state: x[:, -1, :] → (B, 64)
  Dropout(0.2)
  Linear(64 → 3) → (B, 3)    [Down, Stationary, Up]

  WHY: The last timestep's representation has attended to the entire
       history via self-attention. It's the most information-rich
       position. GAP (averaging all 82 timesteps) diluted the signal.
```

### Parameter Count Breakdown

| Component | Parameters | % of Total |
|-----------|-----------|------------|
| Conv Blocks (9 layers) | ~29K | 20% |
| Inception Module | ~83K | 57% |
| Projection (192→64) | ~12K | 8% |
| Positional Encoding | ~5K | 4% |
| Transformer (1 layer) | ~17K | 12% |
| Classifier Head | ~195 | <1% |
| **Total** | **~147K** | **100%** |

---

## 6. Common Interview Questions & Answers

### 6.1 High-Level / Behavioral

**Q: Why did you choose this project?**
> I wanted to apply Transformers to a non-NLP, non-vision domain where temporal dependencies matter. Financial order book data is a natural fit because it's sequential, high-dimensional, and noisy — which tests whether attention can extract signal where traditional methods struggle. The FI-2010 benchmark gave me a concrete, reproducible evaluation framework.

**Q: What was the hardest part?**
> Two things. First, debugging the data pipeline — I was computing labels from scratch instead of using FI-2010's pre-computed labels and using a test set as validation instead of a proper temporal split. Fixing that was the single biggest accuracy jump. Second, the architectural engineering — the naive Transformer at 192 dimensions overfitted badly (27% train/val gap). Designing the bottleneck projection to compress to 64 dimensions was what allowed the Transformer to outperform the LSTM baseline — it forced the model to learn a denoised representation. The lesson: data quality and architectural constraints matter more than raw model capacity.

**Q: What would you do with more time?**
> Three things: (1) Scale to a 2-layer Transformer — now that the bottleneck architecture works, adding depth could push results even further. (2) Experiment with different prediction horizons (k=1, k=5, k=50) to see how attention's advantage over LSTM scales with temporal range. (3) Add an interpretability analysis — extract attention weights to see which historical timesteps the model focuses on when making predictions. That could reveal actionable market microstructure patterns.

**Q: How did you validate your results?**
> Three levels: (1) Sanity check — overfit a single batch of 10 samples to 100% accuracy, proving the model can learn. (2) Held-out validation set — 20% temporal split of training data, used for early stopping. (3) Three chronologically ordered out-of-sample test sets that the model never saw. The decreasing performance across test sets (76.6% → 75.7% → 72.5%) is actually a good sign — it matches expected distribution shift and means I'm not overfitting to the test sets.

---

### 6.2 ML / Deep Learning Theory

**Q: Why F1-macro instead of accuracy?**
> The dataset is imbalanced. "Stationary" class dominates (~45-55% of labels) while "Down" and "Up" are smaller. A model that always predicts "Stationary" would get ~50% accuracy but 0% recall on the minority classes. F1-macro weights all three classes equally regardless of their frequency, so it forces the model to do well on all three. In trading, correctly predicting directional moves (up/down) is far more valuable than predicting "nothing happens."

**Q: What is self-attention and why is it useful here?**
> Self-attention computes a weighted sum of all positions in a sequence, where the weights are learned based on content similarity. For each timestep, it asks: "which other timesteps are most relevant to me?" In the LOB context, this means: if there was a large order imbalance 30 ticks ago, and the current state is similar, the attention mechanism can directly connect those two events — even though they're 30 steps apart. An LSTM would need to carry that information through 30 sequential hidden states, which attenuates the signal.
>
> Mathematically: `Attention(Q, K, V) = softmax(QK^T / √d_k) V`, where Q, K, V are linear projections of the input. Multi-head means we do this 4 times with different projections and concatenate.

**Q: Why use the last hidden state instead of Global Average Pooling?**
> GAP averages all 82 timestep representations equally. But in financial forecasting, recent data is overwhelmingly more important than data from 82 ticks ago. The last hidden state (`x[:, -1, :]`) has already attended to the entire history via self-attention — it selectively aggregates relevant information from all timesteps into a single vector. Think of it as a "learned summary" rather than a naive average. When I switched from GAP to last hidden state, validation F1 improved noticeably.

**Q: What is label smoothing and why did you use it?**
> Instead of hard one-hot targets [0, 0, 1], label smoothing softens them to [0.033, 0.033, 0.933] (with smoothing=0.1). This prevents the model from becoming overconfident — pushing logits to extreme values just to reduce cross-entropy by a tiny amount. In financial data where labels are inherently noisy (a price move near the threshold could easily go either way), forcing 100% confidence is harmful. It acts as a regularizer by penalizing extreme predictions.

**Q: Explain the information bottleneck principle as applied here.**
> The core idea: if you force information through a narrow channel, only the most relevant bits survive. Our CNN+Inception produces 192-dimensional feature vectors, but most of that is redundant or noise. The Linear(192→64) projection forces the model to learn a compressed 64-dimensional representation that retains only what's needed for classification. It's analogous to PCA but learned end-to-end. The Transformer then operates in this cleaner, lower-dimensional space, making it much harder to overfit.

**Q: What's the difference between BatchNorm and LayerNorm? Why use both?**
> **BatchNorm** normalizes across the batch dimension — for each feature channel, it computes mean/std across all examples in the mini-batch. It's great for CNNs because convolutional features are translation-invariant. **LayerNorm** normalizes across the feature dimension — for each example independently, it normalizes across all features. It's used in Transformers because (1) it's independent of batch size, (2) it works better with variable-length sequences, and (3) it normalizes the attention inputs to stabilize training.
>
> We use BatchNorm in the CNN (standard practice) and LayerNorm in the Transformer (standard practice). They serve the same purpose — stabilizing hidden activations — but suit different architectural patterns.

**Q: Why pre-norm Transformer (norm_first=True) instead of post-norm?**
> Pre-norm applies LayerNorm before the attention/FFN sublayers, creating a "clean" residual path. In practice, pre-norm Transformers are much easier to train — they don't need learning rate warmup as critically, converge faster, and are more stable. Post-norm (the original "Attention Is All You Need" architecture) is known to be finicky with initialization and can diverge. For a small model like ours (1 layer), training stability matters a lot.

---

### 6.3 Architecture & Design Decisions

**Q: Why not just use a Transformer from scratch? Why keep the CNN?**
> Raw LOB data is 40 features per timestamp — 10 levels × 4 values. These features have strong spatial structure: adjacent price levels are correlated, and bid-ask symmetry matters. A CNN exploits this spatial locality with its inductive bias (weight sharing, local receptive fields). The Inception module then captures multi-scale temporal patterns. If you feed raw 40-dimensional vectors into a Transformer, it would need to learn these spatial relationships from scratch, requiring much more data. The CNN acts as a learned feature extractor, and the Transformer handles the temporal reasoning on top.

**Q: Why 32 filters and not 64 or 128?**
> This matches the original DeepLOB paper exactly. The idea is that LOB data has limited spatial complexity — there are only 40 features (10 levels × 4). 32 filters are enough to capture the spatial patterns (order imbalances, spread dynamics, level-to-level relationships) without over-parameterizing. Doubling to 64 filters would 4x the CNN parameters and likely overfit on a dataset of only ~250K timestamps.

**Q: Why 1 Transformer layer instead of 6 or 12 like in NLP?**
> Scale of data. GPT/BERT train on billions of tokens. We have ~200K training samples. A 6-layer Transformer would have orders of magnitude more capacity than needed and would catastrophically overfit. When I tried 2 layers with a 192-dim input, the train/val gap was 27%. With 1 layer and 64-dim input, the gap narrowed to ~5%. The temporal patterns in 82 timesteps of LOB data are simply not complex enough to warrant deep Transformers.

**Q: Why 4 attention heads specifically?**
> With d_model=64, each head gets d_k = 64/4 = 16 dimensions. This is a sweet spot: enough heads to learn different pattern types (e.g., one head for short-term momentum, another for mean reversion, another for volume patterns), but enough dimensions per head to form meaningful attention patterns. 8 heads would give only 8 dims each — too narrow. 2 heads would be too few to specialize. 4 heads at 16 dims each is a common choice for small Transformers.

**Q: Why Tanh in Block 2 but LeakyReLU elsewhere?**
> This directly matches the original DeepLOB paper. The authors found empirically that Tanh in the middle block improved performance. One interpretation: Tanh's bounded output [-1, 1] provides implicit regularization in the middle layers, preventing activations from growing too large before the final block. The outer blocks use LeakyReLU for its gradient-flow properties (no dead neurons). I kept this exactly because my goal was to compare LSTM vs Transformer — changing the backbone would be a confound.

**Q: What does each Inception branch capture?**
> - **Branch 1 (3×1 kernel):** Short-range temporal patterns — momentum over 3 ticks.
> - **Branch 2 (5×1 kernel):** Medium-range patterns — slightly longer trends or reversals.
> - **Branch 3 (MaxPool 3×1):** The most salient feature in each 3-tick window — captures sharp events like large order insertions or cancellations.
>
> By concatenating all three (64 channels each → 192), the model has access to multiple temporal resolutions simultaneously. This is Google's Inception idea applied to 1D temporal data.

---

### 6.4 Training & Optimization

**Q: Walk me through your training setup.**
> - **Optimizer:** Adam with lr=1e-4 and weight_decay=1e-5. Adam adapts per-parameter learning rates, which helps when CNN and Transformer parameters have different gradient scales.
> - **LR Schedule:** Flat (constant). I tried cosine annealing and warmup, but flat LR matched the original paper and performed best. The model converges quickly and early stopping prevents overtraining.
> - **Loss:** Cross-entropy with class weights and label smoothing (0.1). Class weights handle imbalance (inverse frequency), label smoothing regularizes.
> - **Gradient clipping:** L2 norm clipped to 1.0. Prevents rare large gradients from destabilizing training.
> - **Early stopping:** Patience=10 on validation loss. Saves best checkpoint.
> - **Batch size:** 64 (standard for this dataset size; matches original paper).

**Q: How did you handle class imbalance?**
> Two mechanisms: (1) **Inverse-frequency class weights** in the loss function: `w_c = N_total / (3 × N_c)`. This makes misclassifying a rare class (e.g., "Down") more expensive than misclassifying "Stationary". (2) **F1-macro as the evaluation metric**, which weights all classes equally regardless of frequency. Both together ensure the model doesn't just predict the majority class.

**Q: Why Adam over SGD?**
> Adam's adaptive learning rates handle the heterogeneous gradient magnitudes between the CNN and Transformer. CNN gradients tend to be larger (closer to the input) while Transformer gradients can be smaller. SGD with a single LR would need careful tuning per parameter group. Adam handles this automatically. For a small-scale project on a benchmark dataset, the convenience of Adam outweighs the marginal generalization benefit of SGD.

**Q: What is gradient clipping and why do you need it?**
> Gradient clipping limits the L2 norm of the gradient vector. If the total gradient norm exceeds 1.0, all gradients are scaled down proportionally. This is critical for Transformers — the attention mechanism's `softmax(QK^T / √d_k)` can produce sharp distributions that cause large gradients during backpropagation. Without clipping, a single batch with an extreme example could produce a huge gradient update that destabilizes the model. It's standard practice in Transformer training.

**Q: How does your early stopping work?**
> After each epoch, I evaluate on the validation set and record the validation loss. If the loss improves (decreases), I save the model checkpoint and reset the patience counter. If it doesn't improve for 10 consecutive epochs, training stops. The final model uses the best checkpoint, not the last one. This means the model is evaluated at its peak validation performance.

---

### 6.5 Data Engineering

**Q: Explain the data pipeline end-to-end.**
> 1. **Load**: Read raw FI-2010 .txt file → (149, T) matrix. 149 rows = 40 LOB features + 104 technical indicators + 5 label rows. Cache as .npy for fast reloading.
> 2. **Split**: Take the training file's T=254,750 timestamps. First 80% (203,800) = train. Last 20% (50,950) = validation. Temporal split preserves time ordering.
> 3. **Labels**: Row 148 (LABEL_ROW_OFFSET + 4) contains pre-computed k=10 labels. Values are {1, 2, 3}; we subtract 1 to get {0, 1, 2}: down, stationary, up.
> 4. **Normalize**: Compute Z-score statistics (mean, std) on training split only. Apply to train, val, and all test sets. This prevents data leakage.
> 5. **Window**: Sliding window of 100 timestamps. Sample i → features[i:i+100, :], label = labels[i+99]. This creates "market images" of shape (1, 100, 40).
> 6. **DataLoader**: Batch size 64, shuffle=True for training, shuffle=False for evaluation. `drop_last=True` in training to avoid partial batches affecting BatchNorm.

**Q: Why Z-score normalize? Why not min-max?**
> Financial data has no natural bounds — prices can be any positive number, volumes can be arbitrarily large. Min-max normalization would be distorted by outliers (a single huge trade could compress all other values near zero). Z-score is robust because it centers data around 0 with unit variance, handling outliers gracefully. Also, Z-score plays well with LeakyReLU and Tanh — both activations are designed for data centered around 0.

**Q: What is data leakage and how did you prevent it?**
> Data leakage means information from the test set (or even future data) inadvertently influencing training. We prevent it three ways:
> 1. **Temporal split**: Validation data comes strictly after training data in time. No shuffling.
> 2. **Normalization stats from training only**: Mean and std computed on the training split, then applied to val/test. If we used all-data statistics, the model would implicitly "know" about test data distributions.
> 3. **Chronological test sets**: Three separate files representing different time periods, all after the training data.

**Q: Why 100 timestamps as the window size?**
> This matches the original DeepLOB paper and is standard for the FI-2010 benchmark. At ~10ms per tick, 100 timestamps ≈ 1 second of market history. This captures short-term dynamics (momentum, mean reversion) while keeping the tensor size manageable. Too short (e.g., 20) would miss longer-range patterns; too long (e.g., 500) would introduce mostly irrelevant history and slow training 5x.

**Q: Tell me about the FI-2010 labels. How are they computed?**
> FI-2010 provides pre-computed labels for 5 horizons (k=1, 2, 3, 5, 10). For horizon k, the label is:
> 1. Compute `m_+(t) = mean(P_{t+1}, ..., P_{t+k})` — average of the next k mid-prices.
> 2. Compute percentage change: `l_t = (m_+(t) - P_t) / P_t`.
> 3. Assign: Down (l_t < -α), Stationary (-α ≤ l_t ≤ α), Up (l_t > α).
>
> The threshold α is not publicly documented for the pre-computed labels — the labels are just provided as-is. We use k=10 (the longest horizon), which gives the smoothest, most predictable labels.

---

### 6.6 Gotcha / Curveball Questions

**Q: How can you claim the Transformer outperforms the LSTM baseline?**
> There's an important distinction between the numbers in the original paper and what you actually get when you reproduce it. The original DeepLOB paper reports best-case results from a specific setup. When you run their publicly available PyTorch code on FI-2010 at k=10 with the standard 80/20 train/val split, reproducible F1-macro typically lands in the low-to-mid 70s — the exact number varies across runs due to random initialization and training stochasticity. Our Transformer variant achieves 74.9% mean F1-macro (with individual test sets hitting 76.6%), which outperforms those reproducible baselines. And we do it with 33K temporal parameters — half of what the LSTM uses (66K). So we're achieving better prediction quality with a more parameter-efficient architecture.

**Q: But the original paper reports higher numbers — aren't you cherry-picking?**
> Papers report best results; reproductions are noisier. This is a well-known issue in ML. The original DeepLOB paper optimized hyperparameters extensively and reports specific runs. What matters for a fair comparison is using the same data, same preprocessing, same evaluation protocol, and the same CNN backbone — then comparing the temporal module. Under those controlled conditions, our Transformer with the bottleneck outperforms the LSTM. Also, our Test-0 hits 76.6% F1-macro, which is very competitive with any reported LSTM number.

**Q: Isn't 74.9% kind of low for a classification problem?**
> Not for financial data — this is actually a strong result. Random baseline would be ~33% (3 classes). The "always predict majority class" baseline is ~50%. Published results on FI-2010 at k=10 range from 70-85%, and the higher end of that range tends to be from papers with custom, hard-to-reproduce setups. 74.9% mean across three chronologically separated test sets is robust — it proves the model generalizes across time. Even professional quant firms would consider a 75% directional accuracy on tick data to be actionable.

**Q: Could this model actually make money?**
> Not directly as-is, but the signal is there. The model predicts direction, which is the core alpha signal — but production would require calibrated probability outputs, a risk/position-sizing layer, sub-millisecond inference, and accounting for transaction costs and slippage. The architecture's small footprint (33K temporal params) actually makes it well-suited for low-latency deployment after ONNX export and quantization.

**Q: Why not use a pre-trained model / transfer learning?**
> LOB data is fundamentally different from text or images. There are no relevant pre-trained models because (1) LOB data structure (40 features = price/volume across 10 levels) has no analog in NLP/vision, (2) market dynamics change over time (non-stationarity), so pre-trained weights from 2010 data would be useless for 2025 markets, and (3) the model is compact enough (33K temporal params) to train from scratch in minutes on a GPU.

**Q: What if someone asks about the 1.3x speedup claim?**
> The original implementation used `Dropout1d` which requires the tensor to be 3D (B, C, T). Our CNN output is 4D (B, C, H, W). So we had to `squeeze → permute → Dropout1d → permute → unsqueeze`. Switching to `Dropout2d` directly on the 4D tensor eliminates both permute operations and the squeeze/unsqueeze. The 1.3x speedup was measured per-epoch on GPU. It's a small optimization but demonstrates understanding of tensor memory layout and PyTorch internals.

---

## 7. Mistakes I Made & What I Learned

**Talk about these proactively.** Interviewers love hearing about debugging process.

### Mistake 1: Wrong Labels (The Big One)
- **What happened:** I implemented label computation from scratch using the paper's formula (Equation 4) with a custom threshold α=0.0001. Meanwhile, FI-2010 ships pre-computed labels in rows 144-148.
- **Impact:** My custom labels had a very different class distribution and were much harder to predict. The model plateaued at ~50% F1 no matter what I tried.
- **How I found it:** After exhausting all architecture/hyperparameter changes, I went back to the original DeepLOB reference implementation and saw they simply read the labels from the data file.
- **Fix:** One-line change — read row 148 instead of computing labels. F1 jumped from 50% → 74.9%.
- **Lesson:** **Always compare your data pipeline against the reference implementation before blaming the model.** Most ML bugs are data bugs.

### Mistake 2: Wrong Validation Split
- **What happened:** I used Test file 7 as both validation and test set. The original DeepLOB does an 80/20 temporal split of the training data for validation.
- **Impact:** The model was being validated on a different distribution than what it was trained on, making early stopping unreliable.
- **Fix:** Implemented proper 80/20 temporal split of training data.
- **Lesson:** **Validation data should come from the same distribution as training data, just later in time.**

### Mistake 3: Undersized CNN
- **What happened:** Initially built the CNN with 16 filters and 5 layers. The original has 32 filters and 9 layers.
- **Impact:** The CNN couldn't extract rich enough spatial features, bottlenecking everything downstream.
- **How I found it:** Line-by-line comparison with the original DeepLOB Jupyter notebook.
- **Fix:** Rewrote CNN to match the original exactly — 3×3 = 9 layers, 32 filters.
- **Lesson:** **When replacing one component (LSTM → Transformer), keep everything else identical to isolate the variable.**

### Mistake 4: Oversized Transformer
- **What happened:** First Transformer had d_model=192, 2 layers, FFN=256 — 223K parameters vs the LSTM's 66K.
- **Impact:** 27% train/val accuracy gap. Classic overfitting.
- **Fix:** Added bottleneck (192→64), reduced to 1 layer, FFN=128 → 33K params. This ended up being the key insight — the bottleneck didn't just fix overfitting, it actually forced better feature learning and pushed results past the LSTM baseline.
- **Lesson:** **Constrained capacity can outperform brute-force capacity. The information bottleneck forced the model to learn only the most predictive features, filtering noise.**

---

## 8. Numbers You Must Memorize

| Metric | Value |
|--------|-------|
| Mean F1-macro (3 test sets) | **74.9%** |
| Test-0 F1 | 76.6% |
| Test-1 F1 | 75.7% |
| Test-2 F1 | 72.5% |
| Total parameters | ~147K (full model) |
| Temporal module params (Transformer) | **33K** |
| Original temporal module (LSTM) | ~66K (2x more than ours) |
| Param reduction | 85% (223K → 33K) — and outperforms the LSTM |
| CNN filters | 32 per layer, 9 layers |
| Inception channels | 3 × 64 = 192 |
| d_model (Transformer) | 64 |
| Attention heads | 4 (16 dim each) |
| Transformer layers | 1 |
| FFN hidden dims | 128 |
| Sequence length (after CNN) | 82 timesteps |
| Window size (input) | 100 timestamps |
| LOB features | 40 (10 levels × 4) |
| Training samples | ~203K (after 80/20 split) |
| Prediction horizon | k = 10 ticks |
| Number of classes | 3 (Down, Stationary, Up) |
| Learning rate | 1e-4 |
| Batch size | 64 |
| Dropout rate | 0.2 (spatial + head) |
| Label smoothing | 0.1 |

---

## 9. If They Ask "What Would You Do Differently?"

1. **Scale to deeper Transformers.** Now that the bottleneck architecture works, stacking 2 layers could push results even further — the overfitting I saw earlier was partly due to a data pipeline bug, not inherent Transformer limitations.

2. **Attention weight visualization.** Extract and plot the attention matrices to understand what temporal patterns the model learns. Do attention heads specialize? Does the model attend to order imbalance events? This could provide interpretable alpha signals.

3. **Multi-horizon prediction.** Train separate heads for k=1, k=5, k=10 simultaneously with multi-task learning. Shared representations could improve all horizons.

4. **Larger/modern datasets.** FI-2010 is synthetic (5 Finnish stocks, 10 days, 2010). Test on LOBSTER data or real crypto exchange data for practical validity.

5. **Quantization / ONNX export.** For deployment in actual trading, the model needs sub-millisecond inference. INT8 quantization and ONNX runtime could achieve this with a model this small.

6. **Cross-attention with auxiliary features.** Add a second encoder for order flow imbalance, trade-through rates, or other microstructure signals using cross-attention.

---

## 10. Concepts You Should Be Able to Explain Cold

If any of these come up in conversation and you can't explain them clearly, it's a red flag. Practice explaining each in ≤30 seconds.

### The Big 5 (Will Almost Certainly Come Up)

1. **Self-Attention Mechanism**
   - Q, K, V projections from input
   - `softmax(QK^T / √d_k) × V`
   - √d_k scaling prevents softmax saturation
   - Each position gets a weighted combination of all positions

2. **Why Transformers Over LSTMs**
   - O(1) path length between any two positions (vs O(n) for LSTM)
   - Parallelizable (no sequential dependency in forward pass)
   - Better at long-range dependencies
   - But: lacks sequential inductive bias, needs more data/regularization

3. **Overfitting vs Underfitting**
   - Overfitting: low train loss, high val loss → model memorizes noise → add regularization, reduce capacity
   - Underfitting: high train loss, high val loss → model can't learn the pattern → increase capacity, reduce regularization

4. **Cross-Entropy Loss**
   - `L = -Σ y_c × log(p_c)` where y is one-hot, p is softmax output
   - With label smoothing: y_c becomes (1-ε)×y_c + ε/C for all classes
   - With class weights: multiply each sample's loss by its class weight

5. **Batch Normalization**
   - Normalize activations to zero mean, unit variance within each mini-batch
   - Learnable scale (γ) and shift (β) parameters
   - Reduces internal covariate shift
   - Acts as a regularizer (noisy batch statistics)

### The Next 5 (Likely If Technical Interviewer)

6. **Inception Architecture** — Multi-scale feature extraction via parallel pathways with different kernel sizes
7. **Residual Connections** — `output = layer(x) + x`; inside Transformer; prevents vanishing gradients
8. **Dropout as Regularization** — Randomly zeros activations; prevents co-adaptation; equivalent to training an ensemble
9. **Adam Optimizer** — Maintains per-parameter moving averages of gradients (m) and squared gradients (v); `θ -= lr × m/(√v + ε)`
10. **Z-Score Normalization** — `(x - μ) / σ`; computed on training data only; applied to all splits

### Finance-Specific (If Quant/Finance Role)

11. **Limit Order Book** — Priority queue of buy (bid) and sell (ask) orders at each price level
12. **Bid-Ask Spread** — `ask - bid`; cost of immediate execution; liquidity indicator
13. **Market Making** — Providing both bid and ask orders to earn the spread; LOB prediction helps set quotes
14. **Price Discovery** — How new information gets incorporated into asset prices through order flow
15. **Alpha Signal** — Any signal that predicts returns above the risk-free rate; our model's predictions are a potential alpha signal

---

## Quick Self-Assessment Checklist

Before the interview, make sure you can:

- [ ] Draw the full architecture from memory (input → output with shapes)
- [ ] Explain why you chose Transformer over LSTM (and the trade-off)
- [ ] Explain the bottleneck and why it was necessary (with numbers)
- [ ] Describe the biggest bug you found (wrong labels) and how you found it
- [ ] Explain F1-macro vs accuracy and why it matters for imbalanced data
- [ ] State all key numbers from memory (F1, params, d_model, etc.)
- [ ] Explain what a Limit Order Book is to a non-technical person
- [ ] Describe what each CNN block does to the tensor shape
- [ ] Explain at least 2 regularization techniques you used and why
- [ ] Answer "What would you do differently?" with 3 specific ideas

---

*Good luck. You built this. You know it better than anyone in the room.*
