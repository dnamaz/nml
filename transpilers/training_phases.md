# Focused Training Phases

Each phase targets a specific opcode group with 20-30 execution-verified training pairs.
Train each phase as a short LoRA pass (500 steps) and eval before moving to the next.

---

## Phase 1: Scalar Operations + Preprocessing
**Opcodes:** SADD, SSUB, SCLR, SDIV, RDUC, CLMP
**Why:** SADD/SCLR consistently fail in eval. These are data preprocessing essentials.

**Scenarios:**
1. Center sensor data: SADD bias offset, SSUB mean removal
2. Normalize features: RDUC to compute mean, SSUB to center, SCLR to scale
3. Clamp motor commands: CLMP between -1.0 and 1.0
4. Scale learning rate: SCLR gradient by learning rate
5. Compute per-employee tax rate: SDIV total_tax by gross_pay
6. Discount pricing: SCLR price by 0.85 (15% discount)
7. Temperature conversion: SCLR celsius by 1.8, SADD result by 32
8. Min-max normalize: SSUB min, SDIV by range
9. Reduce batch to mean loss: RDUC over batch dimension
10. Clip outlier predictions: CLMP between 0 and 1

---

## Phase 2: Transformer Pipeline
**Opcodes:** ATTN, NORM, EMBD, GELU, MMUL, MADD
**Why:** ATTN/NORM grammar regressed in r5. Transformers are core to NLP tasks.

**Scenarios:**
1. Encoder block: ATTN + residual + NORM + FFN(GELU)
2. Embedding + positional: EMBD lookup, MADD positional encoding
3. Self-attention: MMUL for Q/K/V projections, ATTN
4. Decoder block: masked ATTN + cross-ATTN + NORM + FFN
5. LayerNorm + GELU + linear projection (FFN sublayer)
6. Multi-layer encoder: 2 stacked encoder blocks
7. Sentiment classifier: EMBD + ATTN + NORM + MMUL + SOFT
8. Token embedding with scaling: EMBD + SCLR by sqrt(d_model)
9. Pre-norm transformer: NORM before ATTN (not after)
10. Cross-attention: separate Q from encoder, K/V from decoder

---

## Phase 3: Vision Pipeline
**Opcodes:** CONV, POOL, PADZ, UPSC, RSHP, BN
**Why:** PADZ grammar regressed. Vision pipelines need CONV+POOL+flatten+classify.

**Scenarios:**
1. Feature extraction: PADZ + CONV + POOL + RELU
2. Image classifier: CONV + POOL + RSHP(flatten) + MMUL + SOFT
3. Autoencoder: CONV + POOL (encode) + UPSC + CONV (decode)
4. BN after conv: CONV + BN + RELU + POOL
5. Multi-scale features: two CONV layers with different kernel sizes
6. Object detection head: CONV + RELU + CONV + SIGM (confidence)
7. Residual conv block: CONV + BN + RELU + CONV + residual add
8. Depthwise separable: CONV(groups) + CONV(1x1)
9. Denoising: PADZ + CONV + RELU + CONV (skip connection)
10. Pooling variants: POOL with different sizes and strides

---

## Phase 4: Threshold & Control Flow
**Opcodes:** CMPI, CMPF, JMPT, JMPF, JUMP, WHER, CMPR, LOOP, ENDP
**Why:** JUMP consistently fails. WHER/CMPR grammar regressed. Control flow is essential.

**Scenarios:**
1. Binary decision: CMPI score > 0.5, JMPF to safe, LEAF flag
2. Early stopping: CMPI loss < threshold, JMPT to exit
3. Top-k filter: CMPR mask, WHER to keep top predictions
4. Confidence gate: WHER to zero out predictions below 0.3
5. Multi-class argmax: CMPI loop to find max index
6. Gradient clipping: CLMP gradients, CMPI to check overflow
7. Tax bracket cascade: CMPF income > bracket, JMPF to next
8. Training loop with eval: LOOP, train, CMPI every N steps
9. Conditional branch: CMP two values, JMPT if greater
10. Skip connection gate: CMPI flag, JMPF to skip residual add

---

## Phase 5: Training Pipelines (Manual)
**Opcodes:** LOOP, ENDP, MMUL, MADD, RELU/SIGM, LOSS, BKWD, WUPD, BN, DROP
**Why:** Full training pipeline prompt consistently partial. Dense MLP fails.

**Scenarios:**
1. 2-layer MLP: LOOP, forward(MMUL+MADD+RELU), LOSS, BKWD, WUPD, ENDP
2. 3-layer with BN+DROP: add BN after each layer, DROP before output
3. CNN training: CONV + POOL + RELU + MMUL + LOSS + CONVBK + WUPD
4. Binary classifier: sigmoid output, cross-entropy loss
5. Regression: linear output, MSE loss
6. Multi-class: softmax output, cross-entropy loss
7. Custom LR schedule: SCLR learning rate down each epoch
8. Momentum update: accumulate gradients with TACC
9. Batch training: LOOP over batches, accumulate loss
10. Fine-tuning: load pretrained weights, train last layer only

---

## Phase 6: Config-Driven Training
**Opcodes:** TRAIN, INFER, TLOG, WDECAY, ALLC
**Why:** TRAIN+INFER still inconsistent. This is the modern pattern.

**Scenarios:**
1. Basic TRAIN+INFER: load RV/RU from data, train, infer
2. TRAIN with TLOG: set logging interval before training
3. TRAIN with WDECAY: weight decay on all layers
4. Full pipeline: TLOG + WDECAY + TRAIN + INFER
5. ALLC inline config: ALLC RV [5] 2,8,0,1,0 + ALLC RU [6] ...
6. Fraud detection: TRAIN + INFER + CMPI threshold
7. Customer churn: TRAIN + INFER + SIGM + ST
8. House price: TRAIN + INFER (regression, no sigmoid)
9. Multi-class: TRAIN + INFER + SOFT
10. Transfer learning: load weights, TRAIN (short), INFER

---

## Phase 7: M2M & System
**Opcodes:** META, FRAG, ENDF, LINK, SIGN, VRFY, SYS, SYNC, GATH, SCAT, PROJ, DIST
**Why:** SYS/SYNC grammar fails. M2M is solid but needs reinforcement.

**Scenarios:**
1. Reusable linear fragment: FRAG + MMUL+MADD+RELU + ENDF + LINK
2. Model metadata: META name, version, author
3. Signed deployment: SIGN + VRFY before execution
4. Debug print: SYS to print intermediate values
5. Embedding lookup: GATH from table by indices
6. Cosine similarity: PROJ + DIST
7. Barrier sync: SYNC between stages
8. Multi-fragment program: 3 FRAGs linked in sequence
9. Scatter update: GATH, modify, SCAT back
10. VOTE consensus: multiple model outputs combined

---

## Training Strategy

For each phase:
1. Generate 20-30 pairs with execution-verified code + matching data files
2. Add to training data
3. Train 500 steps from latest best model
4. Eval against 92-prompt suite
5. If improved or stable: keep as new base, move to next phase
6. If regressed: discard, adjust pairs, retry

This gives us 7 phases × 500 steps = 3,500 total steps, ~4-5 hours.
Each phase can be evaluated independently before committing.
