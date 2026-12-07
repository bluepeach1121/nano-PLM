# nano-PLM

**CMPE 401 project — Fortune Olawale**

A lightweight masked protein language model (PLM) implemented in PyTorch and trained on a subset of UniRef50. The project explores how modern Transformer components and training optimisations can reduce the time required to train a protein language model on a single GPU.

Inspired by the [modded-nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt), the primary experimental objective is to minimise the wall-clock training time required to reach a fixed evaluation loss of **1.86**.

**Best recorded result:** evaluation loss of **1.8491** after **550 steps** and **504.6 seconds (8 min 25 s)**, compared with **2,776.5 seconds (46 min 17 s)** for the initial implementation. This represents an observed **5.50× speedup** (81.83% less elapsed time), subject to the experimental limitations described below.

## Repository structure

| File | Description |
| --- | --- |
| `tokeniser.py` | Fixed amino acid vocabulary, sequence cleaning and tokenisation. |
| `preprocess.py` | Downloads and streams UniRef50 FASTA records into a binary token cache. |
| `data.py` | Memory-mapped dataset access, training batches, MLM masking and deterministic evaluation windows. |
| `orig_model.py` | Initial Transformer implementation using Muon and AdamW. |
| `model.py` | Optimised Transformer using compilation, cached RoPE, QK normalisation, NorMuon and AdamW. |
| `normuon.py` | Optimiser implementation imported from the [official NorMuon repository](https://github.com/zichongli5/NorMuon/blob/main/normuon.py). |

## Dataset and preprocessing

The project uses [UniRef50](https://www.uniprot.org/uniref), a clustered protein sequence dataset. The original project notes report a subset of approximately 11,000 sequences rather than the full dataset. The supplied scripts default to processing up to 10,000 FASTA records if no cache exists; an existing cache is reused. The exact number of accepted sequences, skipped sequences and train/evaluation counts can be found in `dataset_PLM/processed/meta.json`.

The compressed FASTA archive is streamed directly without extracting the entire dataset to disk. The preprocessing pipeline stores residue token IDs as `uint8` in `tokens.bin`, with protein offsets and lengths in `offsets.npy` and `lengths.npy`. A memory-mapped `ProteinCache` retrieves individual protein sequences on demand. This approach was inspired by the binary dataset loading strategy in modded-nanoGPT and adapted for variable-length protein sequences.

The default protein-level split is 95% training and 5% evaluation, generated with seed 42.

### Tokenisation and masked language modelling

The model uses a fixed residue-level vocabulary of 24 tokens: the 20 canonical amino acids, `X`, `[PAD]`, `[MASK]` and `[CLS]`. Rare or ambiguous residue symbols (`B`, `Z`, `J`, `U`, `O`) are mapped to `X`.

Each sequence contains a `[CLS]` token followed by at most 511 residues. Short sequences are padded to 512 tokens; long proteins are randomly cropped during training. For evaluation, long proteins are divided into deterministic sliding windows with stride 256, and masking is seeded by the protein index and window start.

Each eligible residue has a 15% probability of selection for the masked language modelling (MLM) objective. At least one residue is selected in a nonempty example. Selected positions are handled as follows:

- 80%: replace the residue with `[MASK]`.
- 10%: replace it with a random residue token.
- 10%: leave the original residue unchanged.

The model predicts the original residue using context from both directions. Cross-entropy loss and accuracy are computed only at selected MLM positions; other positions have an ignore index of `-100`.

## Model architecture

nano-PLM is a bidirectional Transformer encoder with LLaMA-inspired components (RMSNorm, SwiGLU and rotary positional embeddings). Unlike causal language models, it attends to valid residues on both sides of a masked position.

| Configuration | Value |
| --- | ---: |
| Vocabulary size | 24 |
| Maximum context length | 512 |
| Transformer blocks | 16 |
| Model dimension | 256 |
| Attention heads | 4 |
| Attention head dimension | 64 |
| SwiGLU intermediate dimension | 1,024 |
| Trainable parameters | Approximately 16.8 million |
| Mixed precision | BF16 autocast |
| Maximum training steps | 3,500 |
| Target evaluation loss | 1.86 |
| Hardware | Single NVIDIA A100 (40 GB for the reported OOM run) |
| Original / reduced batch size | 512 / 128 sequences |

The input passes through token embeddings, 16 pre-normalised residual Transformer blocks, a final RMSNorm and an output projection. Each block contains bidirectional self-attention and a SwiGLU feed-forward network. The output consists of MLM logits of shape `[batch, sequence_length, vocabulary_size]`.

### Initial and optimised implementations

| Component | `orig_model.py` | `model.py` |
| --- | --- | --- |
| Bidirectional attention and SDPA | Yes | Yes |
| RMSNorm and SwiGLU | Yes | Yes |
| RoPE | Computed during forward pass | Cached cosine and sine buffers |
| Query/key normalisation | No | Yes |
| `torch.compile` | Disabled | Enabled |
| QKV projection | Separate | Separate |
| Hidden matrix optimiser | Muon | NorMuon |
| Hidden matrix learning rate | 0.001 | 0.02 |
| Hidden matrix weight decay | 0.01 | 0 |
| Other parameters | AdamW | AdamW |
| AdamW learning rate / weight decay | 0.0001 / 0.01 | 0.0001 / 0.01 |

Muon/NorMuon is applied to two-dimensional weight matrices inside the Transformer blocks. AdamW handles embeddings, normalisation parameters and the output projection. Gradients are clipped to a maximum norm of 1.0 before optimiser updates.

## Training optimisations

### 1. Scaled dot-product attention (SDPA)

The initial explicit attention implementation materialised the full attention score matrix. At batch size 512, four heads and context length 512, that matrix alone occupies 2 GiB in FP32. The implementation was replaced with PyTorch's `torch.nn.functional.scaled_dot_product_attention`, which can use memory-efficient fused attention backends when supported. Both baseline and optimised scripts already use SDPA, so its effect is not separately benchmarked in the results below.

### 2. `torch.compile`

PyTorch compilation was enabled to reduce execution overhead and allow graph and kernel optimisations. The compile-only experiment reduced the time to the target loss from 2,776.5 to 1,991.5 seconds, a 28.27% reduction.

### 3. Fused QKV projection (tested, not retained)

The query, key and value projections were combined into a single linear projection to reduce operation overhead. The experiment reportedly increased iterations per second by approximately 6%, but did not reach the target loss within 3,500 steps. Its final evaluation loss was 2.0693, with masked accuracy of 37.67%.

The separate Q, K and V projections were retained in the final implementation. The result shows why iteration throughput alone is not sufficient to evaluate training efficiency. The cause of the poorer convergence was not isolated.

### 4. Cached rotary positional embeddings (RoPE)

Inspired by the rotary implementation in [modded-nanoGPT's optimisation track](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/README.md), the model precomputes cosine and sine tables during construction. Each attention layer slices and reuses the registered buffers instead of rebuilding positional angles and trigonometric values on every forward pass.

With compilation enabled, caching RoPE reduced the recorded time from 1,991.5 to 1,910.2 seconds at the same target-reaching step (2,650), approximately 4.08% less elapsed time.

### 5. Query/key normalisation (QK norm)

RMSNorm is applied to queries and keys per attention head before RoPE and scaled dot-product attention. This is intended to control the scale of attention inputs and improve training behaviour. The combined configuration reached the target in 2,400 steps and 1,834.7 seconds, compared with 2,650 steps and 1,910.2 seconds without QK norm.

### 6. Zero initialisation (tested, not retained)

A zero-initialisation experiment was added to the compiled, cached-RoPE, QK-normalised configuration. Two runs reached the target after 1,847.7 and 1,937.6 seconds respectively. Neither improved on the preceding configuration's observed time of 1,834.7 seconds. Zero initialisation was therefore removed. The exact layers initialised to zero are not documented in the supplied final scripts.

### 7. NorMuon and optimiser hyperparameter changes

The hidden-matrix optimiser was changed from Muon to [NorMuon](https://github.com/zichongli5/NorMuon), which adds neuron-wise second-moment normalisation to Muon-style approximately orthogonalised updates. The single-device implementation in `normuon.py` was imported from the official repository.

The learning rate was also increased from `1e-3` to `0.02` and weight decay reduced from `0.01` to `0`. With compilation, cached RoPE and QK norm retained, this configuration reached the target at step 550 in 504.6 seconds. The result reflects the combined optimiser and hyperparameter changes rather than an isolated NorMuon-only effect.

## Experimental results

The benchmark records elapsed training time until the evaluation loss first reaches 1.86 or lower. The reported times are from the training logs (including evaluation and any compilation work occurring inside the timed loop, excluding dataset download and preprocessing). Runs that did not achieve the target are explicitly marked.

| Experiment | Step | Evaluation loss | Elapsed time (s) | Target reached | Speedup vs. initial |
| --- | ---: | ---: | ---: | :---: | ---: |
| Initial implementation (SDPA) | 2,500 | 1.8526 | 2,776.5 | Yes | 1.00× |
| + `torch.compile` | 2,650 | 1.8452 | 1,991.5 | Yes | 1.39× |
| Compile + fused QKV (not retained) | 3,500 | 2.0693 | 2,488.0 | No | — |
| Compile + cached RoPE | 2,650 | 1.8444 | 1,910.2 | Yes | 1.45× |
| Compile + cached RoPE + QK norm | 2,400 | 1.8590 | 1,834.7 | Yes | 1.51× |
| Above + zero init (run 1) | 2,400 | 1.8566 | 1,847.7 | Yes | 1.50× |
| Above + zero init (run 2) | 2,550 | 1.8543 | 1,937.6 | Yes | 1.43× |
| Compile + cached RoPE + QK norm + NorMuon (LR 0.02, WD 0; no zero init) | **550** | **1.8491** | **504.6** | **Yes** | **5.50×** |

Speedup is calculated as the initial time to target divided by each successful run's time to target. The failed fused-QKV run is excluded from this calculation because its elapsed time is not a time-to-target measurement.

### Additional successful training log

The provided screenshots also document a run that reached the target at step 1,900. Selected evaluation points are shown below. Masked accuracy refers to the fraction of selected MLM positions predicted correctly.

| Step | Evaluation loss | Masked accuracy |
| ---: | ---: | ---: |
| 1,050 | 1.9657 | 40.98% |
| 1,200 | 1.9247 | 42.09% |
| 1,400 | 1.8991 | 42.88% |
| 1,450 | 1.8915 | 43.15% |
| 1,700 | 1.8674 | 43.56% |
| 1,800 | 1.8604 | 44.03% |
| 1,850 | 1.8629 | 43.73% |
| 1,900 | **1.8512** | **44.11%** |

The log reports a time to target of **625.1 seconds (10 min 25 s)**. The exact configuration of this run was not supplied, so it is reported separately rather than assigned to a specific optimisation. The 44.11% accuracy belongs to this run, not necessarily the fastest NorMuon run.

### Key findings

- The fastest recorded configuration reduced elapsed time to the loss target by 81.83% relative to the initial run (5.50× speedup).
- Compilation, cached RoPE and QK norm together reduced the reported time to target by 33.92% before the optimiser change.
- The fused QKV trial improved iteration throughput but failed to achieve the required evaluation loss. Zero initialisation did not improve the observed time to target.
- The NorMuon configuration, together with its revised learning rate and weight decay, yielded the largest observed reduction in required training steps and time.

### Interpretation and limitations

These are recorded exploratory runs, not a statistically controlled benchmark. The original batch size of 512 was reduced to 128 after an out-of-memory error; per-run batch sizes, dataset cache metadata, hardware/software versions and random seeds were not supplied for every experiment. The scripts also use `BATCH_SIZE` for evaluation, so changing it changes the set of windows evaluated when the number of evaluation batches is fixed. Confirm matching evaluation windows and batch configurations before interpreting the speedup as a controlled comparison. Most configurations were not repeated across seeds. The effect of NorMuon is confounded by the learning-rate and weight-decay changes.

## GPU memory constraints

Even with SDPA, the model retains large intermediate activations for backpropagation, especially in the SwiGLU feed-forward layers. A compiled run using batch size 512 exceeded the memory capacity of a 40 GB A100. The failed allocation was a BF16 tensor of shape `[512, 512, 1024]`, requiring 512 MiB for that single tensor. PyTorch reported approximately 38.78 GiB of allocated memory at the time of failure.

Reducing the batch size from **512 to 128** resolved the error. For the same intermediate tensor, the nominal storage falls from 512 MiB to 128 MiB. This is a fourfold reduction for that tensor, not a measured fourfold reduction in total GPU memory. The smaller batch also changes the number of sequences processed per optimiser step; gradient accumulation was not implemented to preserve the original effective batch size.

## Installation and reproduction

Use a CUDA-capable GPU with BF16 support. Install a CUDA-compatible PyTorch build using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). For the baseline, use a PyTorch version that includes `torch.optim.Muon`.

```bash
pip install numpy tqdm
git clone https://github.com/bluepeach1121/nano-PLM.git
cd nano-PLM
```

If using the project branch, select it with `git checkout 401-project` if it is available.

**Before training:** set `BATCH_SIZE = 128` in the script being run. The supplied source snapshot still has `BATCH_SIZE = 512` in both model scripts. The lower batch size is the verified memory workaround; make sure the repository version matches it before running on a 40 GB GPU.

Run the optimised implementation:

```bash
python model.py
```

Run the initial implementation:

```bash
python orig_model.py
```

For Google Colab, use `!python model.py` or `!python orig_model.py` after cloning the repository, installing dependencies and changing into the repository directory. Select a GPU runtime.

The scripts automatically download UniRef50 if the FASTA archive is missing and construct the token cache if necessary. Allow sufficient disk space for the compressed archive and processed files. The download URL points to the current UniRef release, so retain the exact release and processed cache to reproduce a particular experiment.

The default code evaluates five batches every 250 steps. Once evaluation loss falls below 2.0, the interval changes to 50 steps. Training stops after reaching an evaluation loss of 1.86 or after 3,500 steps. Both scripts save model weights and architecture configuration in `protein_mlm(withROPEEEE).pt`; rename or move the checkpoint between runs to avoid overwriting it.

The two supplied model scripts represent the initial and final implementations. Intermediate variants (fused QKV, zero initialisation and other ablations) are documented by their recorded results; exact historical code revisions and full logs would be needed to reproduce each ablation precisely. No pretrained checkpoint is included in the supplied source files.

## Future work

- Implement gradient accumulation to preserve a larger effective batch size while using smaller micro-batches.
- Investigate gradient checkpointing and dynamic padding or length bucketing to reduce activation memory and wasted computation.
- Repeat experiments with fixed seeds, batch sizes and evaluation windows; record peak GPU memory and exact software versions.
- Isolate the effects of NorMuon, learning rate and weight decay through controlled experiments.
- Train on a larger UniRef50 subset and evaluate learned representations on downstream protein tasks.

## References and code attribution

### Primary implementation inspiration

- **[KellerJordan/modded-nanoGPT — NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)**: primary inspiration for the time-to-target benchmark, binary dataset handling and optimisation strategy.
- **[modded-nanoGPT — Track 3: Optimisation README](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/README.md)**: upstream optimisation experiments and documentation.
- **[Track 3 — `train_gpt_simple.py`](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/train_gpt_simple.py)**: the specific implementation referenced in the comments in `model.py` and `orig_model.py`, especially for the partial rotary embedding and tensor arrangement. If the upstream file has moved, consult the Track 3 README and repository history linked above.
- **[Official NorMuon implementation — `normuon.py`](https://github.com/zichongli5/NorMuon/blob/main/normuon.py)**: source of the imported optimiser file used in `model.py`.
- **[KellerJordan/Muon — `muon.py`](https://github.com/KellerJordan/Muon/blob/master/muon.py)**: upstream Muon implementation credited in `normuon.py`, including the Newton–Schulz orthogonalisation routine.

### Architecture and supporting resources

- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — rotary positional embeddings.
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — RMSNorm.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — SwiGLU.
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) — architectural inspiration.
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — bidirectional masked language modelling background.
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) and [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) — APIs used in the implementation.
- [UniRef](https://www.uniprot.org/uniref) — dataset source.

The architecture references above provide technical background; the primary code attribution is to the specific upstream implementations identified in the source comments and original project notes.

## AI assistance disclosure

The project was developed with limited LLM assistance to establish prerequisite theory, identify relevant literature, suggest implementation approaches, review mistakes after functions and classes had been written, and provide debugging and coding-practice guidance. According to the original project notes, the only fully LLM-generated code was test code in a private Colab notebook. The NorMuon implementation was imported from its official repository rather than written for this project. LLM assistance was also used to revise this README and organise the reported experimental results.
