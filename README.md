# nano-PLM

**CMPE 401 Self-defined Project | Fortune Olawale**

A lightweight masked protein language model (PLM) implemented in PyTorch and trained on a subset of UniRef50. Inspired by the [modded-nanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt), the objective is to reduce the training time required to reach an evaluation loss of **1.86** on a single GPU.

The best recorded run reached a loss of **1.8491 in 504.6 seconds (8 min 25 s)**, compared with 2,776.5 seconds (46 min 17 s) for the initial implementation. This is an observed **5.50× speedup**, or an 81.83% reduction in time to target.

## Repository structure

| File | Purpose |
| --- | --- |
| `tokeniser.py` | Protein residue vocabulary and sequence tokenisation. |
| `preprocess.py` | UniRef50 download, FASTA streaming and binary cache creation. |
| `data.py` | Memory-mapped data loading, MLM masking and evaluation batches. |
| `orig_model.py` | Initial model using Muon and AdamW. |
| `model.py` | Optimised model using compilation, cached RoPE, QK norm, NorMuon and AdamW. |
| `normuon.py` | Imported [NorMuon optimiser](https://github.com/zichongli5/NorMuon/blob/main/normuon.py). |

## Dataset and preprocessing

The model uses a subset of [UniRef50](https://www.uniprot.org/uniref). The original project notes report approximately 11,000 protein sequences, while the supplied scripts process up to 10,000 FASTA records when no cache exists. The exact counts are stored in `dataset_PLM/processed/meta.json`. The default protein-level split is 95% training and 5% evaluation (seed 42).

Inspired by modded-nanoGPT's data loading approach, the compressed FASTA file is streamed without decompressing the entire archive to disk. Residue IDs are stored as `uint8` in `tokens.bin`, with offsets and lengths in separate NumPy arrays. `ProteinCache` retrieves sequences on demand using `np.memmap`.

### Tokenisation and MLM

The fixed vocabulary contains 24 tokens: 20 canonical amino acids, `X`, `[PAD]`, `[MASK]` and `[CLS]`. Rare or ambiguous residues (`B/Z/J/U/O`) are mapped to `X`.

Long proteins are randomly cropped during training, with at most 511 residues plus `[CLS]`. Short sequences are padded to 512 tokens. Evaluation uses deterministic sliding windows with stride 256 and seeded masking.

For masked language modelling, each eligible residue has a 15% probability of selection (at least one per nonempty example). Of selected positions:

- 80% are replaced with `[MASK]`.
- 10% are replaced with a random residue.
- 10% are left unchanged.

The model predicts the original residue using bidirectional context. Cross-entropy loss and accuracy are calculated only at selected positions.

## Model architecture

nano-PLM is a bidirectional Transformer with LLaMA-inspired RMSNorm, SwiGLU and rotary positional embeddings (RoPE). It consists of token embeddings, 16 pre-normalised residual Transformer blocks, a final RMSNorm and an MLM output projection.

| Configuration | Value |
| --- | ---: |
| Parameters | Approximately 16.8 million |
| Vocabulary size | 24 |
| Context length | 512 |
| Transformer layers | 16 |
| Model dimension | 256 |
| Attention heads | 4 |
| Head dimension | 64 |
| SwiGLU intermediate dimension | 1,024 |
| Mixed precision | BF16 |
| Batch size (reduced) | 128 |
| Maximum steps | 3,500 |
| Target evaluation loss | 1.86 |
| GPU | Single NVIDIA A100 |

Both implementations use PyTorch scaled dot-product attention (SDPA). The optimised version adds `torch.compile`, cached RoPE and query/key normalisation. Muon or NorMuon updates hidden weight matrices, while AdamW updates embeddings, normalisation parameters and the output projection. AdamW uses a learning rate of `1e-4` and weight decay of `0.01`. Gradient clipping uses a maximum norm of 1.0.

## Training optimisations

1. **SDPA:** Replaced explicit attention score calculations with PyTorch's optimised attention API. Both benchmark implementations already use SDPA.
2. **`torch.compile`:** Reduced execution overhead and enabled graph and kernel optimisations.
3. **Fused QKV (not retained):** Increased iterations per second by approximately 6%, but the model failed to reach the target loss within 3,500 steps. Separate projections were retained.
4. **Cached RoPE:** Precomputed cosine and sine tables during model construction, avoiding repeated trigonometric calculations on each forward pass.
5. **QK normalisation:** Applied RMSNorm to queries and keys before RoPE and attention, reducing the observed steps and time needed to reach the target.
6. **Zero initialisation (not retained):** Two runs did not improve time to target compared with the preceding configuration.
7. **NorMuon:** Replaced Muon with NorMuon for hidden weight matrices, increased its learning rate from `0.001` to `0.02`, and reduced its weight decay from `0.01` to `0`. This combined change gave the largest observed improvement.

## Experimental results

Elapsed times are measured within the training loop, including evaluation and any compilation occurring in that loop, but excluding dataset download and preprocessing. Speedup is calculated relative to the initial time to target.

| Configuration | Step | Eval. loss | Time (s) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Initial implementation (SDPA) | 2,500 | 1.8526 | 2,776.5 | 1.00× |
| + Compile | 2,650 | 1.8452 | 1,991.5 | 1.39× |
| Compile + fused QKV | 3,500 | 2.0693 | 2,488.0 | N/A |
| Compile + cached RoPE | 2,650 | 1.8444 | 1,910.2 | 1.45× |
| Compile + cached RoPE + QK norm | 2,400 | 1.8590 | 1,834.7 | 1.51× |
| Above + zero init (run 1) | 2,400 | 1.8566 | 1,847.7 | 1.50× |
| Above + zero init (run 2) | 2,550 | 1.8543 | 1,937.6 | 1.43× |
| Compile + cached RoPE + QK norm + NorMuon (no zero init) | **550** | **1.8491** | **504.6** | **5.50×** |

Fused QKV did not reach the target and ended with 37.67% masked accuracy, so no time-to-target speedup is calculated. The NorMuon result reflects both the optimiser and its changed hyperparameters, not an isolated optimiser effect.

### Additional training run

The screenshots below document a run reaching the target at step 1,900. Evaluation loss decreased from 1.9657 at step 1,050 to 1.8512 at step 1,900, while masked accuracy increased from 40.98% to 44.11%.

![Training progress from step 1050 to step 1450](images/training-progress.png)

*Evaluation loss and accuracy during training. Evaluation frequency increases from every 250 steps to every 50 steps once loss falls below 2.0.*

![Target reached at step 1900 with evaluation loss 1.8512, accuracy 44.11 percent and elapsed time 625.1 seconds](images/target-reached.png)

*Target reached in 625.1 seconds (10 min 25 s). The exact configuration of this run was not recorded in the supplied results, so it is reported separately from the optimisation benchmark.*

### GPU memory constraints

The original batch size of 512 caused a CUDA out-of-memory error on a 40 GB A100, even with SDPA. A single BF16 intermediate tensor of shape `[512, 512, 1024]` required 512 MiB, and PyTorch had already allocated approximately 38.78 GiB.

Reducing the batch size to **128** resolved the error. The corresponding intermediate tensor requires 128 MiB, although total GPU memory savings were not measured. Gradient accumulation and checkpointing were not implemented.

### Limitations

These are exploratory runs rather than a controlled multi-seed benchmark. Exact per-run batch sizes, software versions and dataset cache metadata were not supplied. Because evaluation uses five batches, changing batch size also changes the evaluation windows included. Confirm matching evaluation conditions before interpreting the observed speedup as a controlled comparison. NorMuon's effect is also confounded by the learning rate and weight decay changes.

## Installation and training

Use a CUDA GPU with BF16 support and install a compatible [PyTorch build](https://pytorch.org/get-started/locally/). The baseline requires a version containing `torch.optim.Muon`.

```bash
pip install numpy tqdm
git clone https://github.com/bluepeach1121/nano-PLM.git
cd nano-PLM
```

If needed, select the project branch with `git checkout 401-project`.

![Repository cloned in Google Colab](images/repository-clone.png)

Set `BATCH_SIZE = 128` in the training script if it still specifies 512.

```bash
python model.py       # Optimised model
python orig_model.py  # Initial model
```

In Google Colab, select a GPU runtime and prefix terminal commands with `!` (use `%cd nano-PLM` to change directory).

The scripts automatically download UniRef50 and create the cache if missing. Allow sufficient disk space and retain the dataset release and cache for reproducibility. Evaluation uses five batches every 250 steps, changing to every 50 steps below loss 2.0. Training stops at loss 1.86 or below, or after 3,500 steps.

Both scripts save weights and configuration to `protein_mlm(withROPEEEE).pt`. Rename the checkpoint between runs to avoid overwriting it. Intermediate experimental variants require their historical code revisions for exact reproduction; no pretrained checkpoint was supplied.

## Future work

- Gradient accumulation, gradient checkpointing and dynamic padding to reduce memory requirements.
- Controlled experiments with fixed batch sizes, evaluation windows and random seeds.
- Separate evaluation of NorMuon, learning rate and weight decay changes.
- Training on more UniRef50 sequences and evaluation on downstream protein tasks.

## References and code attribution

### Primary code sources

- [KellerJordan/modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt): inspiration for the speedrun benchmark, binary data loading and optimisation experiments.
- [modded-nanoGPT Track 3: Optimisation](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/README.md): optimisation documentation.
- [Track 3 `train_gpt_simple.py`](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/train_gpt_simple.py): specific upstream code referenced in both model scripts, particularly the rotary embedding implementation. If the file has moved, consult the repository history.
- [Official NorMuon `normuon.py`](https://github.com/zichongli5/NorMuon/blob/main/normuon.py): imported optimiser implementation.
- [KellerJordan/Muon `muon.py`](https://github.com/KellerJordan/Muon/blob/master/muon.py): upstream Muon code credited in `normuon.py`, including Newton-Schulz orthogonalisation.

### Architecture and supporting resources

- [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864)
- [Root Mean Square Layer Normalization (RMSNorm)](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202)
- [LLaMA](https://arxiv.org/abs/2302.13971)
- [BERT (masked language modelling)](https://arxiv.org/abs/1810.04805)
- PyTorch: [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) and [`torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- [UniRef dataset](https://www.uniprot.org/uniref)

## AI assistance disclosure

LLM assistance was limited to prerequisite theory, relevant literature, implementation guidance, reviewing mistakes after functions and classes were written, and debugging and coding practices. According to the original project notes, the only fully LLM-generated code was test code in a private Colab notebook. NorMuon was imported from its official repository. LLM assistance was also used to revise this README and organise experimental results.
