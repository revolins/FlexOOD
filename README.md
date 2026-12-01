# FLEX: Subgraph Fusion for Generalizing to Out-of-Distribution Links

This repository reproduces the benchmark results of the paper, from released weights or by retraining.

## What is here

| Path | Contents |
|---|---|
| `flex_www/` | The package: data loaders (`data/`), GCN / NCN / Refined-GAE models (`models/`), the training loop (`train.py`), evaluation (`evaluate.py`), FLEX (`flex/`), real ogbl-collab FLEX (`collab/`), and the 16 baselines (`baselines/`). |
| `configs/` | One YAML per table entry, generated from the recorded command of the paper's run. |
| `data_prep/` | Builders for the LPShift splits, the HeaRT negatives and the DBLP split. |
| `tests/` | Equivalence tests: the ported code against the outputs of the paper's runs. |
| `review_weights/`, `review_data/` | Weights and data for the four headline results (see below). |

## Setup

```bash
conda env create -f environment.yml      # Python 3.10, torch 2.7.1 (CUDA 12.6), PyG 2.6.1, ogb 1.3.6
conda activate flex
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9 OPENBLAS_NUM_THREADS=9
```

Data is read from `$FLEX_DATA_ROOT` (default `./data`), with this layout:

```
lpshift/<cell>_hfix_seed1Dataset/    LPShift graph, split and HeaRT negatives
ogb/                                 OGB root (ogbl-collab is downloaded on first use)
Amazon/                              PyG Amazon root (downloaded on first use)
dblp/harness_k1_neg50.npz            leak-free few-shot DBLP split (data_prep/)
dblp/node_types.npy
```

The thread settings matter, every number below was produced with 9 threads.

## Reproducing Results from Weights

The review bundle holds weights for four individual FLEX+GCN results. Each is reported as test mean ± std over 10 seeds; std is the population std (ddof = 0), as in the paper.

| Result | Paper | Command |
|---|---|---|
| ogbl-collab (real temporal shift), Hits@50 | 71.74 ± 0.38 | `python -m flex_www.collab.run --mode weights --weights review_weights/ogbl-collab --inputs review_data/ogbl-collab` |
| PubMed CN↑, Hits@20 | 98.64 ± 0.15 | `FLEX_DATA_ROOT=review_data python -m flex_www.flex.run --config configs/flex/pubmed_CN_0_1_2.yaml --mode weights --ckpt review_weights/pubmed_CN_0_1_2/RSTAR_ISS --ref review_weights/pubmed_CN_0_1_2/RSTAR_ISS/run_record.json` |
| Cora SP↓, Hits@20 | 51.23 ± 2.08 | same, with `cora_SP_026_017_00` and `RSTAR_ISS_SPX_AD` |
| CiteSeer PA↓, Hits@20 | 51.77 ± 2.16 | same, with `citeseer_PA_100_50_0` and `RSTAR_ISS_AD_B` |

Each run loads the encoder and predictor of every seed and evaluates them once. It then refits the FLEX channels, which are deterministic given the training graph, and re-runs the validation picks. It checks that the picks equal the recorded ones and reports the test metric. With `--ref`, it also compares every per-seed value with the recorded run. All four reproduce the paper exactly: every per-seed difference is 0.

Runtime is a few minutes per LPShift cell and about 5 min for ogbl-collab (including the first-time OGB download) on one 24 GB A5000. Evaluation needs a few GB of free GPU memory (PubMed and ogbl-collab need the most). The collab ISS channel must run on a GPU: CPU float32 inference differs in the last bits. Results go to `output/`.

## FLEX+

FLEX+ adds a cutoff channel to a FLEX row. On the FLEX scores, a few dozen stable negatives hold the Hits@50 cutoff in place. FLEX+ rescores only the pairs close to that cutoff, with a discriminator trained on validation pairs near it. Every other pair keeps its FLEX score. Each result is the test metric (Hits@50, or MRR on DBLP), mean ± std over 10 seeds.

| Result (Hits@50 unless noted) | FLEX (base of the FLEX+ read) | FLEX+ (paper) | Command |
|---|---|---|---|
| ogbl-collab | 71.74 ± 0.38 | 73.02 ± 0.31 | `python -m flex_www.collab.run --mode weights --weights review_weights/ogbl-collab --inputs review_data/ogbl-collab --flexplus review_data/ogbl-collab/flexplus.npz` |
| Amazon Photo→Computers | 57.53 | 60.88 ± 2.87 | `python -m flex_www.flex.run --config configs/flex/Photo_to_Computers.yaml --mode weights --ckpt review_weights/Photo_to_Computers/RSTAR_ISS --flexplus review_data/amazon/flexplus_Photo_to_Computers.npz` |
| Amazon Computers→Photo | 71.03 | 73.00 ± 3.30 | same, with `Computers_to_Photo` |
| DBLP (few-shot), MRR | 27.80 | 29.91 ± 0.76 | `python -m flex_www.flex.run --config configs/flex/dblp.yaml --mode weights --ckpt review_weights/dblp/RSTAR_ISS --flexplus review_data/dblp/flexplus_dblp.npz` |

Without `--flexplus`, both entry points produce exactly their usual output. The Amazon FLEX+ base is a rerun of the cell's FLEX row with the recorded configuration, saving the Hits@50 selection state (`review_weights/<cell>/RSTAR_ISS/`). For Computers→Photo it reads 71.03, against 71.05 for the run recorded in `configs/flex/Computers_to_Photo.yaml`.

### ogbl-collab

On ogbl-collab the channel is fused per run:

```
FLEX+_r = S_r + gamma_r * u_r * c_r(pair)          (per run r: 10 GCN seeds x 3 twin seeds)
```

| Piece | What it is |
|---|---|
| locator `t_r, u_r` | Label-free. A pool of 2M uniform non-edges of the test-time graph is scored by the FLEX stack. `t` is the score at rank 50 per 100k, and `u = t -` the score at rank 200 per 100k. Depth is `(S - t) / u`. |
| channel `c_r` | `ramp(depth) * (2q - 1)` on the band `depth >= -2`, and 0 elsewhere. `q` is the rank of `rho - median rho at that depth` among the pool's band entries (`Centre`). |
| `rho` | Sum of two robust-z-scored discriminators trained on validation pairs near the cutoff: 10 cutoff twins (a DiGress graph transformer over the pair's enclosing subgraph, x-free) and 10 boosted-tree models over 52 x-free pair columns plus depth. |
| `gamma_r` | Picked on validation by the FLEX net-repair rule over a non-negative grid, against 10 fresh validation-year draws of 100k non-edges. |

Nothing is fitted or selected on test labels.

The command prints the usual FLEX rows plus `FLEX+` (twin + trees, the paper's row) and its single-model arms `FLEX+|twin` and `FLEX+|trees_depth_input`.

What is frozen and what can be regenerated (`flex_www/collab/flexplus.py`, `configs/collab/flexplus.yaml`):

| | Contents |
|---|---|
| Frozen data, `review_data/ogbl-collab/flexplus.npz` (16 MB, label-free) | Per run: `t`, `u`, and `gamma` (adopted `draws` pick, plus the earlier `adopted` pick for reference). For the 45,781 test pairs inside the band of any run: depth, the tree `rho` and the 10 twin seeds' `rho`. For the 68,745 pool band survivors: depth and `rho`. `flexplus.channels()` rebuilds every arm's channel from these, and `flexplus.fuse()` adds it to the release's own FLEX scores. All other test pairs keep their FLEX score. |
| Weights, `review_weights/ogbl-collab/cutoff_twin/seed<s>.pt` (10 × 3.6 MB) | The 10 validation-trained cutoff twins. |
| Ported, regenerable code | The cutoff-twin model, its subgraph inputs and scoring (`cutoff_twin.py`). Also the locator, depth, ramp, `Centre` rank transform, robust z, tree training rule (`fit_trees`) and the draws-based gamma pick (`draw_pick`). |
| Not shipped (documented only) | The 2M-pair test-time pool scored by the full stack, the 52 x-free pair columns, the validation mining that builds the tree / twin training sets, and the validation draws. These take GPU hours and about 5 GB of intermediate arrays (plus the validation-side FLEX stack). They are frozen here as their outputs. |

`tests/test_flexplus.py` checks the release at the score level against the original pipeline's FLEX+ scores, without labels. Rebuilt channels and fused scores are bit-identical for all three arms and both gamma picks. The ported twin reproduces the original subgraphs exactly and each seed's scores within 1e-5 (observed at most 1e-6, CPU vs. the original GPU run). With `--gpu`, it also checks the end-to-end FLEX base and FLEX+ scores from weights.

### Amazon (Photo→Computers, Computers→Photo)

The base is the cell's FLEX row (`RSTAR_ISS`, Hits@50 selection state). Each seed has its own split, so FLEX+ is deployed per seed `s`: `FLEX+_s = S_s + gamma_s * c_s(pair)` (`flex_www/flex/flexplus.py`, `configs/amazon/flexplus.yaml`).

| Piece | What it is |
|---|---|
| locator `t_s, u_s` | Label-free. A pool of 40 blocks of uniform non-edges of the seed's train graph (each block the size of the validation negatives) is scored by the same FLEX stack. `t` is the pool score at rank 50 × 40, and `u = t -` the score at rank 200 × 40. |
| channel `c_s` | `u * ramp(depth) * (2q - 1)`, the collab `Centre` rank transform on the pool's band, 0 below depth -2. |
| `rho` | 10 depth-input boosted-tree models (seeds 0-9, the collab configuration) over 24 pair columns plus depth. They are fit on all validation positives against pool non-edges, both with depth in [-2, 2). |
| `gamma_s` | The median of the seed's six validation fold picks (the FLEX net-repair rule at K = 20 / 50 against 10 fresh validation draws). |

| | Contents |
|---|---|
| Frozen data, `review_data/amazon/flexplus_<cell>.npz` (2.8 / 1.5 MB, label-free) | Per seed: `gamma`, `t`, `u`, and the test pairs inside the band (depth >= -2) with their `c`. `c` is 0 on every other test pair. |
| Weights, `review_weights/<cell>/RSTAR_ISS/seed<s>_*.pt` (36 / 43 MB) | The FLEX encoder and predictor states the read's base scores came from. |
| Ported, regenerable code | `locate`, `fit_deploy_trees` and `deploy_channel` (reusing the collab `Centre` and tree rule). `flex_test_scores` gives the FLEX test scores from the weights without computing any metric. |
| Not shipped (documented only) | The validation mining (the pool and the draws scored by the FLEX stack, with their 24 columns) and the validation fold picks. They are frozen here as `t`, `u`, `gamma` and `c`. |

`tests/test_flexplus_amazon.py` checks the release at the score level without labels. Frozen fusion on the original base is bit-identical for every seed. The deploy trees refit from the validation band rows reproduce `c` bit-identically for all 20 seeds. With `--slow`, it checks the release's own FLEX test scores (CPU, from the shipped weights) against the original base. AMAZON_BASE_RESULT

### DBLP (few-shot)

The base is the DBLP FLEX row (`RSTAR_ISS`, `g = [0, 0, 1]`, MRR selection state). Each test query is an author with its positive paper and 50 negatives. FLEX+ adds a pair-only reranker on the candidates near the top of each query: `FLEX+_s = S_s + gamma * u_s * w * c` (`flex_www/flex/flexplus.py`, `configs/dblp/flexplus.yaml`).

| Piece | What it is |
|---|---|
| `u_s` | The median over validation queries of the gap between the top-1 and the top-5 negative fused score. |
| `c` | `2 ECDF - 1` of a boosted-tree logit (seed `s`, 24 pair columns only). The model is fit on all contested validation rows: each query's positive vs its negatives with `S >= S_pos - u`. The ECDF is over the contested negatives. |
| `w` | `clip((S - (T - 2u)) / u, 0, 1)`, where `T` is the query's top fused score (label-free). |
| `gamma` | 2.0, the median of the author-grouped validation fold picks. |

| | Contents |
|---|---|
| Frozen data, `review_data/dblp/flexplus_dblp.npz` (19 MB, label-free) | Per seed: `gamma`, `u`, and in the release's own test layout (`test_pos`, then `test_neg`), the pairs with `w > 0` and their term `gamma u w c`. Also the sha256 of that pair list. |
| Weights, `review_weights/dblp/RSTAR_ISS/seed<s>_*.pt` (103 MB) | The FLEX encoder and predictor states the read's base scores came from. |
| Ported, regenerable code | `dblp_u`, `dblp_fit` and `dblp_channel`, from the validation fused scores and pair columns. Those inputs are not shipped. |

`tests/test_flexplus_dblp.py`: frozen fusion on the original base is bit-identical for every seed. The reranker refit from the validation rows reproduces `u`, `c`, `w` and the term bit-identically (seed 1). With `--slow`, it compares the release's own FLEX test scores (CPU) with the original base. The original base came from a GPU run, and the CPU scores differ from it by at most 2e-5 (float noise; the test tolerance is 1e-4).

## Retrain

Every table entry has a config.

```bash
# FLEX+GCN, any of the 27 LPShift / DBLP / Amazon cells
python -m flex_www.flex.run --config configs/flex/<cell>.yaml --mode train --out output/flex

# a baseline (16 methods: ERM, IRM, VREx, GroupDRO, DANN, CORAL, SRGNN, EERM, CIGA, GALA, GIGraph, VGAE, SIGVAE, CFLP,
# gMPNN, AA-DC)
python -m flex_www.baselines.run --config configs/baselines/<method>/<cell>.yaml --mode train

# NCN / Refined-GAE backbones and their +FLEX rows (DBLP, Amazon)
python -m flex_www.baselines.run --config configs/backbones/<NCN|RGAE>/<cell>.yaml --mode train
python -m flex_www.flex.run      --config configs/backbones/<NCN|RGAE>_FLEX/<cell>.yaml --mode train

# real ogbl-collab: retrains the 20 ISS models; the GCN checkpoints, R* models and DiGress twin scores stay fixed
python -m flex_www.collab.run --mode train --weights review_weights/ogbl-collab --inputs review_data/ogbl-collab
```

Cross-domain Amazon cells (`Photo_to_Computers`, `Computers_to_Photo`) warm-start from a source-domain GCN; pass `--warm_start_dir`.

### Expected agreement with the paper

| What | Agreement |
|---|---|
| FLEX+GCN, 27 non-collab cells | The released code reproduces paper results exactly from trained weights, the training loop matches the original epoch by epoch on the cells checked (GCN and replay-augmented training), on the same GPU type (A5000). |
| Baselines | Training is bit-identical epoch by epoch for every method except EERM. EERM's graph editor samples with CUDA `torch.multinomial`, which is not deterministic, so its retrained numbers vary between runs (a 3-seed retrain gave 62.29 ± 2.58 vs. 64.04 ± 2.80). Ten DBLP baselines were trained on a different GPU type, and their training curves differ from an A5000 run in the floating-point noise. |
| Real ogbl-collab, train mode | 71.72 ± 0.40 vs. 71.74. The ISS feature selection in the original runs used sklearn's unseeded default (`random_state=None`). |

Other GPU types can change results at float precision.

## Tests

```bash
export FLEX_REF=<directory holding the paper's run outputs>   # needed only by the equivalence tests
pytest tests/ -q                       # CPU tests (~3 h, mostly the six ogbl-collab fusion replays)
pytest tests/ -q -k "not ogbl-collab"  # CPU tests, skipping every ogbl-collab test (minutes)
pytest tests/ -q --gpu --slow          # everything
```

## What FLEX is, in code

`flex_www/flex/` implements FLEX on top of a trained backbone (GCN, NCN or Refined-GAE):

| Module | What it implements |
|---|---|
| `features.py` | Pair features of the training graph (common-neighbour, Adamic-Adar, walk counts, degrees, shortest-path classes) and the shift-axis environments. |
| `channels.py` | The fused channels: ACT (activity), REL (relation model fitted on the training graph), ISS (invariant stability selection over shift-axis environments, then an MLP), and the optional AA-DC channel. |
| `replay.py` | Replay auxiliary loss on edited real subgraphs, and direction-aware epoch selection, used in ablation experiments. |
| `fusion.py` | Validation picking of the channel weights, the guard / gated stage (`_G`) and the joint base stage (`_B`). |
| `inject.py` | Proposer links injected into the input graph (used by the backbone+FLEX rows on DBLP). |
| `direction.py` | The validation direction fold for each LPShift shift (CN / PA / SP, up or down). |

Each cell's variant is the `variant` field of its config.

## License

MIT (see `LICENSE`). `flex_www/flex/aadc.py` contains functions copied from the AA-DC reference implementation (MIT; `third_party/AA-DC_LICENSE`). `flex_www/collab/cutoff_twin.py` contains the graph transformer ported from DiGress (MIT; `third_party/DiGress_LICENSE`).
