# Forward diffusion and model checks

## Tokenizer example

- Sentence: پاکستان کرکٹ ٹیم نے میچ جیت لیا۔ کھلاڑیوں نے بہت محنت کی۔
- Pieces: `▁پاکستان ▁کرکٹ ▁ٹیم ▁نے ▁میچ ▁جیت ▁لیا۔ ▁کھلاڑی وں ▁نے ▁بہت ▁محنت ▁کی ۔ </s>`
- IDs: `[91, 452, 253, 20, 337, 974, 1208, 612, 15, 20, 149, 1779, 6, 38, 2]`

## Masking levels

| m | Corrupted IDs | Pieces | Decoded |
|---:|---|---|---|
| 0% | `[91, 452, 253, 20, 337, 974, 1208, 612, 15, 20, 149, 1779, 6, 38, 2]` | `▁پاکستان ▁کرکٹ ▁ٹیم ▁نے ▁میچ ▁جیت ▁لیا۔ ▁کھلاڑی وں ▁نے ▁بہت ▁محنت ▁کی ۔ </s>` | پاکستان کرکٹ ٹیم نے میچ جیت لیا۔ کھلاڑیوں نے بہت محنت کی۔ |
| 25% | `[91, 2000, 2000, 20, 337, 974, 1208, 612, 15, 20, 149, 1779, 2000, 38, 2]` | `▁پاکستان [MASK] [MASK] ▁نے ▁میچ ▁جیت ▁لیا۔ ▁کھلاڑی وں ▁نے ▁بہت ▁محنت [MASK] ۔ </s>` | پاکستان[MASK][MASK] نے میچ جیت لیا۔ کھلاڑیوں نے بہت محنت[MASK]۔ |
| 50% | `[2000, 452, 2000, 20, 337, 2000, 2000, 2000, 15, 2000, 149, 1779, 2000, 38, 2]` | `[MASK] ▁کرکٹ [MASK] ▁نے ▁میچ [MASK] [MASK] [MASK] وں [MASK] ▁بہت ▁محنت [MASK] ۔ </s>` | [MASK] کرکٹ[MASK] نے میچ[MASK][MASK][MASK]وں[MASK] بہت محنت[MASK]۔ |
| 75% | `[91, 2000, 2000, 20, 2000, 2000, 2000, 2000, 2000, 20, 2000, 2000, 2000, 2000, 2]` | `▁پاکستان [MASK] [MASK] ▁نے [MASK] [MASK] [MASK] [MASK] [MASK] ▁نے [MASK] [MASK] [MASK] [MASK] </s>` | پاکستان[MASK][MASK] نے[MASK][MASK][MASK][MASK][MASK] نے[MASK][MASK][MASK][MASK] |
| 100% | `[2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2]` | `[MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] </s>` | [MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK] |

## Observed masking fraction

269 validation windows, 34,275 normal tokens, 157 protected tokens (70 padding).

| Wanted | Observed | Lowest window | Highest window | Protected tokens changed |
|---:|---:|---:|---:|---:|
| 0% | 0.00% | 0.0% | 0.0% | 0 |
| 25% | 24.90% | 14.1% | 35.9% | 0 |
| 50% | 49.84% | 35.9% | 60.2% | 0 |
| 75% | 75.00% | 61.7% | 85.2% | 0 |
| 100% | 100.00% | 100.0% | 100.0% | 0 |

## Five-token attention matrix (last block, mean of heads)

| | ▁پاکستان | [MASK] | ▁ٹیم | ▁نے | ▁میچ |
|---|---:|---:|---:|---:|---:|
| ▁پاکستان | 0.229 | 0.297 | 0.204 | 0.152 | 0.118 |
| [MASK] | 0.276 | 0.199 | 0.277 | 0.124 | 0.124 |
| ▁ٹیم | 0.178 | 0.259 | 0.224 | 0.182 | 0.157 |
| ▁نے | 0.198 | 0.130 | 0.269 | 0.219 | 0.183 |
| ▁میچ | 0.146 | 0.146 | 0.215 | 0.230 | 0.264 |

Changing token 5 changes the prediction at the masked position 2 (eval mode):

- before: `▁پاکستان [MASK] ▁ٹیم ▁نے ▁میچ` → ▁کرکٹ 0.489, ▁کی 0.211, ▁میں 0.052
- after: `▁پاکستان [MASK] ▁ٹیم ▁نے ▁حکومت` → ▁کرکٹ 0.493, ▁کی 0.207, ▁میں 0.080
- total change in probability: 0.065

## Tensor shapes

- input IDs [B, L] = [32, 128]
- embeddings [B, L, D] = [32, 128, 256]
- logits [B, L, V] = [32, 128, 2001]
