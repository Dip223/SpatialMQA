# SpatialMQA Reproduction (CSE465 Pattern Recognition, NSU)

We reproduce the benchmark results of **"Can Multimodal Large Language Models Understand Spatial Relations?"** (SpatialMQA, ACL 2025, [arXiv:2505.19015](https://arxiv.org/abs/2505.19015)) on the full test set.

- Authors' code: <https://github.com/ziyan-xiaoyu/SpatialMQA>
- Dataset: [`liuziyan/SpatialMQA`](https://huggingface.co/datasets/liuziyan/SpatialMQA) on Hugging Face. It has 3,780 train, 536 validation and 1,076 test multiple-choice questions, with six possible answers: *left of, right of, in front of, behind, on/above, below*. All images come from COCO test2017.
- Hardware: free Kaggle GPU notebooks (Tesla T4).

## Team

| Member | Model | Folder |
|---|---|---|
| Member 1: Mehedi Hasan Dip | BLIP-vqa-base (direct, full fine-tune, LoRA) | [`member1_dip_blip/`](member1_dip_blip/) |
| Member 2 | InstructBLIP | to be added |
| Member 3 | SpaceLLaVA | to be added |

---

## Member 1: BLIP-vqa-base

### Results on the test set (1,076 questions)

P, R and F1 are macro-averaged over the six answer classes, and Acc is accuracy. All values are in %.

| Setting | | P | R | F1 | Acc |
|---|---|---:|---:|---:|---:|
| **B0. Direct** (zero-shot, no training) | Ours | **34.42** | **26.93** | **30.22** | **31.60** |
| | Paper | 32.92 | 20.86 | 25.54 | 26.49 |
| | Difference | +1.50 | +6.07 | +4.68 | +5.11 |
| **B1. Full fine-tune** (30 epochs) | Ours | **41.50** | **35.75** | **38.41** | **34.85** |
| | Paper | 48.12 | 31.48 | 38.06 | 33.64 |
| | Difference | −6.62 | +4.27 | +0.35 | +1.21 |
| **B2. LoRA** (final setting, v3) | Ours | **31.98** | **28.81** | **30.31** | **32.99** |
| | Paper | no BLIP + LoRA row in the paper | | | |

- Fine-tuning improved accuracy by **+3.25 points** over direct (31.60 → 34.85) and F1 by **+8.19 points** (30.22 → 38.41).
- LoRA (v3) is **+1.39 Acc** above direct and **−1.86 Acc** below full fine-tune. With 1,076 test questions, accuracy has a natural spread of about ±1.4 points, so the gain of LoRA over direct is within that spread. Its F1 (30.31) is equal to direct (30.22).
- The paper reports LoRA only for BLIP2, InstructBLIP and SpaceLLaVA, so B2 is compared with our own B0 and B1.

---

### B1. Full fine-tune

#### Training settings

These are the same hyperparameters as the authors' script [`Code/finetune/blip-vqa-base.py`](https://github.com/ziyan-xiaoyu/SpatialMQA/blob/master/Code/finetune/blip-vqa-base.py).

| Setting | Value |
|---|---|
| Base model | `Salesforce/blip-vqa-base` (all weights trained) |
| Optimizer | AdamW, learning rate 6e-7 |
| LR schedule | ExponentialLR, gamma 0.9 (LR × 0.9 after every epoch) |
| Batch size | 8, with gradient accumulation 2 (effective batch 16) |
| Epochs | 30 (early-stopping patience 5) |
| Precision | mixed precision (fp16 autocast) during training; saved model is float32 |
| Answer length | 8 tokens (padded) |
| Shuffle / seed | no shuffle, `torch.manual_seed(42)` |
| Model selection | keep the epoch with the lowest validation loss |
| Training time | about 2 h 47 min in total (10,037 s). Epoch 1 took about 22 min because the COCO images were downloaded and cached; every later epoch took about 5 min. |

#### Loss

![Train and validation loss per epoch](member1_dip_blip/full_finetune/loss_curve.png)

| | Train loss | Validation loss |
|---|---:|---:|
| Epoch 1 | 6.4542 | 6.2250 |
| Epoch 5 | 5.2931 | 5.1124 |
| Epoch 10 | 4.3426 | 4.3050 |
| Epoch 20 | 3.7740 | 3.7860 |
| **Epoch 30 (best)** | **3.5906** | **3.6194** |
| Total drop | −44.4% | −41.9% |

<details>
<summary>All 30 epochs</summary>

| Epoch | Train loss | Validation loss | Learning rate |
|---:|---:|---:|---:|
| 1 | 6.4542 | 6.2250 | 6.00e-07 |
| 2 | 6.1995 | 6.1807 | 5.40e-07 |
| 3 | 6.1630 | 6.1491 | 4.86e-07 |
| 4 | 5.9105 | 5.5173 | 4.37e-07 |
| 5 | 5.2931 | 5.1124 | 3.94e-07 |
| 6 | 4.9745 | 4.8596 | 3.54e-07 |
| 7 | 4.7563 | 4.6740 | 3.19e-07 |
| 8 | 4.5896 | 4.5268 | 2.87e-07 |
| 9 | 4.4549 | 4.4063 | 2.58e-07 |
| 10 | 4.3426 | 4.3050 | 2.32e-07 |
| 11 | 4.2471 | 4.2182 | 2.09e-07 |
| 12 | 4.1648 | 4.1432 | 1.88e-07 |
| 13 | 4.0930 | 4.0772 | 1.69e-07 |
| 14 | 4.0297 | 4.0197 | 1.53e-07 |
| 15 | 3.9739 | 3.9688 | 1.37e-07 |
| 16 | 3.9244 | 3.9236 | 1.24e-07 |
| 17 | 3.8803 | 3.8831 | 1.11e-07 |
| 18 | 3.8408 | 3.8470 | 1.00e-07 |
| 19 | 3.8056 | 3.8149 | 9.01e-08 |
| 20 | 3.7740 | 3.7860 | 8.11e-08 |
| 21 | 3.7457 | 3.7601 | 7.29e-08 |
| 22 | 3.7202 | 3.7371 | 6.57e-08 |
| 23 | 3.6974 | 3.7163 | 5.91e-08 |
| 24 | 3.6769 | 3.6975 | 5.32e-08 |
| 25 | 3.6584 | 3.6808 | 4.79e-08 |
| 26 | 3.6418 | 3.6657 | 4.31e-08 |
| 27 | 3.6270 | 3.6524 | 3.88e-08 |
| 28 | 3.6136 | 3.6402 | 3.49e-08 |
| 29 | 3.6015 | 3.6291 | 3.14e-08 |
| 30 | 3.5906 | 3.6194 | 2.83e-08 |

</details>

#### What the loss shows

1. **Best model = epoch 30.** Validation loss went down in every one of the 30 epochs, so early stopping never triggered.
2. **No overfitting.** Train and validation loss stay very close the whole time (gap at epoch 30: 0.03).
3. **Training had not fully converged.** Validation loss was still falling at the end (about −0.01 per epoch). We kept 30 epochs to stay the same as the paper.
4. **Loss is not accuracy.** The loss is the text decoder's cross-entropy on the answer tokens. Accuracy and P/R/F1 are measured separately on the test set.

---

### B2. LoRA

LoRA keeps the original BLIP weights frozen and trains only small extra matrices (adapters) added inside the layers. Notebook: [`member1_dip_blip/lora/spatialmqa_BLIP_lora.ipynb`](member1_dip_blip/lora/). Training is the same as B1 (batch 8, accumulation 2, up to 30 epochs, patience 5, LR × 0.9 per epoch, no shuffle, seed 42). LoRA rank r = 16, alpha 32, dropout 0.05. Questions are cut at 64 tokens, so no question is shortened (B1 used 32).

We ran LoRA three times. We changed only two settings between runs: the learning rate and which layers get LoRA. The settings of each run were chosen after looking at the previous run's results.

| Run | LR | LoRA layers | Trainable parameters | Best val loss (epoch) | Stopped at | P | R | F1 | Acc |
|---|---|---|---|---|---|---:|---:|---:|---:|
| v1 | 1e-4 | query, key | 2.9 M (0.81%) | 5.5412 (30) | epoch 30 | 31.66 | 36.21 | 33.78 | 28.16 |
| v2 | 3e-4 | query, key, value | 4.1 M (1.13%) | 5.1911 (3) | early stop, epoch 9 | 48.00 | 22.59 | 30.73 | 29.93 |
| **v3** | **1e-4** | **all attention, projection, dense, fc1, fc2** | **10.1 M (2.71%)** | **5.0826 (2)** | **early stop, epoch 8** | **31.98** | **28.81** | **30.31** | **32.99** |

- **v1 under-learned.** The LR kept shrinking (×0.9 each epoch) and the loss flattened near 5.54.
- **v2 over-fitted.** Validation loss was best at epoch 3 and then rose while training loss kept falling.
- **v3 is our final B2.** It also over-fits after epoch 2 (validation loss 5.08 → 5.24 by epoch 8 while training loss kept falling), so the saved adapter is the one from epoch 2.
- **LoRA's loss stays far above full fine-tune's** (best validation loss 5.08 vs 3.62). We have not tested why. One possible reason is that LoRA adapters cannot change the decoder's output layer as freely as full fine-tuning can. This is a guess.

#### v3 loss

![LoRA v3 loss](member1_dip_blip/lora/loss_curve_lora.png)

| Epoch | Train loss | Validation loss | LR |
|---:|---:|---:|---:|
| 1 | 5.9704 | 5.2070 | 1.00e-04 |
| **2** | **5.1172** | **5.0826** | **9.00e-05** |
| 3 | 5.0488 | 5.0934 | 8.10e-05 |
| 4 | 5.0132 | 5.0952 | 7.29e-05 |
| 5 | 4.9868 | 5.1098 | 6.56e-05 |
| 6 | 4.9705 | 5.1382 | 5.90e-05 |
| 7 | 4.9504 | 5.2067 | 5.31e-05 |
| 8 | 4.9351 | 5.2400 | 4.78e-05 |

#### What the v3 predictions show

We analysed `pred_blip_lora.jsonl` (v3).

**1. The model says "right of" almost all the time.** It answered "right of" for 787 of 1,076 questions (73%), while the true answer is "right of" only 296 times (27.5%). A model that always answers "right of" would score 27.5% accuracy, so v3's 32.99% is only a little above that.

| True answer | Questions | Correct | Recall |
|---|---:|---:|---:|
| right of | 296 | 250 | 84.5% |
| below | 89 | 53 | 59.6% |
| in front of | 161 | 25 | 15.5% |
| behind | 151 | 12 | 7.9% |
| left of | 279 | 15 | 5.4% |
| on/above | 100 | 0 | 0.0% |

**2. Left and right are mixed up.** Of the 279 questions whose true answer is "left of", the model answered "right of" for 237. Left and right are the cases where the viewpoint matters, so this is the kind of error SpatialMQA is meant to expose.

**3. Accuracy by question type and by direction** (same breakdown as Table 5 of the paper; the question type is found with a keyword rule on the question text, so it is approximate; the rule gives 451 / 593 / 32 questions for Q1 / Q2 / Q3):

| | Q1 (outside the image) | Q2 (first person) | Q3 (third person) | Ax (left/right) | Ay (front/behind) | Az (on/above, below) |
|---|---:|---:|---:|---:|---:|---:|
| Questions | 451 | 593 | 32 | 575 | 312 | 189 |
| LoRA v3 Acc (%) | 36.14 | 29.51 | 53.12 | 46.09 | 11.86 | 28.04 |
| Paper, BLIP full fine-tune | 40.93 | 36.10 | 52.94 | 39.65 | 25.64 | 28.57 |

Ax looks high only because of the "right of" habit above. Ay (front/behind) is very low.

**4. A formatting problem in the scoring.** The model wrote "on - above" 16 times (instead of "on/above"). 12 of those questions had the true answer "on/above". The authors' scoring only converts "on / above" (with spaces and a slash), so these count as wrong. If "on - above" were counted as "on/above", accuracy would be 34.11% instead of 32.99%. The reported numbers keep the authors' scoring unchanged.

---

### Important notes

- **Scoring follows the authors' code.** A prediction counts as correct if `output in answer or answer in output`. P/R/F1 are macro-averaged over the six classes. For the fine-tuned and LoRA models, the output `"on / above"` is mapped to `"on/above"`, which the authors also do only in their fine-tuned script.
- **The direct setting scores higher than the paper (+5.11 Acc).** We used the authors' prompt and scoring, so the most likely cause is a newer library version on Kaggle (transformers 5.x) compared with the authors' environment. We have not verified this.
- **Fine-tuned results match the paper closely.** Our accuracy (+1.21) and F1 (+0.35) are close to the paper's. Our precision is lower and our recall higher, which roughly cancel out in F1.
- **One small difference from the authors' training code.** The B1 notebook cuts questions to 32 tokens (`max_length=32`), while the authors' script cuts nothing. By a word count, at least 94 of the 3,780 training questions (about 2.5%) and 10 of the 536 validation questions are longer than 32 tokens, so their last words were cut during training. Test-time prediction does not cut questions.
- **LoRA settings were chosen after seeing test results.** Because v2 and v3 were set after looking at the earlier runs' test scores, B2 should be read as "LoRA with a little tuning", and the small gain of v3 over direct is not strong evidence. All three runs are reported for this reason.
- **Model weights are not in this repo.** The fine-tuned model is about 1.5 GB, which is over GitHub's 100 MB file limit. The LoRA adapter (about 40 MB, saved at epoch 2 in `/kaggle/working/blip_lora/best_adapter`) is also not stored here; it is re-created by running the LoRA notebook.
- **Images are not in this repo.** The notebooks download them from COCO test2017 while running, so Kaggle's **Internet** setting must be **On**.

### Files

```
SpatialMQA/
├── README.md
└── member1_dip_blip/
    ├── spatialmqa_BLIP_direct_only.ipynb       # B0: Direct on the test set
    ├── pred_blip_direct.jsonl                  # one prediction per test question
    ├── results_blip_direct.json                # P / R / F1 / Acc for direct
    ├── full_finetune/                          # B1
    │   ├── blip-vqa-base-full-fine-tuning.ipynb  # training (30 epochs)
    │   ├── training_log.txt                      # full Kaggle log of the training run
    │   ├── loss_curve.png                        # train / validation loss plot
    │   ├── config.txt                            # config.json of the saved best model
    │   ├── generation_config.txt                 # generation_config.json of the saved best model
    │   ├── blip_test_evaluation.ipynb            # evaluates direct + fine-tuned models on the test set
    │   ├── pred_blip_finetuned.jsonl             # fine-tuned predictions
    │   └── results_blip.json                     # P / R / F1 / Acc for both settings
    └── lora/                                   # B2 (final run, v3)
        ├── spatialmqa_BLIP_lora.ipynb            # LoRA training + test
        ├── pred_blip_lora.jsonl                  # LoRA v3 predictions
        ├── results_blip_lora.json                # P / R / F1 / Acc and LoRA settings
        ├── loss_log.json                         # per-epoch losses
        └── loss_curve_lora.png                   # train / validation loss plot
```

### How to reproduce on Kaggle

For every notebook, open the right-hand **Settings** panel and set **Accelerator: GPU T4** and **Internet: On**.

1. **B0, Direct:** run `spatialmqa_BLIP_direct_only.ipynb` with **Run All**. No training is needed.
2. **B1, Full fine-tune:** run `blip-vqa-base-full-fine-tuning.ipynb` with **Save Version → Save & Run All (Commit)**. It takes about 3 hours, and the trained model is saved to `/kaggle/working/blip_finetuned/best_model`. Then open `blip_test_evaluation.ipynb`, go to **Add Input → Your Work**, add the fine-tuning notebook, and click **Save & Run All (Commit)**.
3. **B2, LoRA:** run `spatialmqa_BLIP_lora.ipynb`. In the Settings cell use `LR = 1e-4` and `LORA_TARGETS = ["query", "key", "value", "qkv", "projection", "dense", "fc1", "fc2"]` (these are the v3 values). It trains and tests in one notebook and takes about 50 minutes.