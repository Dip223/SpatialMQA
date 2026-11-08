# SpatialMQA Reproduction (CSE465 Pattern Recognition, NSU)

We reproduce the benchmark results of **"Can Multimodal Large Language Models Understand Spatial Relations?"** (SpatialMQA, ACL 2025, [arXiv:2505.19015](https://arxiv.org/abs/2505.19015)) on the full test set.

- Authors' code: <https://github.com/ziyan-xiaoyu/SpatialMQA>
- Dataset: [`liuziyan/SpatialMQA`](https://huggingface.co/datasets/liuziyan/SpatialMQA) on Hugging Face. It has 3,780 train, 536 validation and 1,076 test multiple-choice questions, with six possible answers: *left of, right of, in front of, behind, on/above, below*. All images come from COCO test2017.
- Hardware: free Kaggle GPU notebooks.

## Team

| Member | Model | Folder |
|---|---|---|
| Member 1: Mehedi Hasan Dip | BLIP-vqa-base (direct + full fine-tune) | [`member1_dip_blip/`](member1_dip_blip/) |
| Member 2 | InstructBLIP | to be added |
| Member 3 | SpaceLLaVA | to be added |

---

## Member 1: BLIP-vqa-base

### Results on the test set (1,076 questions)

P, R and F1 are macro-averaged over the six answer classes, and Acc is accuracy. All values are in %.

| Setting | | P | R | F1 | Acc |
|---|---|---:|---:|---:|---:|
| **Direct** (no training) | Ours | **34.42** | **26.93** | **30.22** | **31.60** |
| | Paper | 32.92 | 20.86 | 25.54 | 26.49 |
| | Difference | +1.50 | +6.07 | +4.68 | +5.11 |
| **Full fine-tune** (30 epochs) | Ours | **41.50** | **35.75** | **38.41** | **34.85** |
| | Paper | 48.12 | 31.48 | 38.06 | 33.64 |
| | Difference | −6.62 | +4.27 | +0.35 | +1.21 |

In our runs, fine-tuning improved accuracy by **+3.25 points** (31.60 → 34.85) and F1 by **+8.19 points** (30.22 → 38.41).

### Full fine-tune: training settings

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

### Full fine-tune: loss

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

### What the loss shows

1. **Best model = epoch 30.** Validation loss went down in every one of the 30 epochs, so early stopping never triggered and the last epoch was saved as the best model.
2. **No overfitting.** Train and validation loss stay very close the whole time (gap at epoch 30: 0.03).
3. **Training had not fully converged.** Validation loss was still falling at the end (about −0.01 per epoch over the last five epochs). The learning rate is very small and shrinks every epoch (6e-7 → 2.8e-8), so progress becomes slow. We kept 30 epochs to stay the same as the paper.
4. **Loss is not accuracy.** The loss is the text decoder's cross-entropy on the answer tokens. Accuracy and P/R/F1 are measured separately on the test set with the evaluation notebook.

### Important notes

- **Scoring follows the authors' code.** A prediction counts as correct if `output in answer or answer in output`. P/R/F1 are macro-averaged over the six classes. For the fine-tuned model, the output `"on / above"` is mapped to `"on/above"`, which the authors also do only in their fine-tuned script.
- **The direct setting scores higher than the paper (+5.11 Acc).** We used the authors' prompt and scoring, so the most likely cause is a newer library version on Kaggle (transformers 5.16.1) compared with the authors' environment. We have not verified this.
- **Fine-tuned results match the paper closely.** Our accuracy (+1.21) and F1 (+0.35) are close to the paper's. Our precision is lower and our recall higher, which roughly cancel out in F1.
- **One small difference from the authors' training code.** Our notebook cuts questions to 32 tokens (`max_length=32`), while the authors' script pads to the tokenizer's full length and cuts nothing. By a word count, at least 94 of the 3,780 training questions (about 2.5%) and 10 of the 536 validation questions are longer than 32 tokens, so their last words (often the reference object, e.g. "...relative to the bus?") were cut during training. Test-time prediction does not cut questions. Setting `max_length=64` would remove this difference in a future run.
- **Model weights are not in this repo.** The fine-tuned model is about 1.5 GB, which is over GitHub's 100 MB file limit. It is saved in the output of the Kaggle training notebook at `/kaggle/working/blip_finetuned/best_model`.
- **Images are not in this repo.** The notebooks download them from COCO test2017 while running, so Kaggle's **Internet** setting must be **On**.

### Files

```
SpatialMQA/
├── README.md
└── member1_dip_blip/
    ├── spatialmqa_BLIP_direct_only.ipynb       # Direct setting on the test set
    ├── pred_blip_direct.jsonl                  # one prediction per test question
    ├── results_blip_direct.json                # P / R / F1 / Acc for direct
    └── full_finetune/
        ├── blip-vqa-base-full-fine-tuning.ipynb  # training (30 epochs)
        ├── training_log.txt                      # full Kaggle log of the training run
        ├── loss_curve.png                        # train / validation loss plot
        ├── config.txt                            # config.json of the saved best model
        ├── generation_config.txt                 # generation_config.json of the saved best model
        ├── blip_test_evaluation.ipynb            # evaluates direct + fine-tuned models on the test set
        ├── pred_blip_finetuned.jsonl             # fine-tuned predictions
        └── results_blip.json                     # P / R / F1 / Acc for both settings
```

### How to reproduce on Kaggle

For every notebook, open the right-hand **Settings** panel and set **Accelerator: GPU T4** and **Internet: On**.

1. **Direct:** run `spatialmqa_BLIP_direct_only.ipynb` with **Run All**. No training is needed.
2. **Fine-tune:** run `blip-vqa-base-full-fine-tuning.ipynb` with **Save Version → Save & Run All (Commit)**. It takes about 3 hours, and the trained model is saved to `/kaggle/working/blip_finetuned/best_model`.
3. **Evaluate:** open `blip_test_evaluation.ipynb`, go to **Add Input → Your Work**, add the fine-tuning notebook from step 2, then click **Save & Run All (Commit)**. The results appear in `results_blip.json`.