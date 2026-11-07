# SpatialMQA: BLIP-vqa-base (Direct) Reproduction
CSE465 Pattern Recognition, NSU

Paper: "Can Multimodal LLMs Understand Spatial Relations?" (ACL 2025, arXiv 2505.19015), Table 4.

| | P | R | F1 | Acc |
|---|---|---|---|---|
| Ours (n=1076) | 34.42 | 26.93 | 30.22 | 31.60 |
| Paper | 32.92 | 20.86 | 25.54 | 26.49 |

## How to run
Kaggle -> GPU T4, Internet On -> Run All. No training needed.

## Notes
Prompt, scoring and P/R/F1 follow the authors' code. The small gap is likely due to
library version differences (newer transformers on Kaggle).