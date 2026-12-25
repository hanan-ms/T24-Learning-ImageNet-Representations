# T24 Milestone 2 - Efficient Classifier

MobileNet-inspired depthwise-separable CNN trained from random initialization on 64 x 64 RGB images.
Two crop+flip AdamW trials use learning rates 0.001 and 0.003. LR 0.001 is selected using VAL Macro-F1.

| Metric | Selected run |
|---|---:|
| VAL accuracy | 86.9633% |
| VAL Macro-F1 | 0.866618 |
| TEST accuracy | 87.0% (435 / 500) |
| TEST Macro-F1 | 0.868747 |
| Trainable parameters | 543,050 |
| Training-phase time | 276.884160 s |
| Peak allocated GPU memory | 739.437012 MiB |
| GPU forward time per batch of 64 | 11.288519 ms |

Run the notebook in Colab with a GPU. Update the dataset path if needed.
It retains the executed training outputs. Formatting does not require retraining.
Source changes may affect automatic reuse checks; inspect saved records before running training again.

## Files

- `T24_M2_Efficient_CropFlip.ipynb`: executed notebook, with reviewed presentation strings.
- `efficient_model.py`, `image_dataset.py`, `efficient_training.py`: extracted source, prepared after training.
- `training_config.json`: the notebook configuration, including its provisional team-protocol flag.
- `trial_comparison_observed.csv`, `observed_cropflip_results.json`: transcriptions of supplied notebook outputs;
  these are not replacements for the original full run JSON histories on Drive.
- `efficient_architecture.png`, `lr_*_curves.png`: figures extracted from saved notebook outputs.
- `Efficient_Classifier_Report.md`: results, evidence limits and outstanding team work.
- `T24_M2_Efficient_Classifier_Report.docx`: formatted report for the team submission, when present.
- `review_manifest.json`: original/reviewed notebook hashes and presentation changes.
- `AI_DISCLOSURE.md`: separate course disclosure.
- `SHA256SUMS.txt`: hashes of this handoff's files.

## Original Drive artifacts

The notebook recorded successful writes under `MyDrive/T24_M2_Efficient/cropflip_v1/`.
Keep original run logs, test predictions and checkpoint files there. Large weights and datasets
are not included in this handoff. Selected checkpoint:

`checkpoints/efficient_adamw_seed42_20261218T215244363770Z_best.pt`

SHA-256: `ab121e1e2ec24d4951900d02581b2e45fc36bd7be901173ce26550d21f553aff`.

The saved 10% subset (1,153 TRAIN indices) passed its hash check. These trials use 100% labels;
synthetic-image training and Classifier Agreement are not performed in this notebook.
Shared protocol confirmation and full team classifier comparison remain outstanding.
An earlier flip-only pilot already accessed TEST; crop+flip follows the documented M1 augmentation.
The new trial selection uses VAL only. Original run-time source capture failed; supplied sources
were extracted afterward, and no historical source fingerprint or commit is invented.
