# Efficient classifier: review of the executed Crop + Flip notebook

Evidence: the supplied notebook contains 15 code cells, two completed training logs,
two TRAIN/VAL curve figures, final TEST results and an architecture figure. No saved error outputs were found.
Code syntax and metric consistency were checked locally; GPU training was not independently repeated.

## Results

| Learning rate | Best epoch | VAL accuracy | VAL Macro-F1 | Training seconds |
|---|---:|---:|---:|---:|
| 0.001 | 29 | 86.9633% | 0.866618 | 276.884160 |
| 0.003 | 11 | 85.2459% | 0.852307 | 151.341925 |

The selected setting is LR 0.001, chosen using VAL Macro-F1. Its first trial reached
the 5,430-update budget at epoch 30; the second stopped after epoch 16 (patience five).
Best checkpoints were selected at epochs 29 and 11, respectively.

- TEST accuracy: **87.0%** (435 of 500 images).
- TEST Macro-F1: **0.868747022**.
- Trainable parameters: **543,050**.
- Selected-run training-phase time: **276.884160 s**, about 4.61 minutes; excludes validation and checkpoint writes.
- Peak allocated GPU memory: **739.437012 MiB**; process allocation during training.
- GPU: **Tesla T4**.
- GPU forward time per batch of 64: **11.288519 ms**.
- Average GPU forward time per image at batch 64: **0.176383 ms**; excludes loading/transfer and is not single-request latency.

Selected run: `efficient_adamw_seed42_20261218T215244363770Z`.

Checkpoint SHA-256: `ab121e1e2ec24d4951900d02581b2e45fc36bd7be901173ce26550d21f553aff`.

## Verified from code and saved outputs

The model is a custom MobileNet-inspired depthwise-separable CNN with BatchNorm,
seven separable blocks, global average pooling and a linear 512-to-10 head.
It starts from random initialization; no pretrained weights are loaded.
Images are RGB 64 x 64, converted to CHW float32 in [0,1]. TRAIN uses per-image
RandomCrop with reflect padding 4 and horizontal flip probability 0.5.
VAL/TEST have no random augmentation. AdamW uses weight decay 0.0001, batch 64,
maximum 5,430 updates and VAL Macro-F1 selection with patience five.

The original saved splits passed the checks: TRAIN 11,529, VAL 1,281, TEST 500.
The saved 10% subset was verified: 1,153 unique TRAIN indices and expected SHA-256
`19f4b62c4f87eb659bce203061d3f94f90caa95a0fcf59346daeaeff60478b4e`.
This verification does not constitute a 10%-label training study; these runs use full TRAIN labels.

The saved export output reports successful report, architecture, label-map and checkpoint-ledger writes under
`MyDrive/T24_M2_Efficient/cropflip_v1/`. It is evidence of writes in that Colab session;
current Drive availability, sharing and GitHub publication have not been verified here.

## Remaining submission work

1. Confirm the common augmentation, update budget and stopping rule with the Residual/ViT owners.
   The notebook records `shared_protocol_confirmed=False` and `protocol_provisional=true`.
   Record an actual confirmation rather than changing the flag to imply one.
2. Save the executed notebook and original run JSONs, selected/last checkpoints, CSVs and reports.
   Check the selected checkpoint is accessible to teammates; keep large weights on Drive.
3. `inspect.getsource` failed during the session, so source fingerprint is null and automatic source
   export was unavailable. Explicit sources extracted from the supplied notebook are included in `src/`.
   They were extracted after training and must not be presented as the original run-time fingerprint.
4. Record the real code commit and contribution details. Historical `commit_hash=None` should not
   be overwritten with an invented historical commit. Keep the separate course disclosure document.
5. If the proposed revised allocation is adopted, role 1 still assembles the full classifier comparison
   with Residual/ViT and computes Classifier Agreement after receiving the final classifier and generated images.
   This notebook's comparison contains M1 references and Efficient only.
6. Synthetic training has not been performed. The original role-1 allocation includes it; the proposed
   revision moves it to role 2. Confirm ownership before treating the whole role as complete.

Two earlier flip-only pilots already accessed TEST. The correction follows the M1 documented augmentation;
the new LR/checkpoint choice uses VAL. Preserve this protocol history in the final submission.

## Reviewed copy

The reviewed notebook preserves every saved output and all training/evaluation calculations.
Changes are limited to two English error messages, neutral hypothesis wording, and separating the
disclosure from technical report export. Existing Drive reports are not changed by this local edit.
No retraining is required for these presentation changes. Changed source text can alter future
source matching; do not run all training cells just to refresh report formatting.
