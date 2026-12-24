# Member 4 - Optimiser Study Prediction

## Selected classifier
Custom ResNet-18 adapted for 64x64 images.

Selection metric: Validation Macro-F1
Reference score: 0.887475

## Predictions before the main study

1. AdamW is expected to perform strongly because it was used
   successfully in the selected classifier's original training.

2. Adam and NAdam are expected to achieve competitive results.

3. SGD with Nesterov Momentum may require more careful learning-rate
   tuning and may converge more slowly.

4. RMSprop performance may depend strongly on learning rate
   and momentum.

5. A learning rate around 0.0003 is expected to be promising.

## Evaluation
Optimizers will be compared using Validation Macro-F1,
Validation Accuracy, training time, and convergence speed.

The TEST set will remain unused until final evaluation.
