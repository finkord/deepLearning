# Model Comparison Summary

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (Macro) | Inference Time (ms) | Throughput (img/s) | Parameters (M) | Checkpoint Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 0.9581 | 0.9606 | 0.9581 | 0.9575 | 0.9914 | 7.58 | 131.9 | 23.52 | 90.01 |
| vit_b_16 | 0.9525 | 0.9552 | 0.9525 | 0.9517 | 0.9914 | 15.29 | 65.4 | 85.80 | 327.37 |
| efficientnet_b0 | 0.9525 | 0.9564 | 0.9525 | 0.9516 | 0.9802 | 120.14 | 8.3 | 4.01 | 15.60 |
| custom_cnn | 0.8319 | 0.8528 | 0.8319 | 0.8287 | 0.9482 | 44.66 | 22.4 | 0.39 | 1.50 |
