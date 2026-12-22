# Model Comparison Summary

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (Macro) | Inference Time (ms) | Throughput (img/s) | Parameters (M) | Checkpoint Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 0.9581 | 0.9606 | 0.9581 | 0.9575 | 0.9914 | 7.58 | 131.9 | 23.52 | 90.01 |
| vit_b_16 | 0.9525 | 0.9552 | 0.9525 | 0.9517 | 0.9914 | 15.29 | 65.4 | 85.80 | 327.37 |
| efficientnet_b0 | 0.9525 | 0.9564 | 0.9525 | 0.9516 | 0.9802 | 8.50 | 117.7 | 4.01 | 15.60 |
| custom_cnn | 0.8331 | 0.8539 | 0.8331 | 0.8299 | 0.9482 | 1.08 | 924.8 | 0.39 | 1.50 |
