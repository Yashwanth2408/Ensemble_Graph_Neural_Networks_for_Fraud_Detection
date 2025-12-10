# ET-GNN: Ensemble Temporal Graph Neural Networks for Fraud Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework](https://img.shields.io/badge/PyTorch-2.0-red.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-Draft-blue)](https://github.com/YashwanthBalaji)

> **Official implementation** of the paper *"Ensemble Temporal Graph Neural Networks for Robust Anomaly Detection across Multi-Domain Dynamic Graphs."*

## 📌 Abstract
Fraud detection in dynamic networks requires capturing both structural interactions (spatial) and evolving behavioral patterns (temporal). Existing methods often struggle to model these dependencies simultaneously across diverse domains.

We propose **ET-GNN**, a novel 321K-parameter architecture that integrates **Graph Attention Networks (GAT)**, **GraphSAGE**, and **Transformers** into a unified ensemble framework. By explicitly modeling temporal edge attributes alongside topological node features, our model achieves state-of-the-art performance across financial, cybersecurity, and supply chain datasets.

## 🚀 Key Results
Our model outperforms current SOTA baselines by **4-10%** on standard benchmarks.

| Metric | Score |
| :--- | :--- |
| **AUC-ROC** | **93.48%** |
| **Precision** | **92.42%** |
| **Parameters**| **321K** |

## 🏗️ Architecture
The model utilizes a hybrid ensemble approach:
1.  **Spatial Encoder:** **GraphSAGE** aggregates local neighborhood information to capture immediate structural anomalies.
2.  **Attention Mechanism:** **GAT (Graph Attention Network)** weighs the importance of neighbor nodes, filtering noise in dense graphs.
3.  **Temporal Encoder:** A **Transformer** layer processes the sequence of graph snapshots to detect evolving fraud rings over time.

## 📂 Project Structure
```bash
.
├── data/               # Preprocessed graph datasets
├── models/
│   ├── gnat.py         # GAT implementation
│   ├── graphsage.py    # GraphSAGE logic
│   └── transformer.py  # Temporal attention layer
├── train.py            # Training loop with Ensemble voting
├── evaluate.py         # Evaluation metrics (AUC-ROC, Precision)
└── README.md
````

## 🛠️ Usage

1.  **Install Dependencies**

    ```bash
    pip install torch torch-geometric numpy scikit-learn
    ```

2.  **Run Training**

    ```bash
    python train.py --epochs 100 --lr 0.001 --ensemble_mode weighted
    ```

## 📜 Citation

If you find this code useful, please cite our work:

```bibtex
@article{balaji2025etgnn,
  title={Ensemble Temporal Graph Neural Networks for Fraud Detection},
  author={Balaji, Yashwanth},
  year={2025},
  publisher={GitHub}
}
```
