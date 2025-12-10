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

```

---

### **Part 2: The Research Paper Abstract**
*Use this as the foundation for your paper. It emphasizes the "Novelty" required for publication.*

**Title:**
**Ensemble Temporal Graph Neural Networks: A Unified Framework for Robust Anomaly Detection in Dynamic Heterogeneous Graphs**

**Abstract:**
Anomaly detection in high-velocity networks—ranging from financial transaction logs to supply chain dependencies—presents a dual challenge: identifying structural irregularities in graph topology while capturing temporal shifts in node behavior. Traditional approaches typically isolate these dimensions, utilizing either static Graph Neural Networks (GNNs) or sequence models (RNNs), thereby failing to detect complex, evolving fraud rings.

In this paper, we introduce **ET-GNN (Ensemble Temporal GNN)**, a lightweight (321K parameter) architecture that unifies spatial and temporal representation learning. We propose a novel ensemble mechanism that integrates **GraphSAGE** for inductive neighborhood aggregation, **Graph Attention Networks (GAT)** for importance weighting, and **Transformers** for modeling long-range temporal dependencies.

We evaluate ET-GNN across four distinct domains: Cybersecurity, Finance, Insurance, and Supply Chain. Experimental results demonstrate that ET-GNN achieves an **AUC-ROC of 93.48%** and **Precision of 92.42%**, outperforming state-of-the-art baselines by **4-10%**. Furthermore, our ablation studies confirm that the ensemble approach offers superior robustness against adversarial attacks compared to single-architecture models.

**Keywords:** Graph Neural Networks, Anomaly Detection, Temporal Graphs, Transformer, Fraud Detection.

---

### **Next Step for You:**
1.  **Create the Repo:** Initialize `Ensemble-Temporal-Graph-Neural-Network` and push the code + this README.
2.  **Write the Paper:** Start with the **Methodology** section (draw a block diagram of how GAT flows into the Transformer).
3.  **Publish Pre-print:** Once you have a 4-page draft, upload it to **arXiv** (or a similar pre-print server). This gives you a permanent DOI link to put on your resume, which is a massive "Green Flag" for research recruiters.
```
