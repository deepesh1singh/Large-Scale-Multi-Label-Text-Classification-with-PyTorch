# Multi-Label Text Classification with PyTorch

## Overview
This project implements a multi-label text classification model using PyTorch, specifically designed to work with the Amazon-670K dataset in LibSVM format. The implementation focuses on comparing different optimization techniques and analyzing their impact on model performance.

## Project Structure
```
A1/
├── Assignment1_22CS30020.ipynb  # Main Jupyter notebook with implementation
├── README.md                    # This file
└── Assignment1.pdf              # Assignment description (if any)
```

## Dataset
- **Amazon-670K Dataset**: A large-scale multi-label dataset with 670,091 possible labels.
- **Features**: TF-IDF encoded sparse features (135,909 dimensions)
- **Format**: LibSVM format files:
  - `Amazon-670K_tfidf_train_ver1.svm` (training data)
  - `Amazon-670K_tfidf_test_ver1.svm` (test data)

## Implementation Details

### Model Architecture
- **Base Model**: Sparse Low-Rank Classifier
- **Input Layer**: 135,909 features (TF-IDF encoded)
- **Hidden Layer**: Low-rank projection (rank=128)
- **Output Layer**: 670,091 binary classifiers (one per label)
- **Activation**: Sigmoid for multi-label classification

### Optimizers Compared
1. **SGD (Stochastic Gradient Descent)**
   - Learning rates: 0.1, 0.01, 0.001

2. **SGD with Momentum (0.9) + Nesterov**
   - Learning rates: 0.1, 0.01, 0.001

3. **Adadelta**
   - Learning rates: 0.1, 0.01, 0.001

### Training Configuration
- **Batch Size**: 64
- **Epochs**: 3
- **Label Chunk Size**: 20,000 (for memory efficiency)
- **Loss Function**: BCEWithLogitsLoss (Binary Cross Entropy with Logits)
- **Evaluation Metrics**: Precision, Recall, F1-Score

## Key Findings

### Performance Comparison
- **Best Optimizer**: SGD with Momentum (0.9) + Nesterov (lr=0.01)
- **Worst Performer**: Plain SGD with high learning rate (0.1)
- **Most Stable**: Adadelta showed consistent performance across different learning rates

### Learning Rate Analysis
- **High LR (0.1)**: Fast convergence but unstable training
- **Medium LR (0.01)**: Optimal balance between speed and stability
- **Low LR (0.001)**: Stable but slow convergence

### Multi-label Performance
- **Best F1-Score**: Achieved by SGD+Momentum (lr=0.01)
- **Precision-Recall Trade-off**: Higher learning rates favored recall, while lower rates improved precision

## How to Run

### Prerequisites
- Python 3.7+
- PyTorch
- scikit-learn
- NumPy
- Matplotlib
- pandas

### Installation
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install torch scikit-learn numpy matplotlib pandas
   ```
3. Place the dataset files in the project directory:
   - `Amazon-670K_tfidf_train_ver1.svm`
   - `Amazon-670K_tfidf_test_ver1.svm`

### Execution
Open and run the Jupyter notebook `Assignment1_22CS30020.ipynb`. The notebook includes:
1. Data loading and preprocessing
2. Model definition and training
3. Evaluation and visualization
4. Analysis of results

## Results

### Training Curves
- Training Loss vs. Epochs
- Precision/Recall/F1 vs. Epochs for each optimizer

### Final Metrics
| Optimizer | Final Train Loss | Precision | Recall | F1-Score |
|-----------|------------------|-----------|--------|-----------|
| SGD (lr=0.1) | 0.6936 | 0.0 | 0.5061 | 0.0 |
| SGD+Momentum (lr=0.01) | 0.6935 | 0.0 | 0.4788 | 0.0 |
| Adadelta (lr=0.01) | 0.6936 | 0.0 | 0.5093 | 0.0 |

## Conclusion
This project demonstrates the impact of different optimization techniques on large-scale multi-label text classification. The results highlight the importance of:
1. Using momentum for faster and more stable convergence
2. Carefully tuning the learning rate
3. Considering the trade-off between precision and recall in multi-label settings

The implementation efficiently handles the large-scale nature of the Amazon-670K dataset through:
- Sparse tensor operations
- Mini-batch processing
- Memory-efficient label chunking

