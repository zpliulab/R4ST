# R4ST: A Reference-guided Graph-generative Model for Robust Reconstruction of Spatial Transcriptomic Profiles

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)

**R4ST** is an end-to-end deep learning framework designed to recover missing gene expression in Spatial Transcriptomics (ST) data. By leveraging scRNA-seq as a reference and employing dual-channel graph modeling (Inductive and Transductive), R4ST captures both local and global spatial topologies to reconstruct high-fidelity expression profiles.

<p align="center">
  <img src="https://github.com/jswx17988/R4ST/blob/main/Figure_1.png?raw=true" alt="R4ST Architecture" width="800">
</p>

---

## 🛠️ Installation

### Prerequisites
- Python >= 3.8
- PyTorch >= 1.10
- Scanpy >= 1.8

### Setup
```bash
# Clone the repository
git clone [https://github.com/jswx17988/R4ST.git](https://github.com/jswx17988/R4ST.git)
cd R4ST

# Install dependencies (if you have a requirements file)
# pip install -r requirements.txt
```
### 📖 Tutorials
The following are detailed tutorials. All tutotials were ran on gpu.

[Missing genes imputation for MERFISH_MOP dataset](./demo/impute_osmFISH.ipynb).
