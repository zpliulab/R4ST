![image](https://github.com/jswx17988/R4ST/blob/main/Figure_1.png)
# R4ST: Reference-based Dual-Channel Graph Learning for Spatial Transcriptomics Data Completion

[![Bioinformatics](https://img.shields.io/badge/Journal-Bioinformatics-blue.svg)](https://academic.oup.com/bioinformatics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)

**R4ST** is an end-to-end deep learning framework designed to recover missing gene expression in Spatial Transcriptomics (ST) data. By leveraging scRNA-seq as a reference and employing dual-channel graph modeling (Inductive and Transductive), R4ST captures both local and global spatial topologies to reconstruct high-fidelity expression profiles.

---

## 💡 Motivation
The trade-off between spatial granularity and transcriptome coverage in current ST technologies results in sparse and incomplete expression profiles. R4ST addresses this by utilizing the rich spatial topology inherent in ST data, which remains underutilized by existing imputation methods.

## 🌟 Key Features
* **Dual-Channel Learning**: Combines inductive and transductive graph modeling to capture complementary spatial information.
* **Reference-Informed**: Effectively integrates scRNA-seq data to guide the reconstruction of biological signals.
* **Platform Agnostic**: Proven performance across various ST platforms (e.g., 10x Visium, Slide-seq, Stereo-seq).
* **Scalable**: Efficiently handles large-scale spatial datasets with optimized graph construction.

---

## 🛠️ Installation

### Prerequisites
- Python >= 3.8
- PyTorch >= 1.10
- Scanpy >= 1.8

### Setup
```bash
# Clone the repository
git clone [https://github.com/your-username/R4ST.git](https://github.com/your-username/R4ST.git)
cd R4ST

# Install dependencies
pip install -r requirements.txt
