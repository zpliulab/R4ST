import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import scanpy as sc
import anndata as ad
import dask.dataframe as dd
from sklearn.decomposition import PCA

def generate_sc_graph(df, threshold=0.9, include_self=False):
    # scRNA_adata = ad.AnnData(X=df)
    # scRNA_adata.obs_names = df.index.values
    # scRNA_adata.obs_names = scRNA_adata.obs_names.astype(str)
    # scRNA_adata.var_names = df.columns
    # print(scRNA_adata)
    df = df.T
    print(df)
    correlation_matrix = df.corr()
    print("原始相关性矩阵:")
    print(correlation_matrix)
    # 将相关性矩阵转换为二值矩阵
    binary_matrix = (np.abs(correlation_matrix) > threshold).astype(int)
    if not include_self:
        binary_matrix = binary_matrix.to_numpy()
        np.fill_diagonal(binary_matrix, 0)
    print("\\n二值化后的相关性矩阵:")
    print(binary_matrix)
    return binary_matrix


# 读取2000+共基因的单细胞测序数据
scRNA_seq_data = pd.read_csv('D:\ResVGAE\Dataset42\data\sc_data.csv', index_col=0)
scRNA_seq_data = scRNA_seq_data.iloc[:, :]
# scRNA_seq_data = np.load('E:\dataprocess\Dataset3\data\gene_original.npy', allow_pickle=True)
# scRNA_seq_data = pd.DataFrame(scRNA_seq_data[2050:, -2000:])
print(scRNA_seq_data)
#
adjacency_matrix = generate_sc_graph(scRNA_seq_data, 0.95)

# 转换为稀疏矩阵
sparse_adjacency_matrix = csr_matrix(adjacency_matrix)
print(sparse_adjacency_matrix)

# 保存稀疏矩阵到文件
from scipy.io import mmwrite
mmwrite('sc_adjacency_threshold0.95.mtx', sparse_adjacency_matrix)
