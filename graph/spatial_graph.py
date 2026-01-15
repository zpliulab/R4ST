# import networkx as nx
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import kneighbors_graph
import scanpy
import pandas as pd
import anndata as ad
from scipy.sparse import csr_matrix
import scanpy as sc
from scipy.io import mmwrite


def load_spatial_data(spatial_counts, spatial_loc, spatial_metadata=None,
                      min_cell_prevalence_spatial=0.0, min_gene_prevalence_spatial=0.0):
    '''
    Loads in spatial data from text files.

    See load_paired_datasets() for details on arguments
    '''
    # read in spatial counts
    df = pd.read_csv(spatial_counts, header=0, sep="\t")
    # df = pd.read_csv(spatial_counts)

    # filter lowly expressed genes
    cells_prevalence = np.mean(df.values > 0, axis=0)
    df = df.loc[:, cells_prevalence > min_cell_prevalence_spatial]

    # filter sparse cells
    genes_prevalence = np.mean(df.values > 0, axis=1)
    df = df.loc[genes_prevalence > min_gene_prevalence_spatial, :]

    # create AnnData
    spatial_adata = ad.AnnData(X=df)
    spatial_adata.obs_names = df.index.values
    spatial_adata.obs_names = spatial_adata.obs_names.astype(str)
    spatial_adata.var_names = df.columns
    # del df

    # add spatial locations
    locations = pd.read_csv(spatial_loc, header=0, sep='\\s+')
    # locations = pd.read_csv(spatial_loc)
    spatial_adata.obsm["spatial"] = locations.loc[genes_prevalence > min_gene_prevalence_spatial, :].values

    # add metadata
    if spatial_metadata is not None:
        metadata_df = pd.read_csv(spatial_metadata)
        metadata_df = metadata_df.loc[genes_prevalence > min_gene_prevalence_spatial, :]
        metadata_df.index = spatial_adata.obs_names
        spatial_adata.obs = metadata_df

    # remove genes with nan values
    spatial_adata = spatial_adata[:, np.isnan(spatial_adata.X).sum(axis=0) == 0].copy()

    # make unique obs_names and var_names
    spatial_adata.obs_names_make_unique()
    spatial_adata.var_names_make_unique()

    return (spatial_adata)

def load_slide_seq_h5ad(h5ad_path,
                        min_cell_prevalence_spatial=0.0,
                        min_gene_prevalence_spatial=0.0):
    """
    专为 Slide-seq 的 Insitu_count.h5ad 封装：
    1. 直接读 h5ad（spot×gene）
    2. 复现原文本过滤逻辑
    3. 把 x/y 列转成 .obsm['spatial'] 后返回
    """
    adata = sc.read(h5ad_path)          # spot × gene

    # ---- 过滤基因 ----
    cells_prevalence = (adata.X > 0).mean(axis=0)
    adata = adata[:, cells_prevalence > min_cell_prevalence_spatial]

    # ---- 过滤 spot ----
    genes_prevalence = (adata.X > 0).mean(axis=1)
    adata = adata[genes_prevalence > min_gene_prevalence_spatial, :]

    # ---- 构造 spatial 坐标 ----
    if {'x', 'y'}.issubset(adata.obs.columns):
        adata = adata.copy()  # 把 view 变成真实对象，再赋值
        adata.obsm['spatial'] = adata.obs[['x', 'y']].values
    else:
        raise ValueError('h5ad 文件缺少 obs["x"]/obs["y"]，无法生成 spatial 坐标！')

    # 去重 & 去 nan
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    adata = adata[:, ~np.isnan(adata.X).sum(axis=0).astype(bool)].copy()

    return adata


def generate_adj_mat(adata, include_self=False, n=6):
    from sklearn import metrics
    assert 'spatial' in adata.obsm, 'AnnData object should provided spatial information'

    dist = metrics.pairwise_distances(adata.obsm['spatial'])
    adj_mat = np.zeros((len(adata), len(adata)))
    for i in range(len(adata)):
        n_neighbors = np.argsort(dist[i, :])[:n+1]
        adj_mat[i, n_neighbors] = 1

    # 自连接
    if not include_self:
        x, y = np.diag_indices_from(adj_mat)
        adj_mat[x, y] = 0

    adj_mat = adj_mat + adj_mat.T
    adj_mat = adj_mat > 0
    adj_mat = adj_mat.astype(np.int64)

    return adj_mat


if __name__ == '__main__':
    # srtRNA_seq_data = scanpy.read_text('D:\ResVGAE\da\Dataset41\Spatial_count.txt')
    # srtRNA_seq_data.obsm['spatial'] = scanpy.read_text('D:\ResVGAE\da\Dataset41\Locations.txt')
    #
    # print(srtRNA_seq_data.X)
    # print(srtRNA_seq_data.obsm)
    spi = load_spatial_data(spatial_counts='D:\ResVGAE\da\Dataset42\Insitu_count.txt',
                            spatial_loc='D:\ResVGAE\da\Dataset42\Locations.txt')
    print(spi)
    print(spi.obsm["spatial"])
    adjacency_matrix = generate_adj_mat(spi)
    # 转换为稀疏矩阵
    sparse_adjacency_matrix = csr_matrix(adjacency_matrix)
    # 打印稀疏矩阵
    print(sparse_adjacency_matrix)
    # 保存稀疏矩阵到文件
    mmwrite('spatial_adjacency_matrix.mtx', sparse_adjacency_matrix)

    # # D47
    # spi = load_slide_seq_h5ad(
    #     r'D:\ResVGAE\da\Dataset47_slideseq\slideseq_MOp_1217.h5ad'
    # )
    # print(spi)
    # print(spi.obs['x'][:5])  # 查看前 5 行坐标
    # adj = generate_adj_mat(spi, n=6)  # 6-邻域
    # sparse_adj = csr_matrix(adj)
    # print(sparse_adj)
    # mmwrite('spatial_adjacency_matrix.mtx', sparse_adj)


