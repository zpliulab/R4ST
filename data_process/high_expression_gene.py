import scanpy as sc
import numpy as np
import pandas as pd
import anndata as ad

def get_high_expression_gene(sc_data, common_gene, filter_gene=True):
    # ss = pd.read_csv(sc_data, sep='\t', index_col=0)
    ss = pd.read_csv(sc_data, index_col=0)
    # ss = ss.T
    # if filter_gene:
    #     # 单细胞处理
    #     cells_prevalence = np.mean(ss > 0, axis=0)
    #     ss = ss.loc[:, cells_prevalence > 0.01]
    print(ss)
    common_gene = pd.read_csv(common_gene, index_col=0)
    rest_gene = ss.drop(columns=common_gene.columns)
    print(rest_gene)

    # scanpy提取剩余的高可变基因名称
    scRNA_adata = ad.AnnData(X=rest_gene)
    print(scRNA_adata)

    # Normalizing to median total counts
    sc.pp.normalize_total(scRNA_adata)
    # Logarithmize the data
    sc.pp.log1p(scRNA_adata)

    sc.pp.highly_variable_genes(
        scRNA_adata,
        flavor='seurat',
        n_top_genes=2000,  # 根据需求设置选择的高可变基因数量
    )
    sc.pl.highly_variable_genes(scRNA_adata)
    # 打印结果
    print(scRNA_adata.var['highly_variable'])
    # 提取高可变基因的信息
    highly_variable_genes = scRNA_adata.var['highly_variable']
    # # 将高可变基因保存到 CSV 文件中
    # highly_variable_genes.to_csv('MOP_highly_variable_genes.csv', index=True)
    print(f"高可变基因已提取")

    # # # 仅保存高可变基因
    # high = pd.read_csv('MOP_highly_variable_genes.csv', index_col=0)
    # # print(high)
    # true_indices = highly_variable_genes[highly_variable_genes['highly_variable'] == True].index.tolist()
    highly_variable_genes = scRNA_adata.var_names[highly_variable_genes]
    # print(true_indices)
    # print(len(true_indices))
    # sc_ex = pd.read_csv('E:\dataprocess\da\MOP_24934_gene.csv', index_col=0)
    # print(sc_ex)
    high_gene = rest_gene[highly_variable_genes]
    high_gene.to_csv('high_gene.csv', index=True)
    print(high_gene)


def extract_top2000_hvg(h5ad_path, out_csv='high_gene.csv', filter_gene=False):
    """
    从 h5ad 单细胞数据中提取 2000 个高可变基因并保存为 csv（保存原始计数）
    """
    # 1. 读数据
    adata = sc.read(h5ad_path)
    raw = adata.copy()  # 先备份一份原始计数

    # 2. 质控：>1% 细胞表达
    if filter_gene:
        cells_prevalence = np.mean(adata.X > 0, axis=0)
        keep_genes = adata.var_names[cells_prevalence > 0.01]
        adata = adata[:, keep_genes]
        raw = raw[:, keep_genes]  # 同步裁剪原始计数

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor='seurat')
    hvg_2000 = adata[:, adata.var.highly_variable].var_names.tolist()

    df_2k = raw[:, hvg_2000].to_df()
    df_2k.to_csv(out_csv)
    print(f'已保存 2000-HVG 原始计数矩阵 -> {out_csv}')
    print(f'形状: {df_2k.shape}')

if __name__ == '__main__':
    get_high_expression_gene(sc_data='D:\ResVGAE\data_process\scrna_count.csv',
                             common_gene='D:\ResVGAE\Dataset42\data\sc_947.csv',
                             filter_gene=False)
    # extract_top2000_hvg(
    #     h5ad_path=r'D:\ResVGAE\da\Dataset47_slideseq\scRNA_count_cluster.h5ad',
    #     out_csv='high_gene.csv',
    #     filter_gene=True
    # )
