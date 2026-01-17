# from scipy.io import mmread
# import scanpy
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import torch

def comcat(sc_data, high_gene):
    exp_sc = pd.read_csv(sc_data, index_col=0)
    exp_high = pd.read_csv(high_gene, index_col=0)
    combined_df = pd.concat([exp_sc, exp_high], axis=1, ignore_index=False)
    print(combined_df)
    combined_df.to_csv('sc_data.csv')


def combat_all_data(sc_data, st_data):
    exp_sc = pd.read_csv(sc_data, index_col=0)
    exp_st = pd.read_csv(st_data, index_col=0)
    print(exp_sc)
    print(exp_st)
    combined_df = pd.concat([exp_st, exp_sc], ignore_index=False)
    print(combined_df)
    combined_df = combined_df.apply(pd.to_numeric, errors='coerce')
    g = combined_df.values
    nan_columns = np.any(np.isnan(g), axis=0)
    # 找出这些列的索引
    nan_columns_indices = np.where(nan_columns)[0]
    print(f"NaN 值所在的列的索引为：{nan_columns_indices}")
    print(len(nan_columns_indices))
    combined_df.fillna(0, inplace=True)
    np.save('gene_original.npy', combined_df.values)

    allseq_adata = ad.AnnData(X=combined_df, dtype='float64')
    print(allseq_adata)
    sc.pp.normalize_total(allseq_adata)
    sc.pp.log1p(allseq_adata)
    # print(RNAseq_adata.X)
    expression_data = allseq_adata.X
    print(expression_data)
    # 保存为 .npy 文件
    # np.save('../Dataset42/data/gene_expression.npy', expression_data)


if __name__ == '__main__':
    # comcat(sc_data='D:\ResVGAE\Dataset42\data\sc_947.csv',
    #        high_gene='D:\ResVGAE\data_process\high_gene.csv')
    combat_all_data(sc_data='D:\ResVGAE\Dataset41\data\sc_data.csv',
                    st_data='D:\ResVGAE\Dataset41\data\sp_1000.csv')
