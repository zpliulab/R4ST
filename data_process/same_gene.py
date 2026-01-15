import pandas as pd
import numpy as np
import anndata as ad
import scanpy as sc

def same_gene_get(sc_data, st_data, filter=True, filter_cell=False):
    # 单细胞读取
    s = pd.read_csv(sc_data, sep='\t', index_col=0)
    s = s.T
    if filter:
        # 单细胞处理
        cells_prevalence = np.mean(s > 0, axis=0)
        s = s.loc[:, cells_prevalence > 0.01]
    print(s)
    scRNA_adata = ad.AnnData(X=s)
    if filter_cell:
        # 查看原始数据的基本信息
        print(f"原始数据的细胞数量: {scRNA_adata.n_obs}")
        print(f"原始数据的基因数量: {scRNA_adata.n_vars}")

        # 过滤细胞：每个细胞至少需要7000个RNA
        sc.pp.filter_cells(scRNA_adata, min_counts=10000)

        # 查看过滤后的数据基本信息
        print(f"过滤后剩余的细胞数量: {scRNA_adata.n_obs}")
        print(f"过滤后剩余的基因数量: {scRNA_adata.n_vars}")

    ss = scRNA_adata.X
    ss = pd.DataFrame(ss)
    ss.columns = scRNA_adata.var_names
    # print(ss)
    ss.to_csv('scrna_count.csv')

    # 空转读取
    sp = pd.read_csv(st_data, sep='\t')
    # sp = pd.read_csv(st_data)
    print(sp)
    # 共有基因
    common_columns = ss.columns.intersection(sp.columns)
    print(common_columns)
    print('共有的基因数为:', len(common_columns))
    # 保留共有列
    ss_common = ss[common_columns]
    sp_common = sp[common_columns]

    # 将结果保存为CSV文件
    ss_common.to_csv(f'sc_{len(common_columns)}.csv', index=True)
    sp_common.to_csv(f'sp_{len(common_columns)}.csv', index=True)
    # ss_common.to_csv('Dataset10_sc_common_973.csv', index=True)
    # sp_common.to_csv('Dataset10_sp_common_973.csv', index=True)
    print("共有列已保存为CSV文件。")

def same_gene_get_h5ad(sc_path, st_path,
                       filter_gene=True, min_cell_pct=0.01,
                       filter_cell=False, min_counts=7000,
                       out_prefix='Dataset47'):
    """
    从h5ad格式的单细胞和空转数据中提取共有基因矩阵并保存csv
    """
    # 1. 读取单细胞
    ad_sc = sc.read(sc_path)
    if filter_gene:
        # 基因在>min_cell_pct细胞中表达
        sc.pp.filter_genes(ad_sc, min_cells=int(min_cell_pct * ad_sc.n_obs))
    if filter_cell:
        sc.pp.filter_cells(ad_sc, min_counts=min_counts)
    df_sc = ad_sc.to_df().T   # 基因×细胞

    # 2. 读取空转
    ad_st = sc.read(st_path)
    df_st = ad_st.to_df()     # 默认是spot×基因

    # 3. 共有基因
    common_genes = df_sc.index.intersection(df_st.columns)
    print(f'共有基因数: {len(common_genes)}')

    # 4. 提取子矩阵
    sc_common = df_sc.loc[common_genes].T
    st_common = df_st[common_genes]

    # 5. 保存
    sc_common.to_csv(f'{out_prefix}_sc_{len(common_genes)}.csv')
    st_common.to_csv(f'{out_prefix}_sp_{len(common_genes)}.csv')
    print('已保存为 csv.')

if __name__ == '__main__':
    same_gene_get(sc_data='D:\ResVGAE\da\Dataset42\scRNA_count.txt',
                  st_data='D:\ResVGAE\da\Dataset42\Insitu_count.txt',
                  filter=False, filter_cell=True)
    # same_gene_get_h5ad(
    #     sc_path=r'D:\ResVGAE\da\Dataset47_slideseq\scRNA_count_cluster.h5ad',
    #     st_path=r'D:\ResVGAE\da\Dataset47_slideseq\Insitu_count.h5ad',
    #     filter_gene=True,
    #     filter_cell=False,
    #     out_prefix='Dataset47'
    # )