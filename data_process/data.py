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
    # gene = np.load('E:\dataprocess\Dataset10\data\gene_expression.npy', allow_pickle=True)
    # print(gene)
    # import pandas as pd
    #
    # # 用户提供的细胞类型及其标记基因
    # # cell_markers = {
    # #     'Endothelial': ['Fn1', 'Slco1a4', 'Rgs5', 'Igf1r', 'Sema3c', 'Ndnf'],
    # #     'Astrocyte': ['Aldh1l1', 'Cxcl14', 'Pou3f2', 'Cspg5', 'Ttyh2', 'Cck'],
    # #     'OD Mature': ['Ermn', 'Ndrg1', 'Mbp', 'Sgk1', 'Lpar1', 'Opalin', 'Plin3'],
    # #     'Microglia': ['Selplg', 'Rgs2', 'Sema4d',  'Man1a',  'Gal', 'Sox4', 'Sst'],
    # #     'Inhibitory': ['Gad1', 'Gabra1', 'Ar', 'Irs4', 'Scg2', 'Glra3', 'Prlr', 'Oprl1'],
    # #     'OD Immature': ['Pdgfra', 'Gjc3', 'Traf4', 'Sox6', 'Sox8', 'Bmp7', 'Pcdh11x', 'Oxt'],
    # #     'Pericytes': ['Lmod1', 'Myh11', 'Ccnd2', 'Klf4', 'Crh', 'Npy1r', 'Trh', 'Th'],
    # #     'Excitatory': ['Slc17a6', 'Cbln2', 'Syt4', 'Pak3', 'Nos1', 'Adcyap1', 'Cbln1', 'Bdnf'],
    # #     'Ependymal': ['Cd24a', 'Nnat', 'Mlc1', 'Gnrh1', 'Aqp4', 'Ucn3', 'Sln', 'Cckbr', 'Cyr61']
    # # }
    # cell_markers = {
    #     'cardiomyocyte': ['Ttn', 'Popdc2', 'Rgs5', 'Igf1r', 'Sema3c', 'Ndnf'],
    #     'Astrocyte': ['Aldh1l1', 'Cxcl14', 'Pou3f2', 'Cspg5', 'Ttyh2', 'Cck'],
    #     'OD Mature': ['Ermn', 'Ndrg1', 'Mbp', 'Sgk1', 'Lpar1', 'Opalin', 'Plin3'],
    #     'Microglia': ['Selplg', 'Rgs2', 'Sema4d',  'Man1a',  'Gal', 'Sox4', 'Sst'],
    #     'Inhibitory': ['Gad1', 'Gabra1', 'Ar', 'Irs4', 'Scg2', 'Glra3', 'Prlr', 'Oprl1'],
    #     'OD Immature': ['Pdgfra', 'Gjc3', 'Traf4', 'Sox6', 'Sox8', 'Bmp7', 'Pcdh11x', 'Oxt'],
    #     'Pericytes': ['Lmod1', 'Myh11', 'Ccnd2', 'Klf4', 'Crh', 'Npy1r', 'Trh', 'Th'],
    #     'Excitatory': ['Slc17a6', 'Cbln2', 'Syt4', 'Pak3', 'Nos1', 'Adcyap1', 'Cbln1', 'Bdnf'],
    #     'Ependymal': ['Cd24a', 'Nnat', 'Mlc1', 'Gnrh1', 'Aqp4', 'Ucn3', 'Sln', 'Cckbr', 'Cyr61']
    # }
    # #
    # # 提取每个细胞类型的前5个基因（按字典顺序）
    # genes_45 = []
    # for cell_type in cell_markers:
    #     genes_45.extend(cell_markers[cell_type])
    #
    # # 检查重复基因并警告
    # seen = set()
    # duplicates = set()
    # for gene in genes_45:
    #     if gene in seen:
    #         duplicates.add(gene)
    #     else:
    #         seen.add(gene)
    # if duplicates:
    #     print(f"警告：发现重复基因 {duplicates}，可能导致列名重复。请确保数据中列名唯一。")
    #
    # # 读取数据
    # df = pd.read_csv('E:\dataprocess\Dataset6\data\sc_154.csv', index_col=0)
    #
    # # 验证所有基因存在
    # missing = [gene for gene in genes_45 if gene not in df.columns]
    # if missing:
    #     raise ValueError(f"以下基因不存在于数据中: {missing}")
    #
    # # 重组列：其他基因在前，45个指定基因在后
    # other_columns = [col for col in df.columns if col not in genes_45]
    # new_columns = other_columns + genes_45
    # df_reordered = df[new_columns]
    #
    # # 保存结果
    # df_reordered.to_csv('sc_data_reordered.csv')
    # print("列已成功重组并保存为 sp_data_reordered.csv")
    #
    #
    # RNAseq = pd.read_csv('E:\dataprocess\VISP\data\sc_data.csv', index_col=0)
    # ada = np.load('E:\dataprocess\VISP\data\gene_expression.npy', allow_pickle=True)
    # ada = pd.DataFrame(ada)
    # ad_st = ada.iloc[:2376, :200]
    # ad_st.columns = RNAseq.columns[:200]
    # ad_st.to_csv('Spatial.csv')
    # ad_sc = ada.iloc[2376:, :]
    # ad_sc.columns = RNAseq.columns[:]
    # ad_sc.to_csv('scRNA.csv')
