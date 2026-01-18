import pandas as pd
import numpy as np
import anndata as ad
import scanpy as sc

def data_prepare(sc_raw_path, st_raw_path, n_hvg=2000, filter_gene=False, filter_cell=False):
    """
    R4ST gene expression preprocessing.
    Preprocess Single-cell RNA-seq (SC) and Spatial Transcriptomics (ST) data for R4ST.
    
    This function aligns genes between SC and ST datasets, identifies Highly Variable 
    Genes (HVGs) from the SC data, and performs normalization.

    Parameters:
    -----------
    sc_raw_path : str
        File path to the raw single-cell RNA-seq count matrix (Genes as rows).
    st_raw_path : str
        File path to the spatial transcriptomics data (Genes as columns).
    n_hvg : int, default=2000
        Number of Highly Variable Genes to select from the SC data (excluding common genes).
    filter_gene : bool, default=False
        Whether to filter out genes expressed in less than 1% of cells in SC data.
    filter_cell : bool, default=False
        Whether to filter out cells with total counts less than 7,000 in SC data.

    Returns:
        The function saves the following files to the 'processed/' directory:
        1. 'sc_data.csv': The raw count matrix of selected genes (Common + HVG) for SC.
        2. 'gene_expression.npy': A float32 numpy array containing the normalized, 
           log-transformed, and merged expression matrix (ST followed by SC).
    """
    print("--- Stage 1: Aligning Common Genes ---")
    if not os.path.exists('processed'):
        os.makedirs('processed')
    
    # Load Single-cell data
    s = pd.read_csv(sc_raw_path, sep='\t', index_col=0).T
    if filter_gene:
        cells_prevalence = np.mean(s > 0, axis=0)
        s = s.loc[:, cells_prevalence > 0.01]
    
    # Optional Cell Filtering
    if filter_cell:
        scRNA_adata = ad.AnnData(X=s)
        sc.pp.filter_cells(scRNA_adata, min_counts=7000)
        s = pd.DataFrame(scRNA_adata.X, index=scRNA_adata.obs_names, columns=scRNA_adata.var_names)

    # Load Spatial data 
    sp = pd.read_csv(st_raw_path, sep='\t')
    
    common_columns = s.columns.intersection(sp.columns)
    print(f"Intersection found: {len(common_columns)} common genes.")

    sc_common = s[common_columns]
    st_common = sp[common_columns]

    print("\n--- Stage 2: Extracting Highly Variable Genes (HVG) ---")
    # Get genes only in SC for imputation
    rest_genes_df = s.drop(columns=common_columns)
    
    # Standard HVG extraction using Scanpy
    adata_rest = ad.AnnData(X=rest_genes_df.astype('float32'))
    sc.pp.normalize_total(adata_rest, target_sum=1e4)
    sc.pp.log1p(adata_rest)
    sc.pp.highly_variable_genes(adata_rest, n_top_genes=n_hvg, flavor='seurat')
    
    hvg_names = adata_rest.var_names[adata_rest.var.highly_variable]
    sc_hvg = rest_genes_df[hvg_names]
    sc_full = pd.concat([sc_common, sc_hvg], axis=1)
    print(f"Extracted {len(hvg_names)} HVGs from scRNA-seq.")

    # Stage 3: Branching Preprocessing Logic
    print("\n--- Stage 3: Branching Preprocessing Logic ---")

    # Check ST for negative values BEFORE any processing
    st_has_negative = (st_common.values < 0).any()

    if st_has_negative:
        
        # 1. Process SC: Combine Common + HVG first
        sc_raw_full = pd.concat([sc_common, sc_hvg], axis=1)
        sc_raw_full.to_csv('processed/sc_data.csv')
        
        sc_adata = ad.AnnData(X=sc_raw_full.astype('float32')) 
        
        # Standard normalization
        sc.pp.normalize_total(sc_adata, target_sum=1e4)
        sc.pp.log1p(sc_adata) # No negative values here, so no RuntimeWarning
        
        sc_processed_df = pd.DataFrame(
            sc_adata.X, 
            index=["SC_" + str(i) for i in sc_raw_full.index], 
            columns=sc_raw_full.columns
        )
        
        # 2. Prepare ST: Keep original pre-processed scale
        st_processed_df = st_common.copy().astype('float32')
        st_processed_df.index = ["ST_" + str(i) for i in st_processed_df.index]
        
        # 3. Combine: fill missing HVGs in ST with 0
        combined_df = pd.concat([st_processed_df, sc_processed_df], axis=0, sort=False).fillna(0)

    else:
        
        # 1. Prepare raw names
        st_raw = st_common.copy()
        st_raw.index = ["ST_" + str(i) for i in st_raw.index]
        
        sc_raw = pd.concat([sc_common, sc_hvg], axis=1)
        sc_raw.to_csv('processed/sc_data.csv')
        sc_raw.index = ["SC_" + str(i) for i in sc_raw.index]
        
        # 2. Concat raw data
        combined_raw = pd.concat([st_raw, sc_raw], axis=0, sort=False).fillna(0)
        
        # 3. Global processing
        all_adata = ad.AnnData(X=combined_raw.astype('float32'))
        sc.pp.normalize_total(all_adata, target_sum=1e4)
        sc.pp.log1p(all_adata)
        
        combined_df = pd.DataFrame(
            all_adata.X, 
            index=all_adata.obs_names, 
            columns=all_adata.var_names
        )

    # Save result
    final_matrix = combined_df.values.astype('float32')
    np.save('processed/gene_expression.npy', final_matrix)
    print(f"SUCCESS: Result saved with shape {final_matrix.shape}")
