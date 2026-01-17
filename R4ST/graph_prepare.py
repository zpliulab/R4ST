import pandas as pd
import numpy as np
import scanpy as sc
import anndata as ad
from scipy.sparse import csr_matrix, lil_matrix, vstack
from sklearn.metrics import pairwise_distances

def generate_spatial_adj(spatial_loc_path, n_neighbors=6, include_self=False):
    """
    Generate adjacency matrix for Spatial spots based on coordinates.
    """
    print("--- Generating Spatial Graph ---")
    # Load locations (assuming space-separated as in your original code)
    locations = pd.read_csv(spatial_loc_path, header=0, sep=r'\s+')
    
    dist = pairwise_distances(locations.values)
    num_spots = len(locations)
    adj_mat = np.zeros((num_spots, num_spots))
    
    for i in range(num_spots):
        # n+1 because the closest point is the point itself
        nn_indices = np.argsort(dist[i, :])[:n_neighbors + 1]
        adj_mat[i, nn_indices] = 1

    if not include_self:
        np.fill_diagonal(adj_mat, 0)

    # Ensure symmetry
    adj_mat = adj_mat + adj_mat.T
    adj_mat = (adj_mat > 0).astype(np.int64)
    return adj_mat

def generate_correlation_adj(expression_df, threshold=0.9, include_self=False):
    """
    Generate adjacency matrix based on Pearson correlation of expression.
    """
    # df shape should be (Genes, Cells) for .corr() to find Cell-Cell correlation
    correlation_matrix = expression_df.corr()
    
    binary_matrix = (np.abs(correlation_matrix) > threshold).astype(np.int64)
    
    if not include_self:
        if isinstance(binary_matrix, pd.DataFrame):
            np.fill_diagonal(binary_matrix.values, 0)
        else:
            np.fill_diagonal(binary_matrix, 0)
            
    return binary_matrix.astype(np.int64)

def run_graph_prepare(npy_path, spatial_loc_path, sc_path,
                      num_st_nodes, common_genes, sc_threshold=0.9, cross_threshold=0.5):
    """
    Integrates all graphs into a single COO format saved as .npy
    """
    # 1. Load the pre-processed expression data (npy)
    # Shape is assumed to be (Total_Nodes, Total_Genes)
    data = np.load(npy_path, allow_pickle=True)
    total_nodes = data.shape[0]
    num_sc_nodes = total_nodes - num_st_nodes
    
    print(f"Total nodes: {total_nodes} (ST: {num_st_nodes}, SC: {num_sc_nodes})")

    # 2. Generate ST-ST Graph
    st_adj = generate_spatial_adj(spatial_loc_path, n_neighbors=6)
    
    # 3. Split data for correlation graphs
    # Assuming the first 'num_st_nodes' are ST
    sc_data = pd.read_csv(sc_path, index_col=0)
    # print(sc_data)
    sc_data = sc_data.T
    
    print("--- Generating SC-SC Graph ---")
    sc_adj = generate_correlation_adj(sc_data, threshold=sc_threshold)
    
    print("--- Generating Cross-Domain Graph (ST-SC) ---")
    # Correlation between all nodes, then masking intra-domain edges
    all_data_df = pd.DataFrame(data[:, :common_genes].T)
    cross_adj = generate_correlation_adj(all_data_df, threshold=cross_threshold)
    
    # Masking ST-ST and SC-SC parts in the cross-domain matrix
    # We only want the top-right and bottom-left quadrants
    cross_adj = cross_adj.to_numpy()
    cross_adj[:num_st_nodes, :num_st_nodes] = 0
    cross_adj[num_st_nodes:, num_st_nodes:] = 0

    # 4. Assemble Global Matrix
    # Using LIL matrix for efficient construction
    print("--- Assembling Global Adjacency Matrix ---")
    global_adj = lil_matrix((total_nodes, total_nodes))
    
    # Place ST-ST graph (Top-Left)
    global_adj[:num_st_nodes, :num_st_nodes] = st_adj
    
    # Place SC-SC graph (Bottom-Right)
    global_adj[num_st_nodes:, num_st_nodes:] = sc_adj
    
    # Add Cross-Domain edges (The masked all_graph)
    global_adj = global_adj.tocsr() + csr_matrix(cross_adj)
    
    # 5. Convert to COO format (Edge List)
    print("--- Converting to COO Edge List ---")
    # Ensure boolean/binary
    global_adj = (global_adj > 0).astype(np.int64)
    
    # Extract non-zero indices
    row_indices, col_indices = global_adj.nonzero()
    edge_index = np.vstack((row_indices, col_indices))
    
    # 6. Save result
    save_path = 'processed/coo.npy'
    np.save(save_path, edge_index)
    print(f"SUCCESS: Edge index saved to {save_path} with {edge_index.shape[1]} edges.")
