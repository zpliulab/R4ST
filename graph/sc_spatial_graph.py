import pandas as pd
import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix


def generate_sc_graph(df, threshold=0.5, include_self=False):
    # Dataset8,9:threshold=0.5
    # Dataset10:threshold=0.5没有连边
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


if __name__ == '__main__':
    data = np.load('D:\ResVGAE\Dataset42\data\gene_expression.npy', allow_pickle=True)
    # print(data[234, 251])
    data = pd.DataFrame(data[:, :947])
    adjacency_matrix = generate_sc_graph(data, threshold=0.7)

    # 转换为稀疏矩阵
    sparse_adjacency_matrix = csr_matrix(adjacency_matrix)
    print(sparse_adjacency_matrix)

    # 保存稀疏矩阵到文件
    from scipy.io import mmwrite
    mmwrite('linked_adjacency_threshold0.5.mtx', sparse_adjacency_matrix)


    sc_graph = mmread('linked_adjacency_threshold0.5.mtx')
    dense_matrix_lil = sc_graph.toarray()
    print(dense_matrix_lil)
    dense_matrix_lil[:1145, :1145] = 0
    dense_matrix_lil[1145:, 1145:] = 0
    print(dense_matrix_lil)
    row_indices, col_indices = dense_matrix_lil.nonzero()
    # 将非零元素的位置信息组合成一个两行、N列的矩阵
    two_row = np.vstack((row_indices, col_indices))
    two_row = np.array(two_row)
    # 输出结果
    print("\\n非零元素的位置信息:")
    print(two_row, len(two_row[0]))

    # t = pd.DataFrame(two_row)
    # t.to_csv('two.CSV')
