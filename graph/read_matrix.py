from scipy.io import mmread
from scipy.sparse import vstack, lil_matrix
import pandas as pd
import numpy as np
import torch

# # 替换为 .mtx 文件路径
sc_graph = mmread('D:\ResVGAE\graph\sc_adjacency_threshold0.95.mtx')
st_graph = mmread('D:\ResVGAE\graph\spatial_adjacency_matrix.mtx')
all_graph = mmread('D:\ResVGAE\graph\linked_adjacency_threshold0.5.mtx')
all_matrix_lil = all_graph.toarray()
print(all_matrix_lil)
all_matrix_lil[:1145, :1145] = 0
all_matrix_lil[1145:, 1145:] = 0
print(all_matrix_lil)
# 打印矩阵以验证是否成功读取
print(sc_graph)
print(st_graph)

new_st = lil_matrix((1145, 22971))
new_st[:, :1145] = st_graph
new_sc = lil_matrix((21826, 22971))
new_sc[:, 1145:] = sc_graph
print(new_st)
all = vstack([new_st, new_sc])
print(all)
dense_matrix_lil = all.toarray()
print("转换为稠密矩阵:")
print(dense_matrix_lil)
dense_matrix_lil += all_matrix_lil
# 获取稀疏矩阵的非零元素位置
row_indices, col_indices = dense_matrix_lil.nonzero()
# 将非零元素的位置信息组合成一个两行、N列的矩阵
two_row = np.vstack((row_indices, col_indices))
two_row = np.array(two_row)
# 输出结果
print("\\n非零元素的位置信息:")
print(two_row)
np.save('../Dataset42/data/coo.npy', two_row)

# # 将 NumPy 数组转换为 DataFrame
# df = pd.DataFrame(dense_matrix_lil)
# # 将 DataFrame 写入 CSV 文件
# df.to_csv('dense_matrix.csv', index=False)
# print("稠密矩阵已成功写入 dense_matrix.csv")

# ad = pd.read_csv('dense_matrix.csv')
# print(ad)
#
# co = np.load('E:\dataprocess\MOP\data\coo.npy', allow_pickle=True)
# print(co)
# indices = np.where(co[0] == 33)
# print(co[0,indices],co[1,indices])
# x = torch.tensor(np.array(co, dtype=int), dtype=torch.int)
# print(x)
