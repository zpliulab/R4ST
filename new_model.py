import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.nn import VGAE, GCNConv, SAGEConv
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn as nn

import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def process_data(root_path, device, x_dim, y_dim, train_genes, train_num, len_st):
    # 加载原始数据
    edge_index = torch.tensor(np.load(f"{root_path}/coo.npy"), dtype=torch.long).to(device)
    gene = np.load(f"{root_path}/gene_original.npy")
    
    # 创建掩码矩阵
    train_mask = torch.ones((x_dim, y_dim), dtype=torch.float32)
    train_mask[:train_num, train_genes:] = 0  # 需要预测的区域置0
    
    test_mask1 = torch.zeros((x_dim, y_dim), dtype=torch.float32)
    test_mask2 = torch.zeros((x_dim, y_dim), dtype=torch.float32)
    test_mask1[:len_st, train_genes:y_dim-2000] = 1  # 空转测试集
    test_mask2[len_st:train_num, train_genes:] = 1  # 单细胞测试集

    x = gene[:, :train_genes]
    x = torch.tensor(x, dtype=torch.float).to(device)
    y = torch.tensor(gene, dtype=torch.float).to(device)

    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask.to(device),
        test_mask1=test_mask1.to(device),
        test_mask2=test_mask2.to(device))

    del gene
    del train_mask
    del test_mask1
    del test_mask2
    del edge_index
    return data

class VariationalGCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 512)
        self.conv_mu = GCNConv(512, out_channels)
        self.conv_logstd = GCNConv(512, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)

class FeatureDecoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)
        
    def forward(self, z):
        return self.linear(z)

class InnerProductDecoder(torch.nn.Module):
    def forward(self, z, edge_index=None, sigmoid=True):
        adj = torch.matmul(z, z.t())
        return torch.sigmoid(adj) if sigmoid else adj

class CustomVGAE(VGAE):
    def __init__(self, encoder, feature_decoder, in_channels):
        super().__init__(encoder, InnerProductDecoder())
        self.feature_decoder = feature_decoder
        self.conv0 = SAGEConv(in_channels, 512)
        self.conv00 = SAGEConv(512, 1024)
        self.emb_encode = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU())
        
    def forward(self, x, edge_index):
        g1 = self.conv0(x, edge_index)
        g2 = self.conv00(g1, edge_index)
        z = self.encode(x, edge_index)

#        adj_recon = self.decoder(z)
        feat_recon = self.feature_decoder(z+g2)
        return feat_recon


def train(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    
    # 前向传播
    feat_recon = model(data.x, data.edge_index)
    
    # # 计算图重建损失
    # graph_loss = model.recon_loss(adj_recon, data.edge_index)
    
    # 计算特征重建损失
    feature_loss = torch.nn.MSELoss()(feat_recon * data.train_mask, data.y * data.train_mask)
    
    # 总损失
    # total_loss = graph_loss + 10 * feature_loss
    # total_loss.backward()
    # feature_loss += model.kl_loss()
    feature_loss.backward()
    optimizer.step()
    return feature_loss.item()

# #  # 加权
# def train(model, data, optimizer):
# 	model.train()
# 	optimizer.zero_grad()
	
# 	feat_recon = model(data.x, data.edge_index)
# 	feature_loss = torch.nn.MSELoss()(feat_recon * data.train_mask, data.y * data.train_mask)
# 	weights = torch.ones_like(data.train_mask)  # 初始化全为1
# 	weights[:1145] = 4  # 设置前2376行为6
# 	weighted_loss = feature_loss * weights
# 	weighted_loss = weighted_loss.mean()
# 	weighted_loss.backward()
# 	optimizer.step()
	
# 	return weighted_loss.item()

@torch.no_grad()
def test(model, data, epo):
    model.eval()
    feat_recon = model(data.x, data.edge_index)
    
    # 计算两个测试集的损失
    loss1 = torch.nn.MSELoss()(feat_recon * data.test_mask1, data.y * data.test_mask1)
    loss2 = torch.nn.MSELoss()(feat_recon * data.test_mask2, data.y * data.test_mask2)
    # if (epo+1) > 6000:
    if (epo+1) % 100 == 0:
        dataframe_o = pd.DataFrame(feat_recon.cpu())
        dataframe_o.to_csv(f"out_{epo+1}.csv")
    
    return loss1.item(), loss2.item()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = process_data('/home/myw/VISP/Dataset41', device, x_dim=16000, y_dim=3000, train_genes=950, train_num=14000, len_st=6000)
    torch.cuda.empty_cache()
    print(data)
    # emb_sp =  torch.FloatTensor(np.load('/home/myw/scGPT_spatial/scRNA_seq_emb/SToFM/preprocessing/ce_emb.npy', allow_pickle=True)).to(device)
    # emb_sc = torch.zeros(10000, 256,
    #                  dtype=emb_sp.dtype,
    #                  device=emb_sp.device)   # 单细胞部分补零
    # emb = torch.cat([emb_sp, emb_sc], dim=0)
    
    # 初始化模型
    encoder = VariationalGCNEncoder(in_channels=data.x.shape[1], out_channels=1024).to(device)
    feature_decoder = FeatureDecoder(1024, data.y.shape[1]).to(device)
    model = CustomVGAE(encoder, feature_decoder, in_channels=data.x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    # 0.00001
    # 10 次不下降 → lr *= 0.1
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # 训练循环
    train_losses = []
    test_loss1 = []
    test_loss2 = []
    best_test1 = float('inf')
    patience = 50
    counter = 0
    best_model_state = None
    for epoch in range(30000):
        loss = train(model, data, optimizer)
        t1, t2 = test(model, data, epoch)
        # 打印日志
        print(f'Epoch {epoch:03d} | Train Loss: {loss:.6f} | '
              f'Test1 Loss: {t1} | Test2 Loss: {t2:.6f} | '
              f"LR:{optimizer.param_groups[0]['lr']:.2e} | ")
        # scheduler.step(t1)
        # 记录损失
        train_losses.append(loss)
        test_loss1.append(t1)
        test_loss2.append(t2)
        if (epoch+1) % 50 == 0:
            checkpoint = {'epoch': epoch+1,'model_state_dict': model.state_dict(),
                          'optimizer_state_dict': optimizer.state_dict(),
                          'loss': loss,
                          't1':t1}
            torch.save(checkpoint,
               f'/home/myw/VISP/model/ckpt_epoch{epoch+1}_{checkpoint["t1"]:.4f}.pth')
        # if t1 < best_test1:
        #     best_test1 = t1
        #     counter = 0
        #     best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        # else:
        #     counter += 1
        # if counter >= patience:
        #     print(f'Early stopping at epoch {epoch+1}')
        #     break
        torch.cuda.empty_cache()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        feat_recon = model(data.x, data.edge_index)
    predicted_values = feat_recon.cpu()
    df = pd.DataFrame(predicted_values)
    df.to_csv('predicted_gene_expression.csv')
    print("Early-stopped model prediction saved -> predicted_gene_expression.csv")

    # 绘制损失曲线
    plt.figure(figsize=(12, 6))
    # plt.plot(train_losses, label='Training Loss')
    plt.plot(test_loss1, label='st_loss')
    # plt.plot(test_loss2, label='sc_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Testing Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.show()
    plt.savefig('loss_curves.png', bbox_inches='tight')
    
if __name__ == "__main__":
    main()