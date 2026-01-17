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
    # load original data
    edge_index = torch.tensor(np.load(f"{root_path}/coo.npy"), dtype=torch.long).to(device)
    gene = np.load(f"{root_path}/gene_expression.npy")
    
    # Create mask matrix
    train_mask = torch.ones((x_dim, y_dim), dtype=torch.float32)
    train_mask[:train_num, train_genes:] = 0  
    
    test_mask1 = torch.zeros((x_dim, y_dim), dtype=torch.float32)
    test_mask2 = torch.zeros((x_dim, y_dim), dtype=torch.float32)
    test_mask1[:len_st, train_genes:y_dim-2000] = 1  
    test_mask2[len_st:train_num, train_genes:] = 1 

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

        adj_recon = self.decoder(z)
        feat_recon = self.feature_decoder(z+g2)
        return adj_recon, feat_recon


def train(model, data, optimizer, w_graph=0, w_kl=0):
    model.train()
    optimizer.zero_grad()
    
    adj_recon, feat_recon = model(data.x, data.edge_index)

    graph_loss = model.recon_loss(adj_recon, data.edge_index)
    feature_loss = torch.nn.MSELoss()(feat_recon * data.train_mask, data.y * data.train_mask)
    total_loss = feature_loss + w_graph * graph_loss + w_kl * model.kl_loss()
    total_loss.backward()
    # feature_loss.backward()
    optimizer.step()
    return feature_loss.item()


@torch.no_grad()
def test(model, data, epo):
    model.eval()
    _, feat_recon = model(data.x, data.edge_index)
    
    loss1 = torch.nn.MSELoss()(feat_recon * data.test_mask1, data.y * data.test_mask1)
    loss2 = torch.nn.MSELoss()(feat_recon * data.test_mask2, data.y * data.test_mask2)
    
    return loss1.item(), loss2.item()

def reconstruction(data_path, device, patience=10, num_epo=10000, x_dim=14203, y_dim=2252, train_genes=200, train_num=10000, len_st=6963):
    data = process_data(data_path, device, x_dim, y_dim, train_genes, train_num, len_st)
    torch.cuda.empty_cache()
    print(data)

    encoder = VariationalGCNEncoder(in_channels=data.x.shape[1], out_channels=1024).to(device)
    feature_decoder = FeatureDecoder(1024, data.y.shape[1]).to(device)
    model = CustomVGAE(encoder, feature_decoder, in_channels=data.x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00001)

    train_losses = []
    test_loss1 = []
    test_loss2 = []
    best_test1 = float('inf')
    patience = patience
    counter = 0
    best_model_state = None
    for epoch in range(num_epo):
        loss = train(model, data, optimizer)
        t1, t2 = test(model, data, epoch)
        print(f'Epoch {epoch:03d} | Train Loss: {loss:.6f} | '
              f'Test1 Loss: {t1} | Test2 Loss: {t2:.6f} | '
              f"LR:{optimizer.param_groups[0]['lr']:.2e} | ")

        train_losses.append(loss)
        test_loss1.append(t1)
        test_loss2.append(t2)
        if t1 < best_test1:
            best_test1 = t1
            counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
        if counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
        torch.cuda.empty_cache()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        _, feat_recon = model(data.x, data.edge_index)
    predicted_values = feat_recon.cpu()
    df = pd.DataFrame(predicted_values)
    df.to_csv('predicted_gene_expression.csv')
    print("Early-stopped model prediction saved -> predicted_gene_expression.csv")
