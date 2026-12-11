import torch
from torch_geometric.loader import DataLoader
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.nn import Linear, ReLU, Dropout
from torch.nn import Linear, Sequential, ReLU
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp, global_add_pool as gaddp, SAGPooling
from torch_geometric.nn import global_add_pool as gsp
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, AttentionalAggregation, GraphConv, GATv2Conv, TransformerConv
from sklearn.utils.class_weight import compute_class_weight
import time
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, balanced_accuracy_score, \
    average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau
from torch_geometric.nn import LayerNorm, GraphNorm
from sklearn.manifold import TSNE
import gvp
from torch.utils.data.sampler import WeightedRandomSampler
import random
from torch.utils.data.sampler import Sampler
from sklearn.metrics import precision_score, recall_score
import hyperopt
from hyperopt import hp, fmin, tpe, Trials, space_eval, STATUS_OK
from hyperopt import anneal, rand
from torch_geometric.nn import SAGEConv
from torch_geometric.nn.models import GraphSAGE
from torch_geometric.nn import SAGEConv
from torch_geometric.nn.models import GraphSAGE
import gc
from matplotlib.backends.backend_pdf import PdfPages
from itertools import chain
from mordred import Calculator, descriptors
from rdkit.Chem import PandasTools
import pandas as pd
from rdkit import Chem
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from rdkit.Chem import AllChem
from rdkit import DataStructs
from rdkit.Chem import MACCSkeys
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io
import os


import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pickle

print(torch.cuda.is_available()) 

def random_remove_sample(dataset, rmlable=0, rmpersent=0.2):
    np.random.shuffle(dataset) 
    indices_y_0 = [i for i, data in enumerate(dataset) if data.y == rmlable]
    num_to_remove = int(len(indices_y_0) * rmpersent)
    indices_to_remove = random.sample(indices_y_0, num_to_remove)
    new_dataset = [data for i, data in enumerate(dataset) if i not in indices_to_remove]
    return new_dataset


def set_seed(seed=1234):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_targes(indataset):
    y_all = []
    for data in indataset:
        y_all.append(data.y.numpy()) 
    y_all = np.concatenate(y_all) 
    return y_all


def test_loader_in_one_batch(test_dataloader: DataLoader, inf: str):
    num_nodes_per_mol = []
    batch_smiles = {}
    batch_cid = {}
    for n, data in enumerate(test_dataloader):
        target = data.y  
        cls_idx, cls_counts = np.unique(target.numpy(), return_counts=True)
        cls_idx = [int(i) for i in cls_idx]
        cls_counts = [int(i) for i in cls_counts]
        num_nodes_per_batch = torch.tensor(np.bincount(data.batch))  
        num_nodes_per_mol.append(num_nodes_per_batch)
        batch_smiles[n] = data.smiles
        batch_cid[n] = data.cid
    return num_nodes_per_mol, batch_smiles, batch_cid



def balance_type(targets, balancenum=3):
    cls_counts = np.bincount(targets)
    max_count = max(cls_counts)
    min_count = min(cls_counts)
    if max_count >= balancenum * min_count:  
        print("样本不平衡，使用类平衡采样")
        return True
    else:
        print("样本平衡,普通采样") 
        return False


def imbalance_sampler(targets, mode='inverse', seed=1234):
    set_seed(seed)
    cls_counts = np.bincount(targets)
    cls_weights = None
    if mode == 'inverse':
        cls_weights = 1. / cls_counts
    elif mode == 'effective':
        beta = (len(targets) - 1) / len(targets)
        cls_weights = (1.0 - beta) / (1.0 - np.power(beta, cls_counts))
    assert cls_weights is not None  
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(cls_weights[targets], len(targets), replacement=True, generator = generator)


class RandomCycleIter:
    def __init__(self, data, test_mode=False):
        self.data_list = list(data)
        self.length = len(self.data_list) 
        self.i = self.length - 1 
        self.test_mode = test_mode 
    def __iter__(self):
        return self 
    def __next__(self):
        self.i += 1 
        if self.i == self.length: 
            self.i = 0 
            if not self.test_mode: 
                random.shuffle(self.data_list) 
        return self.data_list[self.i] 


def sample_generator(cls_iter, data_iter_list, n, num_samples_cls=1):
    i = 0
    j = 0
    while i < n:
        if j >= num_samples_cls:
            j = 0  
        if j == 0:
            temp_tuple = next(zip(*[data_iter_list[next(cls_iter)]] * num_samples_cls))
            yield temp_tuple[j]
        else:
            yield temp_tuple[j]
        i += 1
        j += 1


class ClassAwareSampler(Sampler):
    def __init__(self, targets, num_samples_cls=1):
        super().__init__() 
        num_classes = len(np.unique(targets))  
        self.class_iter = RandomCycleIter(range(num_classes))  
        cls_data_list = [list() for _ in range(num_classes)]  
        for i, label in enumerate(targets):
            cls_data_list[label].append(i)  
        self.data_iter_list = [RandomCycleIter(x) for x in cls_data_list]  
        self.num_samples = max([len(x) for x in cls_data_list]) * len(cls_data_list)  
        self.num_samples_cls = num_samples_cls 
    def __iter__(self):
        return sample_generator(self.class_iter, self.data_iter_list,
                                self.num_samples, self.num_samples_cls)
    def __len__(self):
        return self.num_samples 


def get_dataset_rm(dataset, train_persent=0.8, seed=1234, rmlable=0, rmpersent=0):
    np.random.seed(seed) 
    dataset = random_remove_sample(dataset, rmlable=rmlable, rmpersent=rmpersent)
    indices = np.arange(len(dataset)) 
    np.random.shuffle(indices) 
    shuffled_dataset = [dataset[i] for i in indices]
    train_size = int(np.round(train_persent * len(shuffled_dataset)))
    val_size = int((len(shuffled_dataset) - train_size)//2)
    train_dataset = shuffled_dataset[:train_size]
    remaining_dataset = shuffled_dataset[train_size:]
    val_dataset = remaining_dataset[:val_size]
    test_dataset = remaining_dataset[val_size:]
    train_target = get_targes(train_dataset)
    train_target.tolist().count(0)
    train_target.tolist().count(1)
    val_target = get_targes(val_dataset)
    val_target.tolist().count(0)
    val_target.tolist().count(1)
    test_target = get_targes(test_dataset)
    test_target.tolist().count(0)
    test_target.tolist().count(1)
    print(f"Train dataset lable 0 count: {train_target.tolist().count(0)}")
    print(f"Train dataset lable 1 count: {train_target.tolist().count(1)}")
    print(f"Val dataset lable 0 count: {val_target.tolist().count(0)}")
    print(f"Val dataset lable 1 count: {val_target.tolist().count(1)}")
    print(f"Test dataset lable 0 count: {test_target.tolist().count(0)}")
    print(f"Test dataset lable 1 count: {test_target.tolist().count(1)}")
    return train_dataset, train_target, val_dataset, val_target, test_dataset, test_target


def get_dataset(dataset, train_persent=0.8, seed=1234):
    np.random.seed(seed) 
    indices = np.arange(len(dataset))  
    np.random.shuffle(indices)  
    shuffled_dataset = [dataset[i] for i in indices]
    train_size = int(np.round(train_persent * len(shuffled_dataset)))
    val_size = int((len(shuffled_dataset) - train_size)//2)
    train_dataset = shuffled_dataset[:train_size]
    remaining_dataset = shuffled_dataset[train_size:]
    val_dataset = remaining_dataset[:val_size]
    test_dataset = remaining_dataset[val_size:]
    # ---- 获取dataloader
    train_target = get_targes(train_dataset)
    train_target.tolist().count(0)
    train_target.tolist().count(1)
    val_target = get_targes(val_dataset)
    val_target.tolist().count(0)
    val_target.tolist().count(1)
    test_target = get_targes(test_dataset)
    test_target.tolist().count(0)
    test_target.tolist().count(1)
    print(f"Train dataset lable 0 count: {train_target.tolist().count(0)}")
    print(f"Train dataset lable 1 count: {train_target.tolist().count(1)}")
    print(f"Val dataset lable 0 count: {val_target.tolist().count(0)}")
    print(f"Val dataset lable 1 count: {val_target.tolist().count(1)}")
    print(f"Test dataset lable 0 count: {test_target.tolist().count(0)}")
    print(f"Test dataset lable 1 count: {test_target.tolist().count(1)}")
    return train_dataset, train_target, val_dataset, val_target, test_dataset, test_target


def get_datasetloder(traindat, valdata, testdata, batch_size=256, balance=False, seed=1234):
    balanceS = balance
    if balanceS:
        set_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False, \
                                sampler=imbalance_sampler(train_target, mode='inverse', seed = seed))
        train_nodsize, train_smiles, train_cid = test_loader_in_one_batch(train_loader, inf='train dataset inverse sampling:')
        set_seed(seed)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False, \
                                sampler=imbalance_sampler(val_target, mode='inverse', seed = seed))
        val_nodsize, val_smiles, val_cid = test_loader_in_one_batch(val_loader, inf='val dataset inverse sampling:')
        set_seed(seed)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False, \
                                sampler=imbalance_sampler(test_target, mode='inverse', seed = seed))
        test_nodsize, test_smiles, test_cid = test_loader_in_one_batch(test_loader, inf='test dataset inverse sampling:')
    else:
        set_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        train_nodsize, train_smiles, train_cid = test_loader_in_one_batch(train_loader, inf='train dataset sampling:')
        set_seed(seed)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        val_nodsize, val_smiles, val_cid = test_loader_in_one_batch(val_loader, inf='val dataset sampling:')
        set_seed(seed)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        test_nodsize, test_smiles, test_cid = test_loader_in_one_batch(test_loader, inf='test dataset sampling:')
    return train_loader, val_loader, test_loader, train_nodsize, val_nodsize, test_nodsize, \
            train_smiles, val_smiles, test_smiles, train_cid, val_cid, test_cid



class weightFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(weightFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        if self.alpha is not None:
            targets = targets.type(torch.long)
            alpha = self.alpha.to(device)
            pt = torch.exp(-ce_loss.clamp(min=1e-12, max=1e+6))
            focal_loss = alpha[targets] * (1 - pt) ** self.gamma * ce_loss
            if self.reduction == 'mean':
                F_loss = focal_loss.mean()
            elif self.reduction == 'sum':
                F_loss = focal_loss.sum()
            else:
                F_loss = focal_loss
        else:
            F_loss = (1 - torch.exp(-ce_loss)) ** self.gamma * ce_loss
        return F_loss


def fpr_tpr_auc_info(truelabels, predprob):
    y_scores = []
    for i, arr in enumerate(predprob):
        if truelabels[i] == 1:
            y_score = arr[1]
        else:
            y_score = arr[0]
        y_scores.append(y_score)
    fpr, tpr, thresholds = roc_curve(truelabels, y_scores)
    pc, rc, th = precision_recall_curve(truelabels, y_scores)
    ap = average_precision_score(truelabels, y_scores)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc, pc, rc, th, ap


def weights_init_x(m, seed=1234):
    set_seed(seed)
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight) 
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_init_he(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, torch.nn.Conv2d) or isinstance(m, nn.Conv1d):
            torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)

def apply_tsne(features_dict):
    tsne_results = {}
    for epoch, features in features_dict.items():
        tsne = TSNE(n_components=2, random_state=0)
        features_2d = tsne.fit_transform(features)
        tsne_results[epoch] = features_2d
    return tsne_results

def plot_tsne(tsne_results, labels_dict, w=10, h=5, alpha=0.6, size=10, \
                savedir="output/", savename="pca_plot.pdf"):
    savepath = f"{savedir.rstrip('/')}/{savename}"
    pdf = PdfPages(savepath)   
    for epoch, features_2d in tsne_results.items():
        labels = labels_dict.get(epoch)
        plt.figure(figsize=(w, h))
        if labels is not None:
            # Assuming labels are 0 and 1 for binary classification
            scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='bwr', alpha=alpha,s=size)
            plt.colorbar(scatter, label='Label')
        else:
            plt.scatter(features_2d[:, 0], features_2d[:, 1], alpha=alpha, s=size)
        plt.title(f't-SNE Visualization of Feature Distribution at Epoch {epoch}')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        pdf.savefig()  
        plt.close() 
    print(f"feature tSNE plots saved to {savepath}")
    pdf.close()

def visualize_initial_features(train_loader, alpha=0.6, size=10, w=10, h=5, savedir="output/", savename="initial_plot.pdf"):
    model.eval() 
    with torch.no_grad():
        initial_features = []
        initial_labels = []
        for data in train_loader:
            # Use GPU
            data.to(device)
            out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool = model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
            initial_features.append(xo.cpu().numpy())
            initial_labels.append(data.y.cpu().numpy())
        initial_features = np.vstack(initial_features)
        initial_labels = np.concatenate(initial_labels)
        print(initial_features.shape)
        print(len(initial_labels))
    tsne = TSNE(n_components=2, random_state=0)
    initial_features_2d = tsne.fit_transform(initial_features)
    plt.figure(figsize=(w, h))
    plt.scatter(initial_features_2d[:, 0], initial_features_2d[:, 1], c=initial_labels, cmap='bwr', alpha=alpha, s=size)
    plt.title('t-SNE Visualization of Feature Distribution Before Training')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    savepath = f"{savedir.rstrip('/')}/{savename}"
    plt.savefig(savepath, format='pdf', bbox_inches='tight')
    plt.close()  
    print(f"initial features plot saved to {savepath}")

class Trainer:
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
    def train_one_epoch(self, train_loader):
        """
        Train the model for one epoch and compute the metrics.
        """
        self.model.train()
        true_labels, predicted_labels, predicted_probs, smiles_list, perms, scores = [], [], [], [], [], []
        features_x, labels_x = [], []
        gat_edge, pool_edgeidx, index_batch = [], [], []
        total_loss = 0
        count = 0  # To track number of batches
        for data in train_loader:
            data = data.to(self.device) # Move data to GPU/CPU
            self.optimizer.zero_grad()  # Clear previous gradients，
            out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool = self.model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
            # Calculating the loss and gradients
            loss = self.loss_fn(out, data.y)
            loss.backward()  # Backpropagate the loss
            self.optimizer.step()  # # Update optimizer parameters
            total_loss += loss.item()  # Accumulate the loss       
            # Store predictions and true labels for metrics
            prob_train = torch.nan_to_num(F.softmax(out, dim=1)) 
            pred_train = prob_train.argmax(dim=1)  
            true_labels.extend(data.y.cpu().numpy())
            predicted_probs.extend(prob_train.detach().cpu().numpy())
            predicted_labels.extend(pred_train.cpu().numpy())
            smiles_list.extend(data.smiles)
            if perm is not None:
                perms.append(perm.cpu())
            else:
                perms.append(None)         
            if score is not None:
                scores.append(score.cpu().detach())
            else:
                scores.append(None)            
            if eidx_pool is not None:
                pool_edgeidx.extend(eidx_pool.detach().cpu().numpy())
            else:
                pass 
            count += 1       
            features_x.extend(xo.detach().cpu().numpy())
            labels_x.extend(data.y.cpu().numpy())
            gat_edge.extend((edge_idx2, attn_wt2))
            index_batch.extend(batch_pool.cpu().numpy())           
        avg_loss = total_loss / count
        accuracy = accuracy_score(true_labels, predicted_labels)
        PC, RC, F1, _ = precision_recall_fscore_support(true_labels, predicted_labels, average='binary')
        balacc = balanced_accuracy_score(true_labels, predicted_labels)
        predicted_scores = [pscore[1] for pscore in predicted_probs]
        predicted_scores = np.nan_to_num(predicted_scores, nan=0).tolist()
        precision, recall, thresholds = precision_recall_curve(true_labels, predicted_scores)
        f1 = 2 * (precision * recall) / (precision + recall)
        return avg_loss, accuracy, PC, RC, F1, precision, recall, f1, balacc, smiles_list, perms, scores, features_x, \
            labels_x, true_labels, predicted_labels, predicted_probs, gat_edge, pool_edgeidx, index_batch

class Evaluator:
    def __init__(self, model, loss_fn, device):
        self.model = model
        self.loss_fn = loss_fn
        self.device = device
    def evaluate_one_epoch(self, test_loader):
        """
        Evaluate the model for one epoch and compute the metrics.
        """
        self.model.eval()  # Set the model to evaluation mode
        true_labels, predicted_labels, predicted_probs, smiles_list, perms, scores = [], [], [], [], [], []
        features_x, labels_x = [], []
        gat_edge, pool_edgeidx, index_batch = [], [], []
        total_loss = 0
        SMILES = ''
        count = 0  
        with torch.no_grad():  # Disable gradient computation
            for data in test_loader:
                data = data.to(self.device)
                # Passing the node features and the connection info
                out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool = self.model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
                # Calculating the loss and gradients
                loss = self.loss_fn(out, data.y)
                total_loss += loss.item()  # Accumulate the loss
                # Store predictions and true labels for metrics
                prob = torch.nan_to_num(F.softmax(out, dim=1))
                pred = prob.argmax(dim=1) 
                true_labels.extend(data.y.cpu().numpy())  # data.y.item()
                predicted_probs.extend(prob.detach().cpu().numpy())
                predicted_labels.extend(pred.cpu().numpy())
                smiles_list.extend(data.smiles)
                if perm is not None:
                    perms.append(perm.cpu())
                else:
                    perms.append(None)               
                if score is not None:
                    scores.append(score.cpu().detach())
                else:
                    scores.append(None)                
                if eidx_pool is not None:
                    pool_edgeidx.extend(eidx_pool.detach().cpu().numpy())
                SMILES += ' '.join(data.smiles) + ' '
                count += 1
                features_x.extend(xo.detach().cpu().numpy())
                labels_x.extend(data.y.cpu().numpy())
                gat_edge.extend((edge_idx2, attn_wt2))
                index_batch.extend(batch_pool.cpu().numpy())
        SMILES = SMILES.strip().split()
        T, Y, P = map(str, true_labels), map(str, predicted_labels), map(str, predicted_probs)
        predictions = '\n'.join(['\t'.join(x) for x in zip(SMILES, T, Y, P)])
        avg_loss = total_loss / count   
        accuracy = accuracy_score(true_labels, predicted_labels)
        PC, RC, F1, _ = precision_recall_fscore_support(true_labels, predicted_labels, average='binary')
        balacc = balanced_accuracy_score(true_labels, predicted_labels)
        predicted_scores = [pscore[1] for pscore in predicted_probs]
        fpr, tpr, thresholds1 = roc_curve(true_labels, predicted_scores)
        roc_auc = auc(fpr, tpr)
        ap = average_precision_score(true_labels, predicted_scores)
        precision, recall, thresholds2 = precision_recall_curve(true_labels, predicted_scores)
        f1 = 2 * (precision * recall) / (precision + recall)
        return avg_loss, accuracy, PC, RC, F1, precision, recall, f1, balacc, fpr, tpr, roc_auc, ap, smiles_list, \
            perms, scores, features_x, labels_x, predictions, true_labels, predicted_labels, predicted_probs, \
            gat_edge, pool_edgeidx, index_batch

def run_train_and_evalua(model, train_loader, test_loader, optimizer, loss_fn, device, epochs=100, scheduler=None, stopnum=10, seed=1234):
    trainer = Trainer(model, optimizer, loss_fn, device)
    evaluator = Evaluator(model, loss_fn, device)
    best_val_loss = float('inf')  
    best_val_auc = 0 
    best_f1 = 0
    best_epoch = 0  
    best_model_state = None    
    features_dict, labels_dict = {}, {}
    loss_trains, acc_trains, balacc_trains, perms_trains, scores_trains = [], [], [], [], []
    trueLable_trains, preLable_trains, preProb_trains = [], [], []
    features_x_trains, labels_x_trains = [], []
    gat_edge_trains, smiles_trains, pool_edgeidx_trains, index_batch_trains = [], [], [], []
    loss_tests, acc_tests, balacc_tests, roc_aucs, fpr_tests, tpr_tests = [], [], [], [], [], []
    precision_tests, recall_tests, f1_tests, ap_tests = [], [], [], []
    PC_tests, RC_tests, F1_tests = [], [], [] 
    perms_tests, scores_tests, features_x_tests, labels_x_tests = [], [], [], []
    predictions_tests, trueLable_tests, preLable_tests, preProb_tests = [], [], [], []
    gat_edge_tests, smiles_tests, pool_edgeidx_tests, index_batch_tests = [], [], [], []
    for epoch in range(epochs):
        set_seed(seed) 
        print(f"-------- 第 {epoch} 轮训练开始 --------")
        # Train for one epoch
        train_loss, train_acc, train_PC, train_RC, train_F1, \
        train_precision, train_recall, train_f1, train_balacc, \
        train_smiles_list, train_perms, train_scores, \
        train_features_x, train_labels_x, train_Tlable, train_Plable, train_prob, train_gat_edge, train_pool_edgeidx, train_batch_index = trainer.train_one_epoch(train_loader)
        # print(f"Epoch {epoch} - Train Loss: {train_loss:.2f}  Train Accuracy: {train_acc:.2f}  Train F1: {train_f1:.2f}")        
        # torch.cuda.empty_cache()
        print("Epoch: [{0}]\tTraining Loss: [{1:.2f}]".format(epoch, train_loss))
        loss_trains.append(train_loss)
        acc_trains.append(train_acc)
        balacc_trains.append(train_balacc)
        perms_trains.append(train_perms)
        scores_trains.append(train_scores)
        trueLable_trains.append(train_Tlable)
        preLable_trains.append(train_Plable)
        preProb_trains.append(train_prob)
        features_x_trains.append(train_features_x)
        labels_x_trains.append(train_labels_x)
        gat_edge_trains.append(train_gat_edge)
        smiles_trains.append(train_smiles_list)  
        pool_edgeidx_trains.append(train_pool_edgeidx)     
        index_batch_trains.append(train_batch_index)             
        features_dict[epoch] = np.vstack(train_features_x)
        labels_dict[epoch] = train_labels_x
        test_loss, test_acc, test_PC, test_RC, test_F1, test_precision, test_recall, test_f1, \
        test_balacc, test_fpr, test_tpr, roc_auc, ap, test_smiles_list, test_perms, test_scores, \
        test_features_x, test_labels_x, predictions, test_Tlable, test_Plable, test_prob, test_gat_edge, \
        test_pool_edgeidx, test_batch_index = evaluator.evaluate_one_epoch(test_loader)   
        print("Epoch: [{0}]\tTesting Loss: [{1:.2f}]".format(epoch, test_loss))
        print("Epoch: [{0}]\tTesting acc: [{1:.2f}]".format(epoch, test_acc))
        print("Epoch: [{0}]\tTesting precision: [{1:.2f}]".format(epoch, test_PC))
        print("Epoch: [{0}]\tTesting recall: [{1:.2f}]".format(epoch, test_RC))
        print("Epoch: [{0}]\tTesting f1: [{1:.2f}]".format(epoch, test_F1))
        print("Epoch: [{0}]\tTesting balacc: [{1:.2f}]".format(epoch, test_balacc))        
        print("Epoch: [{0}]\tTesting roc_auc: [{1:.2f}]".format(epoch, roc_auc))
        print("Epoch: [{0}]\tTesting AP: [{1:.2f}]".format(epoch, ap))        
        loss_tests.append(test_loss)
        acc_tests.append(test_acc)
        balacc_tests.append(test_balacc)
        roc_aucs.append(roc_auc)
        fpr_tests.append(test_fpr)
        tpr_tests.append(test_tpr)
        precision_tests.append(test_precision)
        recall_tests.append(test_recall)
        f1_tests.append(test_f1)
        ap_tests.append(ap)
        PC_tests.append(test_PC)
        RC_tests.append(test_RC)
        F1_tests.append(test_F1)
        trueLable_tests.append(test_Tlable)
        preLable_tests.append(test_Plable)
        preProb_tests.append(test_prob)
        perms_tests.append(test_perms)
        scores_tests.append(test_scores)
        features_x_tests.append(test_features_x)
        labels_x_tests.append(test_labels_x)
        predictions_tests.append(predictions)
        gat_edge_tests.append(test_gat_edge)
        smiles_tests.append(test_smiles_list)
        pool_edgeidx_tests.append(test_pool_edgeidx)
        index_batch_tests.append(test_batch_index)
        # Scheduler step
        if scheduler:
            scheduler.step(test_loss)                
        # Early stopping mechanism
        if test_loss < best_val_loss:  
            best_val_loss = test_loss
            epochs_without_improvement = 0  
        else:
            epochs_without_improvement += 1       
        if test_F1 > best_val_auc and test_F1 != 1:  # roc_auc
            best_val_auc = test_F1
            best_epoch = epoch
            best_model_state = model.state_dict()       
        if epochs_without_improvement >= stopnum:
            print(f"Early stopping at epoch {epoch}")
            break
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model, features_dict, labels_dict, loss_trains, acc_trains, balacc_trains, perms_trains, \
            scores_trains, features_x_trains, labels_x_trains, trueLable_trains,  \
            preLable_trains, preProb_trains, loss_tests, acc_tests, balacc_tests, roc_aucs, \
            fpr_tests, tpr_tests, precision_tests, recall_tests, f1_tests, ap_tests, \
            PC_tests, RC_tests, F1_tests, trueLable_tests, preLable_tests, preProb_tests, \
            perms_tests, scores_tests, features_x_tests, labels_x_tests, predictions_tests, \
            best_val_auc, best_epoch, gat_edge_trains, smiles_trains, gat_edge_tests, smiles_tests, \
            pool_edgeidx_trains, pool_edgeidx_tests, index_batch_trains, index_batch_tests

class TrainerH:
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
    def train_one_epoch(self, train_loader):
        """
        Train the model for one epoch and compute the metrics.
        """
        self.model.train()
        true_labels, predicted_labels, predicted_probs = [], [], []
        total_loss = 0
        count = 0  # To track number of batches
        for data in train_loader:
            data = data.to(self.device) # Move data to GPU/CPU
            self.optimizer.zero_grad()  # Clear previous gradients
            out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_index = self.model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
            # Calculating the loss and gradients
            loss = self.loss_fn(out, data.y)
            loss.backward() 
            self.optimizer.step()  # # Update optimizer parameters 
            total_loss += loss.item()  # Accumulate the loss       
            # Store predictions and true labels for metrics
            prob_train = torch.nan_to_num(F.softmax(out, dim=1)) 
            pred_train = prob_train.argmax(dim=1)    
            true_labels.extend(data.y.cpu().numpy())
            predicted_probs.extend(prob_train.detach().cpu().numpy())
            predicted_labels.extend(pred_train.cpu().numpy())
            count += 1            
        # Calculate average loss for the epoch
        avg_loss = total_loss / count
        # Calculate metrics for the epoch
        accuracy = accuracy_score(true_labels, predicted_labels)
        balacc = balanced_accuracy_score(true_labels, predicted_labels)
        return avg_loss, accuracy, balacc

class EvaluatorH:
    def __init__(self, model, loss_fn, device):
        self.model = model
        self.loss_fn = loss_fn
        self.device = device
    def evaluate_one_epoch(self, test_loader):
        """
        Evaluate the model for one epoch and compute the metrics.
        """
        self.model.eval()  # Set the model to evaluation mode
        true_labels, predicted_labels, predicted_probs = [], [], []
        total_loss = 0
        count = 0  
        with torch.no_grad():  # Disable gradient computation
            for data in test_loader:
                data = data.to(self.device)
                # Passing the node features and the connection info
                out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_index = self.model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
                # Calculating the loss and gradients
                loss = self.loss_fn(out, data.y)
                total_loss += loss.item()  # Accumulate the loss
                # Store predictions and true labels for metrics
                prob = torch.nan_to_num(F.softmax(out, dim=1))  
                pred = prob.argmax(dim=1)  
                true_labels.extend(data.y.cpu().numpy())  # data.y.item()
                predicted_probs.extend(prob.detach().cpu().numpy())
                predicted_labels.extend(pred.cpu().numpy())
                count += 1
        # Calculate average loss for the epoch
        avg_loss = total_loss / count   
        # Calculate metrics for the epoch
        accuracy = accuracy_score(true_labels, predicted_labels)
        balacc = balanced_accuracy_score(true_labels, predicted_labels)
        # Calculate ROC AUC and Average Precision (AP)
        predicted_scores = [pscore[1] for pscore in predicted_probs]
        predicted_scores = np.nan_to_num(predicted_scores, nan=0).tolist()
        fpr, tpr, thresholds1 = roc_curve(true_labels, predicted_scores)
        roc_auc = auc(fpr, tpr)
        return avg_loss, accuracy, balacc, roc_auc

def run_train_and_evalua_H(model, train_loader, test_loader, optimizer, loss_fn, device, epochs, scheduler=None, stopnum=10, seed=1234):
    trainer = TrainerH(model, optimizer, loss_fn, device)
    evaluator = EvaluatorH(model, loss_fn, device)
    best_val_loss = float('inf')  
    best_val_auc = 0 
    best_epoch = 0 
    epochs_without_improvement = 0  
    best_model_state = None       
    loss_trains, acc_trains, balacc_trains = [], [], []
    loss_tests, acc_tests, balacc_tests, roc_aucs = [], [], [], []
    for epoch in range(epochs):
        set_seed(seed)
        print(f"-------- 第 {epoch} 轮训练开始 --------")
        # Train for one epoch
        train_loss, train_acc, train_balacc = trainer.train_one_epoch(train_loader)       
        loss_trains.append(train_loss)
        acc_trains.append(train_acc)
        balacc_trains.append(train_balacc)           
        # Evaluate for one epoch
        test_loss, test_acc, test_balacc, roc_auc = evaluator.evaluate_one_epoch(test_loader)                
        loss_tests.append(test_loss)
        acc_tests.append(test_acc)
        balacc_tests.append(test_balacc)
        roc_aucs.append(roc_auc)
        # Scheduler step
        if scheduler:
            scheduler.step(test_loss)                
        # Early stopping mechanism
        if test_loss < best_val_loss:  
            best_val_loss = test_loss
            epochs_without_improvement = 0  
        else:
            epochs_without_improvement += 1       
        # Save the best model based on ROC AUC
        if roc_auc > best_val_auc and roc_auc != 1:
            best_val_auc = roc_auc
            best_epoch = epoch
            best_model_state = model.state_dict()       
        if epochs_without_improvement >= stopnum:
            print(f"Early stopping at epoch {epoch}")
            break
    model.load_state_dict(best_model_state)
    bal_acc = balacc_tests[best_epoch]
    acc = acc_tests[best_epoch]
    tloss = loss_tests[best_epoch]
    auc = roc_aucs[best_epoch]
    return model, loss_trains, acc_trains, balacc_trains, loss_tests, acc_tests, balacc_tests, roc_aucs, \
            bal_acc, acc, tloss, auc

def objective(params):
    gvpdrop = params['gvpdrop'] 
    gat_hidden_channel = params['gat_hidden_channel'] 
    gat_out_channel = params['gat_out_channel'] 
    head = params['head'] 
    negative_slope = params['negative_slope'] 
    gatdropout = params['gatdropout'] 
    pratio = params['pratio'] 
    hidden_dim = params['hidden_dim'] 
    fgout_dim = params['fgout_dim'] 
    fgdropout = params['fgdropout'] 
    lin_hidden_channel = params['lin_hidden_channel'] 
    dropout = params['dropout'] 
    lr = params['lr'] 
    weight_decay = params['weight_decay'] 
    batch_size = params['batch_size'] 
    gamma = params['gamma'] 
    balanceS=balance_type(train_target, balancenum=3) 
    set_seed(seed)
    train_loader, val_loader, test_loader, \
    train_nodsize, val_nodsize, test_nodsize, \
    train_smiles, val_smiles, test_smiles, \
    train_cid, val_cid, test_cid = get_datasetloder(train_dataset, \
                                                val_dataset, test_dataset, \
                                                batch_size=batch_size, \
                                                balance=balanceS, seed=seed)
    model = GCTN3D(
        node_in_dim=[98, 1],
        node_h_dim=[128, 32],
        edge_in_dim=[16, 1],
        edge_h_dim=[32, 1],
        gvpdrop=gvpdrop,
        gat_hidden_channel=gat_hidden_channel,
        gat_out_channel=gat_out_channel,
        head=head,
        negative_slope=negative_slope,
        gatdropout=gatdropout,
        edge_dim=12,
        pratio=pratio,
        ecfp_dim=1024,
        hidden_dim=hidden_dim,
        pubchem_dim=881,
        fgout_dim=fgout_dim,
        fgdropout=fgdropout,
        lin_hidden_channel=lin_hidden_channel,
        dropout=dropout,
        num_class=2 
    )   
    torch.manual_seed(seed)
    model.apply(weights_init_x)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)   
    y_train = [int(data.y) for data in train_dataset]
    class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
    class_weights = torch.FloatTensor(class_weights).to(device)    
    loss_fn = weightFocalLoss(alpha=class_weights, gamma=gamma).to(device)   
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)    
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=5, min_lr=1e-5)    
    model, loss_trains, acc_trains, balacc_trains, \
    loss_tests, acc_tests, balacc_tests, roc_aucs, \
    bal_acc, acc, tloss, auc = run_train_and_evalua_H(model, train_loader, val_loader, optimizer, loss_fn, device, epochs, scheduler, stopnum, seed=seed)   
    return {
        'balanced_accuracy': -bal_acc,                  
        'accuracy': -acc,        
        'loss': tloss,          
        'roc_auc': -auc,  
        'status': STATUS_OK             
    }

def unpack_vals(vals):
    return {key: val[0] if isinstance(val, list) and len(val) == 1 else val for key, val in vals.items()}


def sort_trial(trials, value='roc_auc'):
    sorted_trials = sorted(trials.trials, key=lambda trial: trial['result'][value])
    for i, trial in enumerate(sorted_trials):
        unpacked_vals = unpack_vals(trial['misc']['vals'])
        params_actual = space_eval(space, unpacked_vals)
        print(f"Trial {i}:")
        print(f"  Params (actual): {params_actual}")
        print(f"  Loss: {trial['result']['loss']}")
        print(f"  Balanced Accuracy: {trial['result']['balanced_accuracy']}")
        print(f"  Accuracy: {trial['result']['accuracy']}")
        print(f"  AUC: {trial['result']['roc_auc']}")
        print("-" * 40)


def get_mord(smiles):
    smiles_list = list(chain.from_iterable(smiles.values()))
    unique_list = np.unique(smiles_list).tolist() 
    molecules = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in unique_list]
    calc = Calculator(descriptors, ignore_3D=True)
    mord = pd.DataFrame(calc.pandas(molecules)) 
    return mord, unique_list

def convert_to_nan(val):
    try:
        return pd.to_numeric(val, errors='raise')
    except:
        return np.nan


def clean_modrd_pca(trainmord=None, testmord=None, numpca=2):
    scaler = MinMaxScaler() 
    pca = PCA(n_components=numpca) 
    train_result = trainmord.applymap(lambda x: 1 if x is True else (0 if x is False else x))
    train_result = train_result.applymap(convert_to_nan) 
    train_result.replace([np.inf, -np.inf], 0, inplace=True) 
    train_result = train_result.fillna(0) 
    train_result_scaled = scaler.fit_transform(train_result)        
    train_pca = pca.fit_transform(train_result_scaled)
    train_pca_df = pd.DataFrame(train_pca , columns=['PC1', 'PC2']) 
    test_result = testmord.applymap(lambda x: 1 if x is True else (0 if x is False else x))
    test_result = test_result.applymap(convert_to_nan)
    test_result.replace([np.inf, -np.inf], 0, inplace=True)
    test_result = test_result.fillna(0)   
    test_result_scaled = scaler.transform(test_result)        
    test_pca = pca.transform(test_result_scaled)
    test_pca_df = pd.DataFrame(test_pca , columns=['PC1', 'PC2']) 
    return train_result, train_result_scaled, train_pca_df, \
            test_result, test_result_scaled, test_pca_df 


def plot_pca(w=10, h=5, pcadat=None, color='blue', size=10, alpha=0.6):
    plt.figure(figsize=(w, h)) 
    plt.scatter(pcadat['PC1'], pcadat['PC2'], c=color, s=size, alpha=alpha)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA of Descriptors')
    plt.show()
    

def mord_euclidean_radius(trainnom=None, radnum=95, testnom=None):
    center = np.mean(trainnom, axis=0)
    dist2cent = np.linalg.norm(trainnom - center, axis=1)
    radius = np.percentile(dist2cent, radnum) 
    d2c_test = np.linalg.norm(testnom - center, axis=1)
    is_in_ad = d2c_test <= radius
    out_ad_indices = np.where(~is_in_ad)[0] 
    if len(out_ad_indices) > 0:
        pass
    else:
        pass
    return is_in_ad, out_ad_indices
    

def mord_euclidean(trainnom=None, testnom=None):
    center = np.mean(trainnom, axis=0)
    dist2cent = np.linalg.norm(trainnom - center, axis=1)
    scaler = MinMaxScaler()
    dist2cent_norm = scaler.fit_transform(dist2cent.reshape(-1, 1)).flatten()
    min_distance = np.min(dist2cent_norm)
    max_distance = np.max(dist2cent_norm)   
    d2c_test = np.linalg.norm(testnom - center, axis=1)
    d2c_test_norm = scaler.transform(d2c_test.reshape(-1, 1)).flatten()
    is_in_ad = (d2c_test_norm >= min_distance) & (d2c_test_norm <= max_distance)
    out_ad_indices = np.where(~is_in_ad)[0] 
    if len(out_ad_indices) > 0:
        print(f"Compounds out of AD: {len(out_ad_indices)}")
        print(f"Indices of compounds out of AD: {out_ad_indices}")
    else:
        print("All compounds are within the domain of applicability.")
    return is_in_ad, out_ad_indices
    

def pca_train_test_ad(w=10, h=5, trainpca=None, testpca=None, inad=None, color='blue', incolor='red', \
                        outcolor='green', size=10, alpha=0.6, \
                        savedir="output/", savename="pca_plot.pdf"): 
    plt.figure(figsize=(w, h))
    plt.scatter(trainpca['PC1'], trainpca['PC2'], \
                color=color, alpha=alpha, label='Train data')
    plt.scatter(testpca.loc[inad, 'PC1'], testpca.loc[inad, 'PC2'], \
                color=incolor, alpha=alpha, label='In DOA')
    if np.any(~inad):
        plt.scatter(testpca.loc[~inad, 'PC1'], testpca.loc[~inad, 'PC2'], \
                color=outcolor, alpha=alpha, label='Out of DOA')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA of Descriptors')
    plt.legend()
    savepath = f"{savedir.rstrip('/')}/{savename}"
    plt.savefig(savepath, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"PCA plot saved to {savepath}")


def ecfp2sim_from_smiles(smiles, R = 2, L = 2**10, includeChirality = False):  
    smiles_list = list(chain.from_iterable(smiles.values()))
    unique_list = np.unique(smiles_list).tolist() 
    molecules = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in unique_list] 
    fpgen = AllChem.GetMorganGenerator(radius = R,fpSize = L, \
                                    includeChirality = includeChirality)
    ecfps = [fpgen.GetFingerprint(mol) for mol in molecules]   
    return ecfps, np.array(unique_list)


def maccs2sim_from_smiles(smiles): 
    smiles_list = list(chain.from_iterable(smiles.values()))
    unique_list = np.unique(smiles_list).tolist()
    molecules = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in unique_list]
    maccs_fps = [MACCSkeys.GenMACCSKeys(mol) for mol in molecules]   
    return maccs_fps, np.array(unique_list)


def ecfp_sim(train_ecfps, test_ecfps, threshold = 0.35):
    similarities = []
    for test_fp in test_ecfps:
        sim_row = [DataStructs.TanimotoSimilarity(test_fp, train_fp) \
                        for train_fp in train_ecfps]
        similarities.append(sim_row)
    sim_matrix = np.array(similarities)
    is_in_ad = np.any(sim_matrix >= threshold, axis=1) 
    out_ad_indices = np.where(~is_in_ad)[0] 
    if len(out_ad_indices) > 0:
        pass
    else:
        pass
    return is_in_ad, out_ad_indices


def ecfp_pca(trainecfp=None, testecfp=None, numpca=2):
    scaler = MinMaxScaler() 
    pca = PCA(n_components=numpca) 
    train_result = pd.DataFrame(np.array(trainecfp))
    train_pca = pca.fit_transform(train_result)
    train_pca_df = pd.DataFrame(train_pca , columns=['PC1', 'PC2']) 
    test_result = pd.DataFrame(np.array(testecfp))
    test_pca = pca.transform(test_result)
    test_pca_df = pd.DataFrame(test_pca , columns=['PC1', 'PC2']) 
    return train_result, train_pca_df, test_result, test_pca_df 


def ecfp_tsne(trainecfp=None, testecfp=None, numpca=2):
    combined_ecfp = np.vstack([trainecfp, testecfp]) 
    tsne = TSNE(n_components=numpca, random_state=42)
    tsne_result = tsne.fit_transform(combined_ecfp) 
    train_tsne = tsne_result[:len(trainecfp)] 
    test_tsne = tsne_result[len(trainecfp):]
    train_tsne_df = pd.DataFrame(train_tsne, columns=['PC1', 'PC2'])
    test_tsne_df = pd.DataFrame(test_tsne, columns=['PC1', 'PC2'])
    return train_tsne_df, test_tsne_df


def run_test(model, test_loader, loss_fn, device, seed=1234, thscore=0, chemnum=0):
    evaluator = Evaluator(model, loss_fn, device)
    metrics = {
        'threshold': [],
        'loss': [],
        'acc': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'balacc': [],
        'roc_auc': [],
        'ap': [],
        'chemnum': []
    }
    loss_tests, acc_tests, balacc_tests, roc_aucs, fpr_tests, tpr_tests = [], [], [], [], [], []
    precision_tests, recall_tests, f1_tests, ap_tests = [], [], [], []
    PC_tests, RC_tests, F1_tests = [], [], []
    perms_tests, scores_tests, features_x_tests, labels_x_tests = [], [], [], []
    predictions_tests, trueLable_tests, preLable_tests, preProb_tests = [], [], [], []
    gat_edge_tests, smiles_tests, pool_edgeidx_tests, index_batch_tests = [], [], [], []
    set_seed(seed) 
    test_loss, test_acc, test_PC, test_RC, test_F1, test_precision, test_recall, test_f1, \
    test_balacc, test_fpr, test_tpr, roc_auc, ap, test_smiles_list, test_perms, test_scores, \
    test_features_x, test_labels_x, predictions, test_Tlable, test_Plable, test_prob, test_gat_edge, \
    test_pool_edgeidx, test_batch_index = evaluator.evaluate_one_epoch(test_loader)     
    metrics['threshold'].append(thscore)
    metrics['loss'].append(test_loss)
    metrics['acc'].append(test_acc)
    metrics['precision'].append(test_PC)
    metrics['recall'].append(test_RC)
    metrics['f1'].append(test_F1)
    metrics['balacc'].append(test_balacc)
    metrics['roc_auc'].append(roc_auc)
    metrics['ap'].append(ap)
    metrics['chemnum'].append(chemnum)
    df = pd.DataFrame(metrics)
    print(f"{thscore:<15.2f} {test_loss:<8.2f} {test_acc:<8.2f} {test_PC:<12.2f} {test_RC:<8.2f} {test_F1:<8.2f} {test_balacc:<10.2f} {roc_auc:<10.2f} {ap:<8.2f} {chemnum:<8.0f}") 
    loss_tests.append(test_loss)
    acc_tests.append(test_acc)
    balacc_tests.append(test_balacc)
    roc_aucs.append(roc_auc)
    fpr_tests.append(test_fpr)
    tpr_tests.append(test_tpr)
    precision_tests.append(test_precision)
    recall_tests.append(test_recall)
    f1_tests.append(test_f1)
    ap_tests.append(ap)
    PC_tests.append(test_PC)
    RC_tests.append(test_RC)
    F1_tests.append(test_F1)
    trueLable_tests.append(test_Tlable)
    preLable_tests.append(test_Plable)
    preProb_tests.append(test_prob)
    perms_tests.append(test_perms)
    scores_tests.append(test_scores)
    features_x_tests.append(test_features_x)
    labels_x_tests.append(test_labels_x)
    predictions_tests=predictions
    gat_edge_tests.append(test_gat_edge)
    smiles_tests.append(test_smiles_list)
    pool_edgeidx_tests.append(test_pool_edgeidx)
    index_batch_tests.append(test_batch_index)
    return loss_tests, acc_tests, balacc_tests, roc_aucs, \
            fpr_tests, tpr_tests, precision_tests, recall_tests, f1_tests, ap_tests, \
            PC_tests, RC_tests, F1_tests, trueLable_tests, preLable_tests, preProb_tests, \
            perms_tests, scores_tests, features_x_tests, labels_x_tests, predictions_tests, \
            gat_edge_tests, smiles_tests, pool_edgeidx_tests, index_batch_tests, df


def loader_ad_one_batch(test_dataloader: DataLoader, inf=str):
    num_nodes_per_mol = []
    batch_smiles = {}
    batch_cid = {}
    for n, data in enumerate(test_dataloader):
        target = data.y 
        cls_idx, cls_counts = np.unique(target.numpy(), return_counts=True)
        cls_idx = [int(i) for i in cls_idx]
        cls_counts = [int(i) for i in cls_counts]
        num_nodes_per_batch = torch.tensor(np.bincount(data.batch))  # 统计每个分子的节点数量        
        num_nodes_per_mol.append(num_nodes_per_batch)
        batch_smiles[n] = data.smiles
        batch_cid[n] = data.cid
    return num_nodes_per_mol, batch_smiles, batch_cid


def getad_testloder(testdata, outsmiles=None, batch_size=256, balance=False, seed=1234):
    outsmiles = set(outsmiles.tolist())
    filtered_dataset = [
        data for data in testdata if getattr(data, 'smiles', None) not in outsmiles
    ]
    balanceS = balance
    if balanceS:
        set_seed(seed)
        test_loader = DataLoader(filtered_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        test_nodsize, test_smiles, test_cid = loader_ad_one_batch(test_loader, inf='test dataset inverse sampling:')
    else:
        set_seed(seed)
        test_loader = DataLoader(filtered_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        test_nodsize, test_smiles, test_cid = loader_ad_one_batch(test_loader, inf='test dataset sampling:')
    return test_loader, test_nodsize, test_smiles, test_cid


def getad_testloder(testdata, outsmiles=None, batch_size=256, balance=False, seed=1234):
    outsmiles = set(outsmiles.tolist())
    filtered_dataset = [
        data for data in testdata if getattr(data, 'smiles', None) not in outsmiles
    ]
    balanceS = balance
    filtered_target = get_targes(filtered_dataset)
    if balanceS:
        set_seed(seed)
        test_loader = DataLoader(filtered_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False, \
                                sampler=imbalance_sampler(filtered_target, mode='inverse', seed = seed))
        test_nodsize, test_smiles, test_cid = loader_ad_one_batch(test_loader, inf='test dataset inverse sampling:')
    else:
        set_seed(seed)
        test_loader = DataLoader(filtered_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
        test_nodsize, test_smiles, test_cid = loader_ad_one_batch(test_loader, inf='test dataset sampling:')
    return test_loader, test_nodsize, test_smiles, test_cid


def pool_nod(nodesize=None, best_ecpoch=0, batchnum=0, perms=None, batchs=None, scores=None):
    num_nodes_per_mol = nodesize[batchnum]
    offset = torch.cumsum(num_nodes_per_mol, dim=0) - num_nodes_per_mol 
    perm = perms[best_ecpoch][batchnum]
    batchsplit = []
    startn=0
    for i in range(len(perms[best_ecpoch])):
        splitn = perms[best_ecpoch][i].size()[0]
        stopn = startn + splitn
        batch_split = torch.tensor(batchs[best_ecpoch][startn:stopn])
        startn=stopn
        batchsplit.append(batch_split)
    batch = batchsplit[batchnum]
    original_index = perm - offset[batch]
    nodes_per_newidx = torch.bincount(batch) 
    split_nod_index = torch.split(original_index, nodes_per_newidx.tolist())
    pool_nod_index = [indices for indices in split_nod_index]
    pool_score = scores[best_ecpoch][batchnum]
    split_nod_score = torch.split(pool_score, nodes_per_newidx.tolist())
    pool_nod_score = [indices for indices in split_nod_score]
    return pool_nod_index, pool_nod_score


def get_color(weight, min_weight=0, max_weight=1):
    norm_weight = (weight - min_weight) / (max_weight - min_weight)   
    color = (norm_weight, 0.0, 1.0 - norm_weight) 
    return color


def plt_struct_alert(batchnum=0, index=None, weight=None, smiles=None, sid=0, cid=None, savedir="output/"):
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    atom_idex = index[sid].tolist()
    atom_score = weight[sid].tolist()
    smile = smiles[batchnum][sid]
    smile = smile.strip()
    mol = Chem.MolFromSmiles(smile)
    smilec = Chem.MolToSmiles(mol, canonical=True)
    mol = Chem.AddHs(mol)
    min_weight = min(atom_score)
    max_weight = max(atom_score)
    atom_colors = {atom_idex[i]: get_color(atom_score[i], min_weight, max_weight) for i in range(len(atom_idex))}
    d = rdMolDraw2D.MolDraw2DCairo(800, 800)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=atom_idex,
                                   highlightAtomColors=atom_colors
                                   )
    file_name = f"molecule_highlights_{cid[batchnum][sid]}_{batchnum}_{sid}.png"
    file_path = os.path.join(savedir, file_name)
    d.WriteDrawingText(file_path)


class GCTN3D_Ablation(torch.nn.Module):
    def __init__(
            self,
            node_in_dim: tuple, 
            node_h_dim: tuple, 
            edge_in_dim: tuple, 
            edge_h_dim: tuple, 
            gvpdrop: float, 
            gat_hidden_channel: int, 
            gat_out_channel: int, 
            head: int, 
            negative_slope: float, 
            gatdropout: float, 
            edge_dim: int, 
            pratio: float, 
            ecfp_dim: int, 
            hidden_dim: int, 
            pubchem_dim: int, 
            fgout_dim: int, 
            fgdropout: float, 
            lin_hidden_channel: int, 
            dropout: float, 
            num_class: int,
            use_3d=True,
            use_2d=True,
            use_fp=True
    ):
        super(GCTN3D_Ablation, self).__init__()        
        self.use_3d = use_3d
        self.use_2d = use_2d
        self.use_fp = use_fp
        sdim, _ = node_h_dim 
        if self.use_3d:
            self.gvpnod = gvp.GVP(node_in_dim, node_h_dim, activations=(None, None), vector_gate=False)
            self.gvpedge = gvp.GVP(edge_in_dim, edge_h_dim, activations=(None, None), vector_gate=False)
            self.gvpcov1 = gvp.GVPConvLayer(node_h_dim, edge_h_dim, n_message=2, n_feedforward=2, drop_rate=gvpdrop, vector_gate=False)
            self.GVPout = nn.Sequential(
                gvp.GVP(node_h_dim, (sdim, 0)),
                nn.Dropout(p=gvpdrop)
            )
        else:
            self.x_proj = nn.Linear(node_in_dim[0], sdim)
        if self.use_2d:
            self.gat2 = GATConv(sdim, gat_out_channel, heads=head,
                                negative_slope=negative_slope, dropout=gatdropout, concat=True,
                                add_self_loops=False, fill_value="mean", edge_dim=edge_dim, bias=False)
            self.pool = SAGPooling(gat_out_channel * head, ratio=pratio, GNN=GCNConv)
            self.nompool = nn.BatchNorm1d(gat_out_channel * head)
        else:
            self.no_2d_proj = nn.Linear(sdim, gat_out_channel * head)
        self.ecfpLayer1 = nn.Linear(ecfp_dim, hidden_dim)
        self.pubchemLayer1 = nn.Linear(pubchem_dim, hidden_dim)
        self.fg_merge = nn.Linear(hidden_dim * 2, fgout_dim)
        self.fgdrop = nn.Dropout(p=fgdropout)
        graph_emb_dim = (gat_out_channel * head) * 2      
        self.nom = nn.BatchNorm1d(graph_emb_dim + fgout_dim)
        self.fc1 = nn.Linear(graph_emb_dim + fgout_dim, lin_hidden_channel)
        self.fc2 = nn.Linear(lin_hidden_channel, lin_hidden_channel // 2)
        self.dropout = nn.Dropout(p=dropout)
        self.fc3 = nn.Linear(lin_hidden_channel // 2, lin_hidden_channel // 4)
        self.fc4 = nn.Linear(lin_hidden_channel // 4, num_class)
    def forward(self, x, edge_index, edge_attr, batch_index, node_s, node_v, edge_s, edge_v, vector_index, ecfp, maccs, pubchem):        
        if self.use_3d:
            gvp_n = (x, node_v)
            gvp_e = (edge_s, edge_v)
            gvp_n = self.gvpnod(gvp_n)
            gvp_e = self.gvpedge(gvp_e)
            gvp_cov1 = self.gvpcov1(gvp_n, vector_index, gvp_e)
            gvp_out = self.GVPout(gvp_cov1)
        else:
            gvp_out = F.relu(self.x_proj(x)) 
        edge_idx2, attn_wt2, eidx_pool, eat_pool, perm, score, batch_pool = None, None, None, None, None, None, None       
        if self.use_2d:
            gat2, (edge_idx2, attn_wt2) = self.gat2(gvp_out, edge_index, edge_attr, return_attention_weights=True)
            gat2 = F.relu(gat2)
            x_pool, eidx_pool, eat_pool, batch_pool, perm, score = self.pool(gat2, edge_index, edge_attr, batch_index)
            x_pool = F.relu(self.nompool(x_pool))
            x_readGraph = torch.cat([gmp(x_pool, batch_pool), gap(x_pool, batch_pool)], dim=1)
        else:
            x_no_graph = F.relu(self.no_2d_proj(gvp_out))
            x_readGraph = torch.cat([gmp(x_no_graph, batch_index), gap(x_no_graph, batch_index)], dim=1)
            x_pool = x_no_graph 
            batch_pool = batch_index
        if not self.use_fp:
            ecfp = torch.zeros_like(ecfp)
            pubchem = torch.zeros_like(pubchem)           
        ecfp1 = F.relu(self.ecfpLayer1(ecfp))
        pubchem1 = F.relu(self.pubchemLayer1(pubchem))
        ecfp_pubchem = torch.cat([ecfp1, pubchem1], dim=1)
        fg = F.relu(self.fg_merge(ecfp_pubchem))
        fg = self.fgdrop(fg)
        readout = torch.cat([x_readGraph, fg], dim=1)
        readout = F.relu(self.nom(readout))       
        xo = F.relu(self.fc1(readout))
        xo = F.relu(self.fc2(xo))
        xo = self.dropout(xo)
        xo = F.relu(self.fc3(xo))
        out = self.fc4(xo)
        return out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool


