'''
# -*- coding: utf-8 -*-
# 作者： gaoh
# 时间：2024
根据化学物分子结构提取分子特征
'''

import pandas as pd
import torch
from rdkit import Chem, rdBase
from mendeleev import element
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcNumRotatableBonds
from rdkit.Chem.Descriptors import MolLogP
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx
import networkx as nx
import numpy as np
from rdkit.Chem import rdmolops
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
from torch_geometric.datasets import MoleculeNet
import warnings
import statistics
import os
import torch.nn as nn
import torch.optim as optim
from torch.nn import Linear, ReLU, Dropout
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp, global_add_pool as gaddp, SAGPooling
from torch_geometric.nn import GCNConv, GATConv, AttentionalAggregation, GraphConv, GATv2Conv, TransformerConv
from sklearn.utils.class_weight import compute_class_weight
import time
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, balanced_accuracy_score, \
    average_precision_score, precision_recall_curve
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau
from rdkit.Chem.MolStandardize import rdMolStandardize
import torch_cluster

from tqdm import tqdm
import multiprocessing as mp
import traceback
import resource
import gc
import psutil
import threading
# from hyperopt import hp, fmin, tpe, Trials, space_eval, STATUS_OK, anneal, rand
from torch_geometric.nn import LayerNorm, GraphNorm
from sklearn.manifold import TSNE
import gvp
from torch.utils.data.sampler import WeightedRandomSampler, Sampler
from sklearn.metrics import precision_score, recall_score
from torch.utils.data.sampler import WeightedRandomSampler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from rdkit.Chem import MACCSkeys
from itertools import chain
from mordred import Calculator, descriptors
from rdkit.Chem import PandasTools
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io
import pickle
from collections import defaultdict
from matplotlib.backends.backend_pdf import PdfPages
from torch_geometric.nn import SAGEConv, GraphSAGE, SAGPooling
import matplotlib
import base64
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
import random
import torch.nn.functional as F
from rdkit.Chem import Draw

# 设置警告过滤器，忽略所有警告信息。这在调试时很有用，可以减少输出中的干扰。
warnings.filterwarnings("ignore")

# 使用 Agg 后端以避免图形界面问题
matplotlib.use('Agg')


'''
定义前处理函数
功能：删除不符合要求的化合物
'''

# --------  删除一些不符合要求的分子    --------
# 定义分子清洗并行化函数0-1，0-2
# 函数0-1： 分子清理函数
'''
def clean_data(smile_info):
    smile, index = smile_info
    smile = smile.strip()
    mol = Chem.MolFromSmiles(smile)
    if mol is None:  # 如果 mol 是 None，表示转换失败
        return index
    else:
        AllChem.Cleanup(mol)
        # 消毒分子
        if Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            return index
        smilec = Chem.MolToSmiles(mol, canonical=True)
        mol = Chem.MolFromSmiles(smilec)
        # mol = Chem.AddHs(mol)  # 添加显式氢原子，判断手性必要
        atoms = mol.GetAtoms()
        n_atom = len(list(atoms))
        bonds = mol.GetBonds()
        bl = len(list(bonds))
        if n_atom > 200:
            return index
        if n_atom < 2:
            return index
        if bl > 150:
            return index
        if bl < 2:
            return index
            
        mol = Chem.AddHs(mol)  # 添加显式氢原子，判断手性必要
        embed_result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if embed_result != 0:
            return index
    
    return None  # 成功的情况下返回 None
'''
# ---- 20241031 mv

def clean_data(smile_info):
    smile, index = smile_info
    smile = smile.strip()
    mol = Chem.MolFromSmiles(smile) 
    if mol is None:  # 如果 mol 是 None，表示转换失败
        return index
    else:
        # 中和分子，创建Uncharger对象
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        # 去除无机物：根据化合物是否包含C原子。无机物通常不含碳，或是没有 C-H 键。
        if not mol.HasSubstructMatch(Chem.MolFromSmarts("[#6]")):  # 仅含碳的分子
            return index        
        AllChem.Cleanup(mol)
        # 消毒分子
        if Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            return index
        smilec = Chem.MolToSmiles(mol, canonical=True)
        mol = Chem.MolFromSmiles(smilec)
        # mol = Chem.AddHs(mol)  # 添加显式氢原子，判断手性必要
        atoms = mol.GetAtoms()
        n_atom = len(list(atoms))
        bonds = mol.GetBonds()
        bl = len(list(bonds))
        if n_atom > 90:
            return index
        if n_atom < 2:
            return index
        if bl > 150:
            return index
        if bl < 2:
            return index       
        mol = Chem.AddHs(mol)  # 添加显式氢原子，判断手性必要
        embed_result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if embed_result != 0:
            return index    
    return None  # 成功的情况下返回 None


# 函数0-1： 分子清理函数并行化运行
def clean_smiles_parallel(smiles_list, indices, max_workers=20):
    # 确保 max_workers 不会超过 CPU 核心数
    max_workers = min(max_workers, mp.cpu_count())    
    # 将 SMILES 和索引打包在一起传递给子进程
    smile_info_list = list(zip(smiles_list, indices))    
    with mp.Pool(processes=max_workers) as pool:
        results = list(tqdm(pool.imap(clean_data, smile_info_list), total=len(smiles_list), desc="Processing SMILES"))    
    # 收集所有失败的SMILES索引
    failed_indices = [result for result in results if result is not None]    
    return failed_indices



'''
定义分子特征提取函数
'''
# 函数 2： 原子类型one hot 编码, 存在未知特征条件下：
# 独热编码，
def one_hot_unk2(x, alltypes):
    '''x: 分子中每个原子的特征标签，列表，如：手性R，S
       alltypes：用与独热编码的类型，列表，如手性：['R','S','Unassigned']
    '''
    """Maps inputs not in the alltypes set to the last element."""
    if x not in alltypes:
        x = alltypes[-1]
    return list(map(lambda s: x == s, alltypes))


def one_hot(symbol, types):
    # symbol: 每个分子中的原子特征标签，列表，如原子类型C,N,O； 原子杂化类型'S', 'SP', 'SP2'
    # types: 一个特征的全部类型
    num = len(types)
    # num： 一种原子特征有几种类型，整数，如杂化类型有9种，原子类型定义了55种
    type2idx = {tp: idx for idx, tp in enumerate(types)}
    # type2idx： 所有原子特征种类的编码， 字典，如{'UNSPECIFIED': 0,'S': 1}， 键值对
    one_hot = [0] * num
    idx = type2idx.get(symbol, num)  # Use 'UNK' index for unknown atoms
    one_hot[idx] = 1
    return one_hot


# 函数 3： 原子是否为手性中心：返回0/1
def ischiral_center(mol, atoms):
    # mol： 分子mol对象
    # atoms： 分子中的所有原子
    # 查找并标记手性中心
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                               useLegacyImplementation=False)
    chiral_atom_indices = [idx for idx, _ in chiral_centers]
    # 获取原子手性： chirality, [0/1] (whether the atom is chiral center, one hot),返回布尔值
    chiral_center = [int(atom.GetIdx() in chiral_atom_indices) for atom in atoms]
    return chiral_centers, chiral_center


# 函数 4： 原子是否为氢受体和供体atom_features字典：返回0/1
def is_Accept_donor(mol, atoms, fact):
    # mol： 分子mol对象
    # atoms： 分子中的所有原子
    # fact: BuildFeatureFactory
    features = factory.GetFeaturesForMol(mol)
    atom_features = {'Acceptor': [0] * mol.GetNumAtoms(), 'Donor': [0] * mol.GetNumAtoms()}    
    for feature in features:
        if feature.GetFamily() == 'Acceptor':
            for idx in feature.GetAtomIds():
                atom_features['Acceptor'][idx] = 1
        elif feature.GetFamily() == 'Donor':
            for idx in feature.GetAtomIds():
                atom_features['Donor'][idx] = 1   
    return atom_features



# 函数 5：判断键是否是旋转自由度键的函数
def is_rotatable_bond(bond):
    # 键类型为单键
    if bond.GetBondType() != Chem.rdchem.BondType.SINGLE:
        return False
    # 不在环中
    if bond.IsInRing():
        return False
    # 连接的原子的度数大于 1
    begin_atom = bond.GetBeginAtom()
    end_atom = bond.GetEndAtom()
    if begin_atom.GetDegree() <= 1 or end_atom.GetDegree() <= 1:
        return False
    return True


# 函数 7：计算键长矩阵：
# dist_mat = bond_distance_matrix(mol=mol, num_nodes=n_node, num_bonds=n_bond)
def bond_distance_matrix(mol, num_nodes, num_bonds):
    distances = np.zeros((num_nodes, num_nodes))
    conf = mol.GetConformer()
    for i in range(num_bonds):
        # 选择化学键，例如第一个化学键
        bond = mol.GetBondWithIdx(i)
        # 获取化学键的两个端点原子
        atomidx1 = bond.GetBeginAtomIdx()
        atomidx2 = bond.GetEndAtomIdx()
        # 获取原子的3D坐标
        pos1 = conf.GetAtomPosition(atomidx1)
        pos2 = conf.GetAtomPosition(atomidx2)
        # 计算键长
        distance = pos1.Distance(pos2)
        distances[atomidx1, atomidx2] = distance
        distances[atomidx2, atomidx1] = distance
    return distances


# 函数9s： 只获取单向边，无论键类型，获取分子的键索引及对应的键长，相对应的键长设置为1。
def edge_index_weight_s(mol, distances):
    bond_indices = []
    edge_weight = []
    bonds = mol.GetBonds()
    for bond in bonds:
        # 获取化学键的两个端点原子
        atomidx1 = bond.GetBeginAtomIdx()
        atomidx2 = bond.GetEndAtomIdx()
        # 获取边索引
        bond_indices.append([atomidx1, atomidx2])
        # 获取边权重：
        edge_weight.append(distances[atomidx1, atomidx2])    
    # 键长：
    bond_len = edge_weight    
    edge_weight[edge_weight == 0] = 1  # 处理距离为0的情况
    '''
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    edge_weight = 1 / edge_weight    
    edge_index = torch.tensor(bond_indices, dtype=torch.long).t().contiguous()
    '''
    edge_index = bond_indices
    edge_weight = [1 / x if x != 0 else float('inf') for x in edge_weight]
    return edge_index, edge_weight, bond_len



# 函数12： creat_atom_feature: 用于获取原子特征：
def creat_atom_feature(mol):
    '''
    atom_types: 数据集中所有原子种类
    hyb_types: 数据集中所有原子杂化状态
    degree_types: 数据集中所有原子degree
    ipv_types: 数据集中所有原子隐式价Implicit valence
    epv_types: 数据集中所有原子显式价Explicit valence
    tnh_types: 数据集中所有原子氢原子总数Number of Hydrogens
    inh_types: 数据集中所有原子隐式氢原子数Number of Implicit Hs
    nre_types: 数据集中所有原子自由基电子Radical electrons/radical
    chir_types: 数据集中所有原子原子手性类型： R、S，(one hot)
    '''    
    # 源自特征定义存储空列表
    atom_symbols = []
    atom_hybs = []
    atom_degrees = []
    atom_fmcs = []
    atom_ipvs = []
    atom_epvs = []
    atom_tnhs = []
    atom_inhs = []
    atom_nres = []
    atom_aromatics = []
    atom_in_rings = []
    electronegs = []   
    atoms = mol.GetAtoms()    
    for atom in atoms:
        atom_symbol = atom.GetSymbol()  # 原子标签
        atom_hyb = atom.GetHybridization().name  # 原子杂化状态
        atom_degree = min(atom.GetDegree(), 5)  # 原子的度
        atom_fmc = atom.GetFormalCharge()  # 原子形式电荷
        atom_ipv = min(atom.GetImplicitValence(), 10)  # 原子隐式价
        atom_epv = min(atom.GetExplicitValence(), 5)  # 原子显示价
        atom_tnh = min(atom.GetTotalNumHs(), 5)  # 原子连接氢原子总数
        atom_inh = min(atom.GetNumImplicitHs(), 5)  # 原子连接的隐式氢原子数
        atom_nre = min(atom.GetNumRadicalElectrons(), 3)  # 原子自由基电子数
        atom_aromatic = int(atom.GetIsAromatic())  # 原子芳香性质
        atom_in_ring = int(atom.IsInRing())  # 原子环性质
        electroneg = element(atom_symbol).electronegativity()  # 原子电负性       
        atom_symbols.append(atom_symbol)
        atom_hybs.append(atom_hyb)
        atom_degrees.append(atom_degree)
        atom_fmcs.append(atom_fmc)
        atom_ipvs.append(atom_ipv)
        atom_epvs.append(atom_epv)
        atom_tnhs.append(atom_tnh)
        atom_inhs.append(atom_inh)
        atom_nres.append(atom_nre)
        atom_aromatics.append(atom_aromatic)
        atom_in_rings.append(atom_in_ring)
        electronegs.append(electroneg)    
    # 独热编码原子特征：
    # 获取原子类型: Atom type, one hot编码 # 56
    onehot_atomtype = [one_hot_unk2(x=atom, alltypes=atom_types) for atom in atom_symbols]
    onehot_atomtype = [[1 if value else 0 for value in row] for row in onehot_atomtype]   
    # 获取原子杂化状态: Hybridization, one hot编码   # 9
    onehot_hyb = [one_hot(symbol=hyb, types=hyb_types) for hyb in atom_hybs]    
    # 获取每个原子的度并限制在 0-5 之间,Degree： [0,1,2,3,4,5] (one hot)  # 6
    onehot_degree = [one_hot(symbol=degree, types=degree_types) for degree in atom_degrees]    
    # 获取原子隐式价Implicit valence: 0-10, [0,1,2,3,4,5,6,7,8,9,10](one hot) # 11
    onehot_ipv = [one_hot(symbol=ipv, types=ipv_types) for ipv in atom_ipvs]    
    # 获取原子显式化合价Explicit valence：  0-5, [0,1,2,3,4,5](one hot) # 6
    onehot_epv = [one_hot(symbol=epv, types=epv_types) for epv in atom_epvs]   
    # 原子所连接的氢原子总数Number of Hydrogens：[0,1,2,3,4,5] (one hot)  # 6
    onehot_tnh = [one_hot(symbol=tnh, types=tnh_types) for tnh in atom_tnhs]   
    # 原子所连接的隐式氢原子数Number of Implicit Hs：[0,1,2,3,4,5] (one hot) integer  # 6
    onehot_inh = [one_hot(symbol=inh, types=inh_types) for inh in atom_inhs]    
    # 获取原子自由基电子Radical electrons/radical: [0,1,2,3] (one hot), integer  # 4
    onehot_nre = [one_hot(symbol=nre, types=nre_types) for nre in atom_nres]    
    # 获取原子是否为氢Acceptor: [0/1] (binary) # False/True，; 获取原子是否为氢Donor: [0/1] (binary) # False/True，
    atom_features = is_Accept_donor(mol=mol, atoms=atoms, fact=factory)
    acceptors = atom_features['Acceptor']
    donors = atom_features['Donor']   
    # 获取原子手性： chirality, [0/1] (whether the atom is chiral center, one hot),返回布尔值， # 1
    chiral = ischiral_center(mol=mol, atoms=atoms)
    chiral_center = chiral[1]
    chiral_centers = chiral[0]
    # 获取原子手性类型： R、S，(one hot)， ['R','S','Unassigned']， # 3
    # 初始化每个原子的手性类型为 "Unassigned"
    atom_chiralitys = ["Unassigned" for _ in range(mol.GetNumAtoms())]
    for atom_idx, chirality in chiral_centers:
        atom_chiralitys[atom_idx] = chirality   
    onehot_chir = [one_hot_unk2(x=chir, alltypes=chir_types) for chir in atom_chiralitys]
    onehot_chir = [[1 if value else 0 for value in row] for row in onehot_chir]   
    # 原子16特征合并
    node_features_integer = np.array([
        atom_aromatics, atom_in_rings, acceptors, donors,
        chiral_center, atom_fmcs, electronegs
    ]).T.tolist()    
    node_features = np.concatenate((
        onehot_atomtype, onehot_hyb, onehot_degree, onehot_ipv,
        onehot_epv, onehot_tnh, onehot_inh, onehot_nre, onehot_chir,
        node_features_integer
    ), axis=1)      
    # node_mat = torch.tensor(node_features, dtype=torch.float32)    
    # ---- 20241104 add 添加GVP层，节点标量特征
    node_scalar = np.array([
        atom_aromatics, atom_fmcs
    ]).T.tolist()    
    # dim: 40 + 9 + 6 + 6 + 3 + 1 + 1
    atom_dims = np.concatenate((
        onehot_atomtype, onehot_hyb, onehot_degree, onehot_tnh, onehot_chir,
        node_scalar), axis=1)
    # atom_feature = torch.as_tensor(atom_feature, dtype=torch.float32)
    # ----    
    return node_features, atom_dims # 20241104 add atom_dims


# 函数13： edge_feature: 用于获取键特征：
def edge_feature(mol):
    '''
    mol: 分子mol对象
    bd_types: 分子中所有键类型： ['AROMATIC','DOUBLE','SINGLE','TRIPLE','other'](one hot)
    ste_types: 分子中所有键立体化学特征：（如单键、双键、三键、芳香键等） (one hot)
    '''
    bond_types = []
    bond_stereos = []
    bond_conjs = []
    bond_rings = []
    bond_rotatables = []    
    bonds = mol.GetBonds()   
    for bond in bonds:
        bond_type = str(bond.GetBondType())  # 键类型
        bond_stereo = str(bond.GetStereo())  # 键立体化学特征
        bond_conj = int(bond.GetIsConjugated())  # 是否为共轭键：[0/1] (whether the bond is conjugated),True/False
        bond_ring = int(bond.IsInRing())  # 是否在环中：[0/1] (whether the bond is ring, one hot),True/False
        bond_rotatable = int(is_rotatable_bond(bond))  # 是否为旋转自由度： True/False       
        bond_types.append(bond_type)
        bond_stereos.append(bond_stereo)
        bond_conjs.append(bond_conj)
        bond_rings.append(bond_ring)
        bond_rotatables.append(bond_rotatable)   
    # ---- 部分键特征one hot编码：
    # 分子中所有键类型bond_type： ['AROMATIC','DOUBLE','SINGLE','TRIPLE','other'] (one hot)  # 5
    onehot_bdt = [one_hot_unk2(x=bdt, alltypes=bd_types) for bdt in bond_types]
    onehot_bdt = [[1 if value else 0 for value in row] for row in onehot_bdt]   
    # 分子中所有键立体化学特征：['STEREONONE','STEREOANY','STEREOZ','STEREOE','other'] (one hot) # 5
    onehot_ste = [one_hot_unk2(x=ste, alltypes=ste_types) for ste in bond_stereos]
    onehot_ste = [[1 if value else 0 for value in row] for row in onehot_ste]    
    # 原子16特征合并
    bond_features_integer = np.array([bond_conjs, bond_rings]).T.tolist() # 241104 rm , bond_rotatables, 不在保留是否旋转自由度
    bond_features = np.concatenate((onehot_bdt, onehot_ste, bond_features_integer), axis=1)   
    # bond_mat = torch.tensor(bond_features, dtype=torch.float32)   
    return bond_features



# 函数10： 获取分子中所有原子的2D和3D坐标矩阵。
# 节点的位置矩阵大小为 [num_nodes, num_dimensions] 的二维张量，
# 其中 num_nodes 是节点的数量，num_dimensions 是节点位置的维度（通常是2D或3D坐标）
def atom_pos2d(mol):
    atoms = mol.GetAtoms()
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    pos2d = []
    for atom in atoms:
        atom_index = atom.GetIdx()
        pos = conf.GetAtomPosition(atom_index)
        pos2d.append([pos.x, pos.y])    
    # pos2d = torch.tensor(pos2d, dtype=torch.float)   
    return pos2d

'''
如此亦可获取3D坐标
conf = mol.GetConformer()
coords = conf.GetPositions()
coords = torch.as_tensor(coords, dtype=torch.float32)
'''

def atom_pos3d(mol):
    atoms = mol.GetAtoms()
    conf = mol.GetConformer()
    pos3d = []
    for atom in atoms:
        atom_index = atom.GetIdx()
        pos = conf.GetAtomPosition(atom_index)
        pos3d.append([pos.x, pos.y, pos.z])    
    # pos3d = torch.tensor(pos3d, dtype=torch.float)    
    return pos3d


'''计算分子maccs, pubchem, 和ECFP指纹 '''
# ECFP指纹
def ecfp_from_smiles(molecule, R = 2, L = 2**10, includeChirality = False):
    # 创建 Morgan 指纹生成器
    fpgen = AllChem.GetMorganGenerator(radius = R,
                                        fpSize = L,includeChirality = includeChirality)
    # 生成 ECFP 指纹
    ecfp = fpgen.GetFingerprint(molecule)
    return np.array(ecfp)

'''
# ECFP指纹
def ecfp_from_smiles(molecule, R = 2, L = 2**10, use_features = False, use_chirality = False):   
    ecfp = AllChem.GetMorganFingerprintAsBitVect(molecule,
                                                 radius = R,
                                                 nBits = L,
                                                 useFeatures = use_features,
                                                 useChirality = use_chirality)
    return np.array(ecfp)
'''

# MACCS 指纹
from rdkit.Chem import MACCSkeys
def maccs_from_smiles(molecule):    
    maccs_fp = MACCSkeys.GenMACCSKeys(molecule)
    return np.array(maccs_fp)

# PubChem 指纹
from PyBioMed.PyMolecule.fingerprint import CalculatePubChemFingerprint
def pubchem_from_smiles(molecule):
    pubchem_fp = CalculatePubChemFingerprint(molecule)
    return np.array(pubchem_fp)


# ---------------- 编码类型信息放在外部：
# 原子特征独热编码标签：
# 0-39   20241104 mv
atom_types = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg',
    'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K',
    'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 
    'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'Mn', 'Zr', 'Cr', 'Pt', 
    'Hg', 'Pb', 'UNK']

'''
atom_types = [
    'Ag', 'Al', 'As', 'Au', 'B', 'Ba', 'Bi', 'Br', 'C', 'Ca', 'Cd',
    'Cl', 'Co', 'Cr', 'Cs', 'Cu', 'Dy', 'F', 'Fe', 'Ga', 'Gd', 'Ge',
    'H', 'Hg', 'I', 'In', 'K', 'Li', 'Mg', 'Mn', 'Mo', 'N', 'Na',
    'Ni', 'O', 'P', 'Pb', 'Pd', 'Pt', 'Rb', 'S', 'Sb', 'Se', 'Si',
    'Sn', 'Sr', 'Te', 'Ti', 'Tl', 'U', 'V', 'W', 'Yb', 'Zn', 'Zr',
    'UNK'
]

atom_types = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na','Ca',
    'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb','Sb', 'Sn', 'Ag',
    'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H','Li', 'Ge', 'Cu', 'Au', 'Ni',
    'Cd', 'In', 'Mn', 'Zr','Cr', 'Pt', 'Hg', 'Pb', 'unk']
'''

hyb_types = ['UNSPECIFIED', 'S', 'SP', 'SP2', 'SP3', 'SP2D', 'SP3D', 'SP3D2', 'OTHER']
degree_types = [0, 1, 2, 3, 4, 5]
ipv_types = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
epv_types = [0, 1, 2, 3, 4, 5]
tnh_types = [0, 1, 2, 3, 4, 5]
inh_types = [0, 1, 2, 3, 4, 5]
nre_types = [0, 1, 2, 3]
chir_types = ['R', 'S', 'Unassigned']

# 加载化学特征定义文件，用于判断原子手性：
fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
bd_types = ['AROMATIC', 'SINGLE', 'DOUBLE', 'TRIPLE', 'other']
ste_types = ['STEREONONE', 'STEREOANY', 'STEREOZ', 'STEREOE', 'other']


'''
20241104 add 计算GVP层输入的边标量特征和向量特征：
# 运行
edge_s, edge_v, vector_index = creat_edge_dims(pos3d, edge_cutoff=4.5, D_max=4.5, num_rbf=16)

'''
# ----函数：creat_edge_dims  ， 用途，计算边特征的标量特征和向量特征。
def creat_edge_dims(pos3d, edge_cutoff=4.5, D_min=0., D_max=10., num_rbf=16, device='cpu'):
    '''
    参数：
        pos3d： 远在的3D坐标位置，（x,y,z）
        edge_cutoff: 径向基函数半径阈值
        D_min： RBF 函数的最小距离，默认值为 0.。
        D_max： RBF 函数的最大距离，默认值为 10.。 
        num_rbf： RBF 嵌入的数量，即输出的特征维度，默认值为 16 
        device：指定设备（CPU 或 GPU），用于在特定的设备上创建张量，默认值为 'cpu'。
    '''
    # 生成一个边向量列表，表示从一个原子到另一个原子的空间关系
    coords = torch.as_tensor(pos3d, dtype=torch.float32)
    vector_index = torch_cluster.radius_graph(coords, r=edge_cutoff)
    E_vectors = coords[vector_index[0]] - coords[vector_index[1]] 
    # 计算得到的 RBF 张量
    # RBF解释：https://hackernoon.com/radial-basis-functions-types-advantages-and-use-cases
    D_mu = torch.linspace(D_min, D_max, num_rbf, device=device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / num_rbf
    D_expand = torch.unsqueeze(E_vectors.norm(dim=-1), -1)
    rbf = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    # 返回标量特征，向量特征，和边索引
    edge_s = rbf
    edge_v = torch.nan_to_num(torch.div(E_vectors, torch.norm(E_vectors, dim=-1, keepdim=True))).unsqueeze(-2)
    edge_s, edge_v = map(torch.nan_to_num, (edge_s, edge_v))
    return edge_s, edge_v, vector_index


# ---- 分子处理函数，供并行：process_molecule,简化版本，计算2D，3D坐标
def process_molecule(smile, label, index, chemcid):
    try:
        smile = smile.strip()
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            print(f"Failed to parse SMILES: {smile}")
            return None, index        
        # 分类标签
        # label =torch.tensor([label])
        label = [label]
        # ---2024-10-31 add
        # 中和分子，创建Uncharger对象
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
        smilec = Chem.MolToSmiles(mol, canonical=True)
        # ---       
        mol = Chem.AddHs(mol)
        n_node = mol.GetNumAtoms()
        n_bond = mol.GetNumBonds()       
        # -------- 计算分子指纹 ----------  # 241015 add
        ecfp_mat = ecfp_from_smiles(molecule=mol, R = 2, L = 2**10, includeChirality = False)        
        maccs_mat = maccs_from_smiles(molecule=mol)
        pubchem_mat = pubchem_from_smiles(molecule=mol)       
        # -------- 获取原子的特征 --------
        node_mat, atom_dims = creat_atom_feature(mol=mol) # 241104 add atom_dims
        # node_mat = torch.tensor(node_mat, dtype=torch.float32)        
        # 计算原子2D特征：
        pos2d_mat = atom_pos2d(mol=mol)       
        # -------- 获取键的特征 --------
        bond_mat = edge_feature(mol=mol)
        # bond_mat = torch.tensor(bond_mat, dtype=torch.float32)        
        # -------- 构建edge_index ---------
        # 计算键长矩阵：
        embed_result = AllChem.EmbedMolecule(mol, randomSeed=42)
        if embed_result != 0:
            print(f"Failed to embed molecule: {smile}")
            return None, index        
        # 计算原子3D坐标：
        pos3d_mat = atom_pos3d(mol=mol)       
        dist_mat = bond_distance_matrix(mol=mol, num_nodes=n_node, num_bonds=n_bond)
        # 获取键信息：
        edge_info = edge_index_weight_s(mol=mol, distances=dist_mat)
        edge_index = edge_info[0]
        edge_weight = edge_info[1]
        bond_len = edge_info[2]
        # ----20241104 add 计算GVP层节点和边标量和向量特征：
        # edge_s, edge_v, vector_index = creat_edge_dims(pos3d_mat, edge_cutoff=4.5, D_max=4.5, num_rbf=16)
        # atom_dims = torch.as_tensor(atom_dims, dtype=torch.float32)
        # node_s = atom_dims
        # coords = torch.as_tensor(pos3d_mat, dtype=torch.float32)
        # coords = pos3d_mat
        # node_v = coords.unsqueeze(1)
        # node_v = coords
        # ----
        '''
        data = Data(
            x=node_mat, edge_index=edge_index, edge_attr=bond_mat, edge_weight=edge_weight,
            y=label, pos=pos3d_mat, smiles=smilec, pos2d=pos2d_mat, bond_len=bond_len,
            ecfp=ecfp_mat, maccs=maccs_mat, pubchem=pubchem_mat, cid=chemcid
        )
        '''
        # 20241104 mv
        data = Data(
            x=node_mat, edge_index=edge_index, edge_attr=bond_mat, edge_weight=edge_weight,
            y=label, pos=pos3d_mat, smiles=smilec, pos2d=pos2d_mat, bond_len=bond_len,
            ecfp=ecfp_mat, maccs=maccs_mat, pubchem=pubchem_mat, cid=chemcid, gvpx = pos3d_mat,
            node_v=pos3d_mat, node_s=atom_dims
        )
        return data, index        
    except Exception as e:
        print(f"Error processing molecule {smile}: {e}")
        return None, index


# ---- 包装函数，用于解包传递给 process_molecule 的参数
def process_molecule_wrapper(args):
    return process_molecule(*args)

# ---- multiprocessing并行：在 process_smiles_parallel 中使用 mp.Pool 来处理并行任务。
#   在并行计算中不要出现tensor操作，不然会打开很多文件描述符，容易出现资源耗竭锁死状态：
def process_smiles_parallel(smiles_list, labels, indices, chemcids, max_workers=20):
    # 确保max_workers不会超过CPU核心数
    max_workers = min(max_workers, mp.cpu_count())    
    with mp.Pool(processes=max_workers, maxtasksperchild=100) as pool:
        results = []
        try:
            for result in tqdm(pool.imap(process_molecule_wrapper, zip(smiles_list, labels, indices, chemcids)),
                               total=len(smiles_list), desc="Processing molecules"):
                results.append(result)
        except KeyboardInterrupt:
            print("Process interrupted by user")
        except Exception as e:
            print(f"Unexpected error: {e}")
            traceback.print_exc()
        finally:
            pool.close()
            pool.join()        
    return results


# --------- 开始处理数据：
# 测试数据


# 下载数据， 加载数据集
# 禁用日志输出
from rdkit import Chem, rdBase
rdBase.DisableLog('rdApp.*')

def smiles2feuture(chem_df, max_workers=6):
    indices = chem_df.index.tolist()  # 将数据框的索引转换为列表，
    name = chem_df["iupacname"].tolist()
    smiles = chem_df["CanonicalSMILES"].tolist()  # 从数据框中提取 SMILES列，转换为列表，
    labels = chem_df["action"].tolist()  # 提取分类，将其转换为列表
    chemcids = chem_df["cid"].tolist()  # 提取cid，将其转换为列表
    # 定义全局变量用于存储失败的SMILES索引
    failed_smiles_indices = []
    smiles_list = smiles
    indices = indices
    failed_smiles_indices = clean_smiles_parallel(smiles_list, indices, max_workers=max_workers)
    # 删除不符合要求的数据并提取：
    chem_df_rm = chem_df.drop(failed_smiles_indices)  # 丢弃不符合要求的分子
    indices = chem_df_rm.index.tolist()  # 将数据框的索引转换为列表，
    names = chem_df_rm["iupacname"].tolist()
    smiles = chem_df_rm["CanonicalSMILES"].tolist()  # 从数据框中提取 SMILES列，转换为列表，
    labels = chem_df_rm["action"].tolist()  # 提取分类的列，将其转换为列表
    chemcids = chem_df_rm["cid"].tolist()  # 提取cid，将其转换为列表
    # 运行定期清理和监控
    start_time = time.time()
    results = process_smiles_parallel(smiles, labels, indices, chemcids, max_workers=max_workers)
    end_time = time.time()
    print(end_time - start_time)   
    chem_df_rm2 = []
    failed_smiles_indices2 = []
    for data, index in results:
        if data is None or data.x.dtype == np.object_:
            failed_smiles_indices2.append(index)
        else:
            chem_df_rm2.append(data)
    for i in range(len(chem_df_rm2)):
        if i % 1000 == 0:
            print(i)
        chem_df_rm2[i].x = torch.tensor(chem_df_rm2[i].x, dtype=torch.float32)
        chem_df_rm2[i].edge_index = torch.tensor(chem_df_rm2[i].edge_index, dtype=torch.long).t().contiguous()
        chem_df_rm2[i].edge_attr = torch.tensor(chem_df_rm2[i].edge_attr, dtype=torch.float32)
        chem_df_rm2[i].y = torch.tensor(chem_df_rm2[i].y)
        chem_df_rm2[i].pos = torch.tensor(chem_df_rm2[i].pos, dtype=torch.float)
        chem_df_rm2[i].edge_weight = torch.tensor(chem_df_rm2[i].edge_weight, dtype=torch.float)
        chem_df_rm2[i].pos2d = torch.tensor(chem_df_rm2[i].pos2d, dtype=torch.float)
        chem_df_rm2[i].ecfp = torch.tensor(chem_df_rm2[i].ecfp, dtype=torch.float).view(-1, 1024)
        chem_df_rm2[i].maccs = torch.tensor(chem_df_rm2[i].maccs, dtype=torch.float).view(-1, 167)
        chem_df_rm2[i].pubchem = torch.tensor(chem_df_rm2[i].pubchem, dtype=torch.float).view(-1, 881)
        # 20241105 add:
        chem_df_rm2[i].gvpx = torch.tensor(chem_df_rm2[i].gvpx, dtype=torch.float)
        chem_df_rm2[i].node_v = torch.tensor(chem_df_rm2[i].node_v, dtype=torch.float).unsqueeze(1)
        chem_df_rm2[i].node_s = torch.tensor(chem_df_rm2[i].node_s, dtype=torch.float)
        edge_s, edge_v, vector_index = creat_edge_dims(chem_df_rm2[i].pos, edge_cutoff=4.5, D_max=4.5, num_rbf=16)
        chem_df_rm2[i].vector_index = vector_index
        chem_df_rm2[i].edge_v = edge_v
        chem_df_rm2[i].edge_s = edge_s
    return chem_df_rm2






# -------------------------加载预测模型进行预测 ---------------------------------------
# -------------------------加载预测模型进行预测 ---------------------------------------

# 函数 10： set_seed, 设置随机种子
def set_seed(seed=1234):
    '''
    random.seed(seed) # 设置 Python 标准库中 random 模块的随机种子。
    np.random.seed(seed) # 设置 NumPy 的随机种子。
    torch.manual_seed(seed) # 设置 PyTorch 的随机种子，用于生成 CPU 上的随机数。
    torch.cuda.manual_seed_all(seed)
    seed: 设置的种子
    '''
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)



# 函数 12 ：test_loader_in_one_batch, 查看一个批次中样本分类的分布
def pre_loader_in_one_batch(test_dataloader: DataLoader, inf: str):
    num_nodes_per_mol = []
    batch_smiles = {}
    batch_cid = {}
    print(inf)
    for n, data in enumerate(test_dataloader):
        target = data.y  # 从 Data 对象中提取标签 y
        cls_idx, cls_counts = np.unique(target.numpy(), return_counts=True)
        cls_idx = [int(i) for i in cls_idx]
        cls_counts = [int(i) for i in cls_counts]
        print(f'Class indices: {cls_idx}')
        print(f'Class counts: {cls_counts}')
        # 获取每个分子的节点特征维度
        num_nodes_per_batch = torch.tensor(np.bincount(data.batch))  # 统计每个分子的节点数量        
        print(f'Num nodes per mol: {num_nodes_per_batch.size()}')
        num_nodes_per_mol.append(num_nodes_per_batch)
        batch_smiles[n] = data.smiles
        batch_cid[n] = data.cid
        print(f'Num of smiles: {len(batch_smiles[n])}')
        # break  # just show one batch
    print('-' * 20)
    return num_nodes_per_mol, batch_smiles, batch_cid



# 函数 16： get_datasetloder， 根据训练集，验证集，测试集数据生成训练用批次数据：
def get_pre_datasetloder(predata, batch_size=1, seed=1234):
    '''
    testdata,是get_pre_dataset产生的待预测数据集。
    batch_size， 批次大小
    seed， 随机种子
    '''
    # ----待预测数据集采样：
    set_seed(seed)    
    pre_dataset = predata
    pre_loader = DataLoader(pre_dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    pre_nodsize, pre_smiles, pre_cid = pre_loader_in_one_batch(pre_loader, inf='pred dataset sampling:')
    return pre_loader, pre_nodsize, pre_smiles, pre_cid


# 函数 T23： Predict，用于评估模型的类
class Predict:
    def __init__(self, model, device):
        self.model = model
        self.device = device
    def predict_sample(self, test_loader):
        """
        Evaluate the model for one epoch and compute the metrics.
        """
        self.model.eval()  # Set the model to evaluation mode
        predicted_labels, predicted_probs, smiles_list, perms, scores = [], [], [], [], []
        features_x, labels_x = [], []  # 模型提取的最后特征和预测的标签
        gat_edge, pool_edgeidx, index_batch = [], [], [] # 注意力保留的边索引，池化注意力保留的边索引，
        SMILES = '' 
        with torch.no_grad():  # Disable gradient computation
            for data in test_loader:
                data = data.to(self.device)
                # Passing the node features and the connection info
                out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool = self.model(
                                                            data.x.float(), data.edge_index, data.edge_attr,
                                                            data.batch, data.node_s, data.node_v, data.edge_s,
                                                            data.edge_v, data.vector_index, data.ecfp, data.maccs, data.pubchem)
                # 整理预测结果
                prob = torch.nan_to_num(F.softmax(out, dim=1))  # 将out 转换为概率分布
                pred = prob.argmax(dim=1)  # 根据概率分布得到最终的预测类别
                # extend追加
                predicted_probs.extend(prob.detach().cpu().numpy())
                predicted_labels.extend(pred.cpu().numpy())
                smiles_list.extend(data.smiles)
                # perm: 保留下来的节点的索引。score: 每个节点的注意力得分。
                perms.append(perm.cpu())
                scores.append(score.cpu().detach())
                # 将当前批次的 SMILES 字符串添加到 SMILES 字符串中。
                SMILES += ' '.join(data.smiles) + ' '
                # 收集提取特征和预测的标签用于 t-SNE
                features_x.extend(xo.detach().cpu().numpy())
                labels_x.extend(pred.cpu().numpy())
                gat_edge.extend((edge_idx2, attn_wt2))
                pool_edgeidx.extend(eidx_pool.detach().cpu().numpy())
                index_batch.extend(batch_pool.cpu().numpy())
        # 清理 SMILES 字符串并将其分割成列表。
        SMILES = SMILES.strip().split()
        # 将 Ts 和 Ys 列表中的 NumPy 数组合并，并将其元素转换为字符串。
        Y, P = map(str, predicted_labels), map(str, predicted_probs)
        # 创建一个包含 SMILES 字符串、真实值和预测值的字符串，每行用换行符分隔。
        predictions = '\n'.join(['\t'.join(x) for x in zip(SMILES, Y, P)])
        return smiles_list, perms, scores, features_x, labels_x, predictions, predicted_labels, predicted_probs, \
            gat_edge, pool_edgeidx, index_batch


# 函数 T24： Predict，用于评估模型的类
def run_pred(model, pred_loader, device, seed=1234):
    '''
    model, 模型
    pred_loader， 预测数据集
    device，GPU和CPU
    seed， 随机种子
    '''
    set_seed(seed)
    # 初始化预测结果容器
    predictions_container = defaultdict(list)
    # 使用简化的预测器
    predict = Predict(model, device)
    # 初始化存储：
    perms_preds, scores_preds, features_x_preds, labels_x_preds = [], [], [], []
    predictions_preds, preLable_preds, preProb_preds = [], [], []
    gat_edge_preds, smiles_preds, pool_edgeidx_preds, index_batch_preds = [], [], [], []
    # 获取预测结果
    pred_smiles_list, pred_perms, pred_scores, pred_features_x, pred_labels_x, \
    predictions, pred_Plable, pred_prob, pred_gat_edge, \
    pred_pool_edgeidx, pred_batch_index = predict.predict_sample(pred_loader)     
    # 包装成DataFrame
    results_df = pd.DataFrame({
        'SMILES': pred_smiles_list,
        'Predicted_Label': pred_Plable,
        'Predicted_Probability': pred_prob
    })
    # 追加存储
    perms_preds.append(pred_perms)
    scores_preds.append(pred_scores)
    features_x_preds.append(pred_features_x)
    labels_x_preds.append(pred_labels_x)
    predictions_preds=predictions
    preLable_preds.append(pred_Plable)
    preProb_preds.append(pred_prob)
    gat_edge_preds.append(pred_gat_edge)
    smiles_preds.append(pred_smiles_list)
    pool_edgeidx_preds.append(pred_pool_edgeidx)
    index_batch_preds.append(pred_batch_index)
    return  perms_preds, scores_preds, features_x_preds, labels_x_preds, predictions_preds, \
            preLable_preds, preProb_preds, gat_edge_preds, smiles_preds, pool_edgeidx_preds, index_batch_preds, results_df



# ---- 函数 T25： plot_prob，绘制预测分类图像
def plot_prob(probabilities,namelable,cid):
    # 创建柱状图
    plt.figure(figsize=(6, 6))
    bars = plt.bar(['0', '1'], probabilities, color=['blue', 'red'], width=0.4)
    # 设置坐标轴
    plt.ylim(0, 1.1)  # 为顶部文本留出空间
    # 设置标题和标签
    # plt.title(f"{namelable}_{cid}", pad=20, fontsize=10, fontweight='bold')
    plt.title(f"{namelable}_{cid}", pad=20, fontsize=12)
    plt.xlabel('Class', fontsize=12, labelpad=10)
    plt.ylabel('Probability', fontsize=12, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(np.arange(0, 1.1, 0.2), fontsize=10)
    # 在柱子顶端显示概率值（保留两位小数）
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02,
                 f'{height:.4f}',
                 ha='center', va='bottom', fontsize=12, color='black')
    # 保存图像到内存中，并编码为 base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    img_bytes = buf.read()
    base64_str = base64.b64encode(img_bytes).decode('utf-8')
    return f"data:image/png;base64,{base64_str}"





# 函数 P41，pred_pool_nod：  预测的化合物一个一个生成可能的贡献度高的子结构节点的索引和权重
def pred_pool_nod(nodesize=None, best_ecpoch=0, chemidx=0, perms=None, batchs=None, scores=None):
    '''
    nodesize, 数据集中每个分子的节点数量，tensor
    best_ecpoch， 选择最优训练轮数，数值
    chemidx， 分子索引，0，1，n，第几个
    perms, 训练后返回的节点索引合计，[tensor,tensor], eg. = perms_tests
    batchs, 训练后返回的节点所属分子，[0,0,1,1...], eg. = index_batch_tests
    scores, 训练后返回的节点权重，[tensor,tensor], eg. = scores_tests    
    返回：
        pool_nod_index: 指定批次池化后保留的节点的原始索引，list
        pool_nod_score: 指定批次池化后保留的节点的权重，list
    '''
    # 原始节点数量:
    num_nodes_per_mol = nodesize[chemidx]
    offset = torch.cumsum(num_nodes_per_mol, dim=0) - num_nodes_per_mol # 累积和（偏移量）
    # 全局索引 perm
    perm = perms[best_ecpoch][chemidx]
    
    # 分子归属（batch）
    # batch = torch.tensor(index_batch_tests[best_ecpoch])
    batchsplit = []
    startn=0
    for i in range(len(perms[best_ecpoch])):
        splitn = perms[best_ecpoch][i].size()[0]
        stopn = startn + splitn
        batch_split = torch.tensor(batchs[best_ecpoch][startn:stopn])
        startn=stopn
        batchsplit.append(batch_split)
    batch = batchsplit[chemidx]
    # 映射到局部索引
    original_index = perm - offset[batch]
    nodes_per_newidx = torch.bincount(batch) # 计算注意力池化后每个分子包含的原子数量
    # 通过使用 torch.split 方法按照 nodes_per_batch 中的数量切分 original_index
    split_nod_index = torch.split(original_index, nodes_per_newidx.tolist())
    # 将每个分子索引存入列表
    pool_nod_index = [indices for indices in split_nod_index]
    # ----节点得分
    pool_score = scores[best_ecpoch][chemidx]
    split_nod_score = torch.split(pool_score, nodes_per_newidx.tolist())
    pool_nod_score = [indices for indices in split_nod_score]
    return pool_nod_index, pool_nod_score



# 函数 P42，get_color： 定义一个函数来计算节点和键的颜色
def get_color(weight, weights_list=None):
    """
    根据权重生成颜色，仅使用纯蓝、鲜红色、红色
    参数:
        weight (float): 当前节点的权重值
        weights_list (list): 所有节点的权重列表（用于动态计算min/max）
    """
    # 动态计算min/max权重
    if weights_list is not None:
        min_weight = min(weights_list)
        max_weight = max(weights_list)
    else:
        min_weight, max_weight = 0, 1
    
    # 归一化权重到0-1范围
    if max_weight == min_weight:
        norm_weight = 0.5
    else:
        norm_weight = (weight - min_weight) / (max_weight - min_weight)
    
    # 分两段颜色映射（蓝 → 鲜红 → 红）
    if norm_weight < 0.5:
        # 蓝(0,0,255) → 鲜红(255,50,50)
        r = int(510 * norm_weight)          # 0 → 255
        r = min(r, 255)
        g = int(100 * norm_weight)          # 0 → 50
        g = min(g, 50)
        b = int(255 - 410 * norm_weight)    # 255 → 50
        b = max(b, 0)  # 确保不低于0
        return (r/255, g/255, b/255)
    else:
        # 鲜红(255,50,50) → 红(255,0,0)
        gb_decrement = int(100 * (norm_weight - 0.5)/0.5)  # 0 → 100
        gb = 50 - gb_decrement
        gb = max(gb, 0)
        return (1.0, gb/255, gb/255)




# 函数 P43，pred_plt_struct_alert： 绘制图片并保存：
def pred_plt_struct_alert(index=None, weight=None, smiles=None, namelable="nr", cid=0, sid=0):
    # sid, smiles的索引
    atom_idex = index[0].tolist()
    atom_score = weight[0].tolist()
    # 对应的分子字符串
    smile = smiles[0][sid]
    smile = smile.strip()
    mol = Chem.MolFromSmiles(smile)
    smilec = Chem.MolToSmiles(mol, canonical=True)
    mol = Chem.AddHs(mol)
    # 设置原子的颜色
    atom_colors = {atom_idex[i]: get_color(atom_score[i], weights_list=atom_score) for i in range(len(atom_idex))}
    # --- 在内存中绘制图像 ---
    # 1. 创建 Cairo 绘图对象（直接生成 PNG 二进制数据）
    drawer = rdMolDraw2D.MolDraw2DCairo(800, 800)
    # 2. 配置绘图选项（可选）
    #opts = drawer.drawOptions()
    #opts.backgroundColour = (1, 1, 1, 0)  # 透明背景
    # 3. 绘制分子并高亮原子
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=atom_idex,
        highlightAtomColors=atom_colors
    )
    # --- 生成 Base64 字符串 ---
    # 1. 获取 PNG 二进制数据
    png_data = drawer.GetDrawingText()  # Cairo 直接返回 PNG 二进制    
    # 2. 编码为 Base64
    base64_str = base64.b64encode(png_data).decode("utf-8")    
    # 3. 构建可直接嵌入 HTML 的 Data URI
    return f"data:image/png;base64,{base64_str}"


'''
# 函数 P43，pred_plt_struct_alert： 绘制图片并保存：
def pred_plt_struct_alert(index=None, weight=None, smiles=None, namelable="nr", cid=0, sid=0):
    """
    修改后返回Base64编码的图像字符串
    index: 保留的节点的索引，tensor
    weight: 节点权重，tensor
    smiles: 批次的字符串，字典
    sid: smile 索引，绘制第几个
    """
    # 转换Tensor数据到Python原生类型
    atom_idex = index[0].tolist()
    atom_score = weight[0].tolist()   
    # 分子处理流程
    smile = smiles[0][sid].strip()
    mol = Chem.MolFromSmiles(smile)
    mol = Chem.AddHs(mol)    
    # 颜色映射
    atom_colors = {
        atom_idex[i]: get_color(atom_score[i], weights_list=atom_score) 
        for i in range(len(atom_idex))
    }    
    # 创建内存绘图对象
    drawer = rdMolDraw2D.MolDraw2DSVG(800, 800)    
    # 绘制到内存
    drawer.DrawMolecule(
        mol,
        highlightAtoms=atom_idex,
        highlightAtomColors=atom_colors
    )
    drawer.FinishDrawing()    
    # 获取SVG数据并编码
    svg_data = drawer.GetDrawingText()
    b64_svg = base64.b64encode(svg_data.encode("utf-8")).decode("utf-8")    
    # 返回可直接嵌入HTML的Base64字符串
    return f"data:image/svg+xml;base64,{b64_svg}"

'''
    
'''   
    #绘制图片
    img = Draw.MolToImage(mol, highlightAtoms=atom_idex, highlightAtomColors=atom_colors)
    buf = io.BytesIO()
    img.save(buf, format='PNG',dpi=300)
    buf.seek(0)
    base64_str = base64.b64encode(buf.read()).decode('utf-8')
    return f"data:image/png;base64,{base64_str}"
'''   
    
    
    
'''    
    # 创建内存绘图对象
    drawer = rdMolDraw2D.MolDraw2DSVG(800, 800)    
    # 绘制到内存
    drawer.DrawMolecule(
        mol,
        highlightAtoms=atom_idex,
        highlightAtomColors=atom_colors
    )
    drawer.FinishDrawing()    
    # 获取SVG数据并编码
    svg_data = drawer.GetDrawingText()
    b64_svg = base64.b64encode(svg_data.encode()).decode()    
    # 返回可直接嵌入HTML的Base64字符串
    return f"data:image/svg+xml;base64,{b64_svg}"
'''


# ---- 最终版模型，不再调整，除非不平衡数据有问题
class GCTN3D(torch.nn.Module):  # 定义了一个新的类GCN，它继承自torch.nn.Module。
    # 类初始化 (__init__ 方法)
    def __init__(
            self,
            # 3D GVP模型参数.这种组合使模型能够同时考虑节点的基本特征和几何特征，从而更好地捕捉分子的结构信息。
            node_in_dim: tuple,  # 节点标量和向量维度, 例如：[66, 1]
            node_h_dim: tuple,  # 节点特征的隐藏维度[si_h, vi_h], 例如：[128, 64]
            edge_in_dim: tuple,  # 边标量和向量维度, 例如：[16, 1],
            edge_h_dim: tuple,  # 边点特征的隐藏维度[si_h, vi_h], 例如：[32, 1]
            gvpdrop: float,  # GVP卷积层丢弃率
            # GAT层参数
            # node_in_channel: int,  # 原始原子特征数量
            gat_hidden_channel: int,  # gat层隐藏层的原子特征数量
            gat_out_channel: int,  # gat层输出层的原子特征数量
            head: int,  # 例如1到4个头，然后根据模型性能逐步增加
            negative_slope: float,  # LeakyReLU 激活函数的负斜率, default=0.2
            gatdropout: float,  # GAT层丢弃率
            edge_dim: int,  # 键特征的个数，edge_attr的第二个维度
            pratio: float,  # 池化后的图中节点的比例。ratio=0.5表示保留一半的节点。
            # 分子指纹线性层参数：
            ecfp_dim: int,  # 线性层隐藏层的原子特征数量
            hidden_dim: int,  # 线性层隐藏层的原子特征数量
            pubchem_dim: int,  # 线性层隐藏层的原子特征数量
            fgout_dim: int,  # 线性层隐藏层的原子特征数量
            fgdropout: float,  # 有助于防止过拟合, dropout率通常设置在0到0.5之间, default=0
            # 全连接层参数：
            lin_hidden_channel: int,  # 线性层隐藏层的原子特征数量
            dropout: float,  # 有助于防止过拟合, dropout率通常设置在0到0.5之间, default=0
            num_class: int  # 几分类任务
    ):
        super(GCTN3D, self).__init__()        
        # 3D特征GVP层：
        # 节点标量和向量特征处理：                
        self.gvpnod = gvp.GVP(node_in_dim, node_h_dim, activations=(None, None), vector_gate=False)
        self.gvpedge = gvp.GVP(edge_in_dim, edge_h_dim, activations=(None, None), vector_gate=False)
        self.gvpcov1 = gvp.GVPConvLayer(node_h_dim, edge_h_dim, n_message=2, \
                                        n_feedforward=2, drop_rate=gvpdrop, vector_gate=False)
        sdim, _ = node_h_dim
        self.GVPout = nn.Sequential(
            gvp.GVP(node_h_dim, (sdim, 0)),
            nn.Dropout(p=gvpdrop)  # 在 GVP 层后增加 Dropout
        )
        '''
        n_message,消息传递中 GVP 层的数量。控制消息函数的复杂性。通常设置为 1-3。
        n_feedforward, 前馈网络中 GVP 层的数量。控制节点特征更新的复杂性。较大的值通常用于捕获更复杂的特征关系。
        autoregressive, 是否启用自回归消息传递模式。如果为 True，将使用 autoregressive_x 进行前向和后向分开的消息传递。
        activations, GVP 中标量和向量部分的激活函数，默认为 (F.relu, torch.sigmoid)。标量部分的激活函数一般为非线性（如 ReLU），向量部分一般为归一化。
        vector_gate, 是否启用向量 gating。如果为 True，向量特征将通过 gating 机制控制其贡献。通过标量特征生成一个权重（或门控值），
        用于调节向量特征的强度。这种机制可以提高模型对向量特征的表达能力，同时抑制可能的噪声。
        def __init__(self, node_dims, edge_dims,
                 n_message=3, n_feedforward=2, drop_rate=.1,
                 autoregressive=False, 
                 activations=(F.relu, torch.sigmoid), vector_gate=False):
        '''
        # ---- 使用GAT层学习2D图分子特征
        # 添加两层GAT层：
        # 图注意力层1：将64维特征映射到32维，边特征的维度由 edge_attr 的维度决定
        # self.nomgvp = nn.BatchNorm1d(sdim)
        self.gat2 = GATConv(sdim, gat_out_channel, heads=head,
                            negative_slope=negative_slope, dropout=gatdropout, concat=True,
                            add_self_loops=False, fill_value="mean", edge_dim=edge_dim, 
                            bias =False)      # , residual=False   
        # self.nomgat = nn.BatchNorm1d(gat_out_channel * head)
        '''
        self.gat2 = TransformerConv(sdim, gat_out_channel, heads=head,
                            concat=True, beta=True, dropout=gatdropout, edge_dim=edge_dim, 
                            bias =True, root_weight= False)
        # beta, 是否启用变换器式的残差权重参数：True：会引入一个额外的学习参数 beta，表示跳跃连接的权重。
        # root_weight ,是否启用根节点的权重：True：包含根节点特征的权重。False：忽略根节点权重，仅使用邻居节点的信息。
        '''
        # self.gatliner =  nn.Linear(gat_out_channel * head, gat_out_channel)
        # 自注意力池化层：
        # self.pool = SAGPooling(sdim + gat_out_channel * head, ratio=pratio, GNN=GCNConv)
        self.pool = SAGPooling(gat_out_channel * head, ratio=pratio, GNN=GCNConv) # nonlinearity default "tanh"
        self.nompool = nn.BatchNorm1d(gat_out_channel * head)
        # ---- 使用线性层处理分子指纹特征：
        # 总体来说，ECFP + PubChem是一个在大多数任务中效果较好的组合。
        # 分别处理 ECFP 和 PubChem 特征
        self.ecfpLayer1 = nn.Linear(ecfp_dim, hidden_dim)  # 第一个线性层
        # PubChem特征的处理（2个线性层）
        self.pubchemLayer1 = nn.Linear(pubchem_dim, hidden_dim)  # 第一个线性层
        # 合并两个指纹特征：
        self.fg_merge = nn.Linear(hidden_dim * 2, fgout_dim)  # 合并后的输出       
        # self.fg_merge2 = nn.Linear(fgout_dim, fgout_dim // 2)  # 合并后的输出
        # 加入一个指纹dropout层：
        self.fgdrop = nn.Dropout(p=fgdropout)
        # self.nomfg = nn.BatchNorm1d(fgout_dim)
        # 合并三特征后的标准化层：
        # self.nom = nn.BatchNorm1d((sdim + gat_out_channel * head) * 2 + fgout_dim)
        self.nom = nn.BatchNorm1d(gat_out_channel * head * 2 + fgout_dim)
        # self.nom = LayerNorm(gat_out_channel * head * 2 + fgout_dim)
        # 全连接层:
        # self.fc1 = nn.Linear((sdim + gat_out_channel * head) * 2 + fgout_dim, lin_hidden_channel)
        self.fc1 = nn.Linear(gat_out_channel * head * 2 + fgout_dim, lin_hidden_channel)
        self.fc2 = nn.Linear(lin_hidden_channel, lin_hidden_channel // 2)
        self.dropout = nn.Dropout(p=dropout)
        self.fc3 = nn.Linear(lin_hidden_channel // 2, lin_hidden_channel // 4)
        self.fc4 = nn.Linear(lin_hidden_channel // 4, num_class)
        # self.fc3 = nn.Linear(lin_hidden_channel // 2, num_class)
        # 定义了模型的前向传播函数。x是节点特征，edge_index是图的边索引，
        #   batch_index是批处理中的样本索引。
    def forward(self, x, edge_index, edge_attr, batch_index, node_s, node_v, edge_s, edge_v, vector_index, ecfp, maccs, pubchem):
        # @--GVP层3D特征：
        gvp_n = (x, node_v)
        gvp_e = (edge_s, edge_v)
        gvp_vector_index = vector_index
        # ----处理节点和边的标量和向量特征：
        gvp_n = self.gvpnod(gvp_n)
        gvp_e = self.gvpedge(gvp_e)
        # ----经过两层GVP卷积层，更新节点标量和向量特征：
        gvp_cov1 = self.gvpcov1(gvp_n, gvp_vector_index, gvp_e) 
        # gvp_cov2 = self.gvpcov2(gvp_cov1, gvp_vector_index, gvp_e)
        # ----经过一层GVP只保留节点标量特征：
        gvp_out = self.GVPout(gvp_cov1)
        # gvp_out = F.relu(self.nomgvp(gvp_out))
        # gvp_out = F.relu(gvp_out)
        # print(f'After GVP: {gvp_out.shape}')
        # @--GATConv两层，多头注意力机制，处理图信息：
        # ----Gat1 layer
        # gsa1 = F.relu(self.gsage1(gvp_out, edge_index))
        # print(f'After gsa1: {gsa1.shape}')
        # gat1, (edge_idx2, attn_wt2) = self.gat1(gvp_out, edge_index, edge_attr, return_attention_weights=True)
        # gat1 = F.relu(gat1)        
        # ----Gat2 layer
        gat2, (edge_idx2, attn_wt2) = self.gat2(gvp_out, edge_index, edge_attr, return_attention_weights=True)
        gat2 = F.relu(gat2)
        # gat2 = F.relu(self.nomgat(gat2))
        # gat2 = F.relu(self.gatliner(gat2))
        # print(f'After gat2: {gat2.shape}')
        # @--将GVP层返回的节点标量特征和GATConv层特征拼接
        # gvp_gat = torch.cat([gvp_out, gat2], dim=1)
        # print(f'After gvp_gat: {gvp_gat.shape}')
        # @--自注意力池化层SAGPooling返回
        #   perm: 保留下来的节点的索引。score: 每个节点的注意力得分。
        x_pool, eidx_pool, eat_pool, batch_pool, perm, score = self.pool(gat2, edge_index, edge_attr, batch_index)
        x_pool = F.relu(self.nompool(x_pool))
        # print(f'After x_pool: {x_pool.shape}')
        # @--读出层：图最大池化和平均池化
        x_readGraph = torch.cat([gmp(x_pool, batch_pool), gap(x_pool, batch_pool)], dim=1)
        # x_readGraph = gmp(x_pool, batch_index)
        # print(f'After max and mean: {x_readGraph.shape}')
        # @--指纹特征：
        ecfp1 = F.relu(self.ecfpLayer1(ecfp))
        # print(f'After ECFP: {ecfp2.shape}')
        pubchem1 = F.relu(self.pubchemLayer1(pubchem))
        # print(f'After pubchem: {pubchem2.shape}')
        # ----合并两个指纹特征：
        ecfp_pubchem = torch.cat([ecfp1, pubchem1], dim=1)
        # print(f'After merge ECFP and pubchem: {ecfp_pubchem.shape}')
        # ----在经过一层线性层输出：
        fg = F.relu(self.fg_merge(ecfp_pubchem))
        # fg = F.relu(self.fg_merge2(fg))
        fg = self.fgdrop(fg)  # dropout层
        # fg = F.relu(self.nomfg(fg))
        # print(f'After merge FG: {fg.shape}')
        # --合并图特征和分子指纹特征：
        readout = torch.cat([x_readGraph, fg], dim=1)
        # print(f'After merge ALL: {readout.shape}')
        readout = F.relu(self.nom(readout))
        # --全连接层：
        xo = F.relu(self.fc1(readout))
        xo = F.relu(self.fc2(xo))
        xo = self.dropout(xo)  # dropout层
        xo = F.relu(self.fc3(xo))
        out = self.fc4(xo)
        # out = self.fc3(xo)  # Apply a final (linear) classifier.
        # 返回模型的输出和隐藏层的特征，隐藏层的特征可能用于进一步的分析或可视化。
        return out, (edge_idx2, attn_wt2), x_pool, eidx_pool, eat_pool, perm, score, xo, batch_pool



######################################################################################################

modelD = GCTN3D(
        node_in_dim=[98, 1],
        node_h_dim=[128, 32], #128,32
        edge_in_dim=[16, 1],
        edge_h_dim=[32, 1],
        gvpdrop=0.05, # 0.25
        # node_in_channel=98,
        gat_hidden_channel=256,
        gat_out_channel=64, #64
        head=2,
        negative_slope=0.25,
        gatdropout=0.25,
        edge_dim=12,
        pratio=0.7, # 0.5
        ecfp_dim=1024,
        hidden_dim=128, # 128
        pubchem_dim=881,
        fgout_dim=64, # 64
        fgdropout=0.25,
        lin_hidden_channel=128, #128
        dropout=0.25,
        num_class=2
)





modelPPARGag = GCTN3D(
    node_in_dim=[98, 1],
    node_h_dim=[128, 32], #128,32
    edge_in_dim=[16, 1],
    edge_h_dim=[32, 1],
    gvpdrop=0.3089526725864939, # 0.25
    # node_in_channel=98,
    gat_hidden_channel=512,
    gat_out_channel=64, #64
    head=1,
    negative_slope=0.2800328620431517,
    gatdropout=0.22601511085921297,
    edge_dim=12,
    pratio=0.587628961439613, # 0.5
    ecfp_dim=1024,
    hidden_dim=64, # 128
    pubchem_dim=881,
    fgout_dim=128, # 64
    fgdropout=0.33693201251986893,
    lin_hidden_channel=64, #128
    dropout=0.411342465355809,
    num_class=2
)



modelPPARGbd = GCTN3D(
    node_in_dim=[98, 1],
    node_h_dim=[128, 32], #128,32
    edge_in_dim=[16, 1],
    edge_h_dim=[32, 1],
    gvpdrop=0.10657755902381272, # 0.25
    # node_in_channel=98,
    gat_hidden_channel=128,
    gat_out_channel=128, #64
    head=2,
    negative_slope=0.2282467295530172,
    gatdropout=0.4094605449318529,
    edge_dim=12,
    pratio=0.9228290603800553, # 0.5
    ecfp_dim=1024,
    hidden_dim=128, # 128
    pubchem_dim=881,
    fgout_dim=128, # 64
    fgdropout=0.4204039321146757,
    lin_hidden_channel=64, #128
    dropout=0.4443545691791124,
    num_class=2
)


modelFXRbd = GCTN3D(
    node_in_dim=[98, 1],
    node_h_dim=[128, 32], #128,32
    edge_in_dim=[16, 1],
    edge_h_dim=[32, 1],
    gvpdrop=0.4465144848707897, # 0.25
    # node_in_channel=98,
    gat_hidden_channel=256,
    gat_out_channel=64, #64
    head=3,
    negative_slope=0.1329982673801438,
    gatdropout=0.19007199863066981,
    edge_dim=12,
    pratio=0.8724249129261609, # 0.5
    ecfp_dim=1024,
    hidden_dim=256, # 128
    pubchem_dim=881,
    fgout_dim=256, # 64
    fgdropout=0.1090415705259982,
    lin_hidden_channel=512, #128
    dropout=0.2978517121541364,
    num_class=2
)



# ##################################-------------- 激动：
######################################################################################################
# 默认

def input_chemshiny(inputdata,
    seed=1234,
    savedir="/your/model/weights/dir",
    namelable = "agonist_AR",
    modelnum = modelD):
    # ------划分数据集：   
    batch_size = 1
    pre_loader, pre_nodsize, pre_smiles, pre_cid = get_pre_datasetloder(inputdata, batch_size=batch_size, seed=1234)
    # 加载模型
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weight_save_path = os.path.join(savedir, f'model_weights_{namelable}.pth')
    # ---- 模型参数
    model = modelnum
    # ---- 加载模型权重
    model.load_state_dict(torch.load(weight_save_path,map_location=torch.device('cpu')))
    model.eval()  # 如果是推理阶段，设置为评估模式
    torch.manual_seed(seed) # 设置训练随机种子
    model = model.to(device)
    # ---- 数据预测
    set_seed(seed)
    # 数据预测：
    perms_preds, scores_preds, features_x_preds, labels_x_preds, predictions_preds, \
    preLable_preds, preProb_preds, gat_edge_preds, smiles_preds, pool_edgeidx_preds, \
    index_batch_preds, results_df = run_pred(model, pre_loader, device, seed=seed)
    # --------提取所有cid（假设inputdata是列表结构）
    cids = [data.cid for data in inputdata]
    # 添加到DataFrame
    results_df["cid"] = cids
    indices = results_df.index
    selected_rows = results_df
    # --------绘制预测分类图像
    # 遍历 DataFrame 的每一行
    for index, row in selected_rows.iterrows():
        cid = row['cid']
        # cid = row['CanonicalSMILES']
        prob = row['Predicted_Probability']    
        probplt = plot_prob(prob,namelable,cid)
    # --------绘制分子图注意力贡献结构
    for chemidx in indices:
        # 从 results_df 中获取当前索引对应的 cid
        current_cid = results_df.loc[chemidx, "cid"]   
        # 调用预测函数
        pool_nod_index, pool_nod_score = pred_pool_nod(
            nodesize=pre_nodsize,
            best_ecpoch=0,
            chemidx=chemidx,  # 这里的 chemidx 是当前处理的索引
            perms=perms_preds,
            batchs=index_batch_preds,
            scores=scores_preds
        )    
        # 调用绘图函数，传递正确的 cid
        pltatom = pred_plt_struct_alert(
            index=pool_nod_index,
            weight=pool_nod_score,
            smiles=smiles_preds,  # 假设 smiles_preds 已包含所有化合物数据
            namelable=namelable,
            cid=current_cid,  # 关键修改：使用动态获取的 cid
            sid=chemidx
        )       
    return results_df, probplt, pltatom










'''
def input_chemshiny(inputdata,seed=1234,savelable = "n5",best_epoch = 9,savedir="/your/model/weights/dir",namelable = "arAgonist"):
    # ------划分数据集：   
    batch_size = 1
    pre_loader, pre_nodsize, pre_smiles, pre_cid = get_pre_datasetloder(inputdata, batch_size=batch_size, seed=1234)
    # 加载模型
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weight_save_path = os.path.join(savedir, f'/{namelable}/model_weights_{savelable}_{best_epoch}.pth')
    # ---- 模型参数
    model = GCTN3D(
        node_in_dim=[98, 1],
        node_h_dim=[128, 32], #128,32
        edge_in_dim=[16, 1],
        edge_h_dim=[32, 1],
        gvpdrop=0.05, # 0.25
        # node_in_channel=98,
        gat_hidden_channel=256,
        gat_out_channel=64, #64
        head=2,
        negative_slope=0.25,
        gatdropout=0.25,
        edge_dim=12,
        pratio=0.7, # 0.5
        ecfp_dim=1024,
        hidden_dim=128, # 128
        pubchem_dim=881,
        fgout_dim=64, # 64
        fgdropout=0.25,
        lin_hidden_channel=128, #128
        dropout=0.25,
        num_class=2
    )
    # ---- 加载模型权重
    model.load_state_dict(torch.load(weight_save_path,map_location=torch.device('cpu')))
    model.eval()  # 如果是推理阶段，设置为评估模式
    torch.manual_seed(seed) # 设置训练随机种子
    model = model.to(device)
    # ---- 数据预测
    set_seed(seed)
    # 数据预测：
    perms_preds, scores_preds, features_x_preds, labels_x_preds, predictions_preds, \
    preLable_preds, preProb_preds, gat_edge_preds, smiles_preds, pool_edgeidx_preds, \
    index_batch_preds, results_df = run_pred(model, pre_loader, device, seed=seed)
    # --------提取所有cid（假设inputdata是列表结构）
    cids = [data.cid for data in inputdata]
    # 添加到DataFrame
    results_df["cid"] = cids
    indices = results_df.index
    selected_rows = results_df
    # --------绘制预测分类图像
    # 遍历 DataFrame 的每一行
    for index, row in selected_rows.iterrows():
        cid = row['cid']
        prob = row['Predicted_Probability']    
        probplt = plot_prob(prob,namelable,cid)
    # --------绘制分子图注意力贡献结构
    for chemidx in indices:
        # 从 results_df 中获取当前索引对应的 cid
        current_cid = results_df.loc[chemidx, "cid"]   
        # 调用预测函数
        pool_nod_index, pool_nod_score = pred_pool_nod(
            nodesize=pre_nodsize,
            best_ecpoch=0,
            chemidx=chemidx,  # 这里的 chemidx 是当前处理的索引
            perms=perms_preds,
            batchs=index_batch_preds,
            scores=scores_preds
        )    
        # 调用绘图函数，传递正确的 cid
        pltatom = pred_plt_struct_alert(
            index=pool_nod_index,
            weight=pool_nod_score,
            smiles=smiles_preds,  # 假设 smiles_preds 已包含所有化合物数据
            namelable=namelable,
            cid=current_cid,  # 关键修改：使用动态获取的 cid
            sid=chemidx
        )       
    return results_df, probplt, pltatom





def input_chemshiny(indata,inputpath,infilename,seed=1234,savelable = "n5",best_epoch = 9,savedir,):
    inputdata = torch.load(os.path.join(inputpath, infilename))
    # ------划分数据集：   
    batch_size = 1
    pre_loader, pre_nodsize, pre_smiles, pre_cid = get_pre_datasetloder(inputdata, batch_size=batch_size, seed=seed)
    # 加载模型
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weight_save_path = os.path.join(savedir, f'model_weights_{savelable}_{best_epoch}.pth')
    # ---- 模型参数
    model = GCTN3D(
        node_in_dim=[98, 1],
        node_h_dim=[128, 32], #128,32
        edge_in_dim=[16, 1],
        edge_h_dim=[32, 1],
        gvpdrop=0.05, # 0.25
        # node_in_channel=98,
        gat_hidden_channel=256,
        gat_out_channel=64, #64
        head=2,
        negative_slope=0.25,
        gatdropout=0.25,
        edge_dim=12,
        pratio=0.7, # 0.5
        ecfp_dim=1024,
        hidden_dim=128, # 128
        pubchem_dim=881,
        fgout_dim=64, # 64
        fgdropout=0.25,
        lin_hidden_channel=128, #128
        dropout=0.25,
        num_class=2
    )
    # ---- 加载模型权重
    model.load_state_dict(torch.load(weight_save_path))
    model.eval()  # 如果是推理阶段，设置为评估模式
    torch.manual_seed(seed) # 设置训练随机种子
    model = model.to(device)
    # ---- 数据预测
    set_seed(seed)
    # 数据预测：
    perms_preds, scores_preds, features_x_preds, labels_x_preds, predictions_preds, \
    preLable_preds, preProb_preds, gat_edge_preds, smiles_preds, pool_edgeidx_preds, \
    index_batch_preds, results_df = run_pred(model, pre_loader, device, seed=seed)
    # ------结果保存路径
    namelable = "arAgonist"
    # resultpath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist"
    # probpath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist/probplot"
    # chempath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist/chemplot"
    # --------提取所有cid（假设inputdata是列表结构）
    cids = [data.cid for data in inputdata]
    # 添加到DataFrame
    results_df["cid"] = cids
    # -------保存文件：
    # ---构造完整文件路径
    # save_filename = f"{namelable}_predict_result.csv"
    # result_save_path = os.path.join(resultpath, save_filename)
    # ---保存 results_df 到 CSV（不保留索引列）
    # results_df.to_csv(result_save_path, index=False, encoding='utf-8')
    # -------直接传入 indices 索引列表
    selected_rows = results_df
    # --------绘制预测分类图像
    # 遍历 DataFrame 的每一行
    for index, row in selected_rows.iterrows():
        cid = row['cid']
        prob = row['Predicted_Probability']    
        # 构造文件名和保存路径
        # filename = f"{namelable}_{cid}_classification_probability.pdf"
        # save_path = os.path.join(probpath, filename)    
        # 调用绘图函数保存图像
        probplt = plot_prob(prob,namelable,cid)
    # --------绘制分子图注意力贡献结构
    # 假设 indices 是你需要处理的索引列表（如之前定义的 Index 对象）
    for chemidx in indices:
        # 从 results_df 中获取当前索引对应的 cid
        current_cid = results_df.loc[chemidx, "cid"]   
        # 调用预测函数
        pool_nod_index, pool_nod_score = pred_pool_nod(
            nodesize=pre_nodsize,
            best_ecpoch=0,
            chemidx=chemidx,  # 这里的 chemidx 是当前处理的索引
            perms=perms_preds,
            batchs=index_batch_preds,
            scores=scores_preds
        )    
        # 调用绘图函数，传递正确的 cid
        pltatom = pred_plt_struct_alert(
            index=pool_nod_index,
            weight=pool_nod_score,
            smiles=smiles_preds,  # 假设 smiles_preds 已包含所有化合物数据
            namelable=namelable,
            cid=current_cid,  # 关键修改：使用动态获取的 cid
            sid=chemidx
        )
        
    return results_df, probplt, pltatom
    



##################################
#
#    加载需要预测的数据
#
######
# ---- 加载数据：
inputpath = "/home/gaoh/pygat/dataset/data2412/output"      #需根据数据集修改
infilename = "EDCnoEDC_2.pth"  # PAES_2.pth
# inputdata = torch.load(os.path.join(inputpath, infilename), weights_only=False)
inputdata = torch.load(os.path.join(inputpath, infilename))

# ------划分数据集：
seed=1234
set_seed(seed)
batch_size = 1
pre_loader, pre_nodsize, pre_smiles, \
pre_cid = get_pre_datasetloder(inputdata, batch_size=batch_size, seed=seed)






######################################################################################################
# ##################################-------------- AR激动：
######################################################################################################

# n5; 9; 默认



# -- 模型相应参数
savedir = "/home/gaoh/pygat/dataset/data2412/model/arAgonist2"
savelable = "n5"
best_epoch = 9
batch_size = 1
seed  = 2345
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
weight_save_path = os.path.join(savedir, f'model_weights_{savelable}_{best_epoch}.pth')


# ----加载保存的最优模型
del model  # 删除模型
del optimizer  # 删除优化器
gc.collect()  # 触发垃圾回收
torch.cuda.empty_cache()  # 清理显存


# ---- 模型参数
model = GCTN3D(
    node_in_dim=[98, 1],
    node_h_dim=[128, 32], #128,32
    edge_in_dim=[16, 1],
    edge_h_dim=[32, 1],
    gvpdrop=0.05, # 0.25
    # node_in_channel=98,
    gat_hidden_channel=256,
    gat_out_channel=64, #64
    head=2,
    negative_slope=0.25,
    gatdropout=0.25,
    edge_dim=12,
    pratio=0.7, # 0.5
    ecfp_dim=1024,
    hidden_dim=128, # 128
    pubchem_dim=881,
    fgout_dim=64, # 64
    fgdropout=0.25,
    lin_hidden_channel=128, #128
    dropout=0.25,
    num_class=2
)


# ---- 加载模型权重
model.load_state_dict(torch.load(weight_save_path))
model.eval()  # 如果是推理阶段，设置为评估模式
torch.manual_seed(seed) # 设置训练随机种子
model = model.to(device)


# ---- 数据预测
set_seed(seed)
# 数据预测：
perms_preds, scores_preds, features_x_preds, labels_x_preds, predictions_preds, \
preLable_preds, preProb_preds, gat_edge_preds, smiles_preds, pool_edgeidx_preds, \
index_batch_preds, results_df = run_pred(model, pre_loader, device, seed=seed)


# ------结果保存路径
namelable = "arAgonist"
resultpath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist"
probpath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist/probplot"
chempath = "/home/gaoh/pygat/dataset/data2412/predict/arAgonist/chemplot"


# -------查看结果
print(results_df.head())


# 方法 1：按顺序直接添加（假设数据顺序一致）
# --------提取所有cid（假设inputdata是列表结构）
cids = [data.cid for data in inputdata]
# 添加到DataFrame
results_df["cid"] = cids


# --------查看 Predicted_Label 列中 0 和 1 的分布
label_distribution = results_df['Predicted_Label'].value_counts()
print(label_distribution)
# Predicted_Label
# 0    2025
# 1      28

# --------获取标签为1的索引
indices = results_df[results_df['Predicted_Label'] == 1].index


# -------直接传入 indices 索引列表
selected_rows = results_df.loc[indices]

# ------DEHP和MEHP结果
results_df[results_df["cid"] == 8343]  #DEHP
#0  [0.5878643, 0.41213575]

results_df[results_df["cid"] == 20393]  #MEHP
#0  [0.5880791, 0.41192096]


# --------绘制预测分类图像
# plot_prob(results_df.Predicted_Probability[0], save_path='classification_probability.pdf')
# 遍历 DataFrame 的每一行
for index, row in selected_rows.iterrows():
    cid = row['cid']
    prob = row['Predicted_Probability']    
    # 构造文件名和保存路径
    filename = f"{namelable}_{cid}_classification_probability.pdf"
    save_path = os.path.join(probpath, filename)    
    # 调用绘图函数保存图像
    plot_prob(prob, save_path=save_path)


# --------绘制分子图注意力贡献结构
# 假设 indices 是你需要处理的索引列表（如之前定义的 Index 对象）
for chemidx in indices:
    # 从 results_df 中获取当前索引对应的 cid
    current_cid = results_df.loc[chemidx, "cid"]   
    # 调用预测函数
    pool_nod_index, pool_nod_score = pred_pool_nod(
        nodesize=pre_nodsize,
        best_ecpoch=0,
        chemidx=chemidx,  # 这里的 chemidx 是当前处理的索引
        perms=perms_preds,
        batchs=index_batch_preds,
        scores=scores_preds
    )    
    # 调用绘图函数，传递正确的 cid
    pred_plt_struct_alert(
        index=pool_nod_index,
        weight=pool_nod_score,
        smiles=smiles_preds,  # 假设 smiles_preds 已包含所有化合物数据
        namelable=namelable,
        cid=current_cid,  # 关键修改：使用动态获取的 cid
        sid=chemidx,
        savedir=chempath
    )


# -------保存文件：
# ---构造完整文件路径
save_filename = f"{namelable}_predict_result.csv"
result_save_path = os.path.join(resultpath, save_filename)

# ---保存 results_df 到 CSV（不保留索引列）
results_df.to_csv(result_save_path, index=False, encoding='utf-8')

# ---保存过程文件
datasave = os.path.join(resultpath, f'data_{namelable}.pkl')
with open(datasave, "wb") as f:
    pickle.dump({"perms_preds": perms_preds,
				"scores_preds": scores_preds,
				"features_x_preds": features_x_preds,
				"labels_x_preds": labels_x_preds,
				"predictions_preds": predictions_preds,
				"preLable_preds": preLable_preds,
				"preProb_preds": preProb_preds,
				"gat_edge_preds": gat_edge_preds,
				"smiles_preds": smiles_preds,
				"pool_edgeidx_preds": pool_edgeidx_preds,
				"index_batch_preds": index_batch_preds,
				"results_df": results_df}, f)



'''