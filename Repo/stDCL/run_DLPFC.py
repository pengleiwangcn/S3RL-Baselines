import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import argparse
from stDCL.stDCL_m import *
import argparse

parser = argparse.ArgumentParser(description='stDCL', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

# setting
parser.add_argument('--cuda', type=bool, default=True)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--dataset', type=str, default="151509")
parser.add_argument('--datatype', type=str, default="10x")
parser.add_argument('--n_clusters', type=int, default=7)
parser.add_argument('--prelr', type=float, default=0.001)
parser.add_argument('--lr', type=float, default=0.005)
parser.add_argument('--pre_epochs', type=int, default=500)
parser.add_argument('--epochs', type=int, default=1000)
parser.add_argument('--noise', type=int, default=2)
parser.add_argument('--lambda1', type=float, default=10.0)
parser.add_argument('--lambda2', type=float, default=0.5)
parser.add_argument('--lambda3', type=float, default=0.8)
parser.add_argument('--input', type=int, default=3000)
parser.add_argument('--latent_dim', type=int, default=64)
parser.add_argument('--n_neighbors', type=int, default=3, help='parameter k in spatial graph')
parser.add_argument('--n_neighbors_gene', type=int, default=1, help='parameter k in spatial graph')#15
parser.add_argument('--clustertype', type=str, default="leiden")
parser.add_argument('--preprocess', type=bool, default=True)
parser.add_argument('--radius', type=int, default=50)
args, unknown = parser.parse_known_args()

args.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

file_fold = '../DLPFC/' + args.dataset 
adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()

df_meta = pd.read_csv(file_fold + '/metadata.csv', sep=',')
df_meta_layer = df_meta['layer_guess']
adata.obs['ground_truth'] = df_meta_layer.values
args.n_clusters = len(adata.obs['ground_truth'].unique())

if args.dataset in ['151669', '151670', '151671', '151672']:
    args.n_neighbors_gene = 3

adata = train(adata, args)
