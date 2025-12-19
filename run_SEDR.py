import scanpy as sc
import pandas as pd
from sklearn import metrics
import torch

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


import time
import tracemalloc
import SEDR

data_path = '../../DLPFC'
output_path = './'

data_names = os.listdir(data_path)
data_names = [i for i in data_names if i.isdigit()]

device = 'cuda:0'
for section_id in data_names:
    print(f"================ Start Processing {section_id} ======================")
    random_seed = 2025
    SEDR.fix_seed(random_seed)
    
    n_clusters = 5 if section_id in ['151669','151670','151671','151672'] else 7 
    
    dir_out = f'{output_path}/{section_id}'
    os.makedirs(dir_out, exist_ok=True)
    
    tracemalloc.start()
    start_time = time.time()
    
    # Load data
    adata = sc.read_visium(os.path.join(data_path, section_id))
    adata.var_names_make_unique()

    df_meta = pd.read_csv(os.path.join(data_path, section_id, 'metadata.tsv'), sep='\t')
    adata.obs['layer_guess'] = df_meta['layer_guess'].values

    adata.layers['count'] = adata.X.toarray()
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.filter_genes(adata, min_counts=10)
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", layer='count', n_top_genes=2000)
    adata = adata[:, adata.var['highly_variable'] == True]
    sc.pp.scale(adata)

    adata_X = PCA(n_components=200, random_state=42).fit_transform(adata.X)
    adata.obsm['X_pca'] = adata_X

    graph_dict = SEDR.graph_construction(adata, 12)
    
    sedr_net = SEDR.Sedr(adata.obsm['X_pca'], graph_dict, mode='clustering', device=device)
    using_dec = True
    if using_dec:
        sedr_net.train_with_dec(N=1)
    else:
        sedr_net.train_without_dec(N=1)
    sedr_feat, _, _, _ = sedr_net.process()
    adata.obsm['SEDR'] = sedr_feat
    
    SEDR.mclust_R(adata, n_clusters, use_rep='SEDR', key_added='SEDR')
    print('Clustering finished')
    
    print(f"================ Finished Processing {section_id} ======================")