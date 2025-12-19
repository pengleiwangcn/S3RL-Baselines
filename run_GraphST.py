import os
import torch
import pandas as pd
import GraphST
import numpy as np
import matplotlib.pyplot as plt
import anndata as ad
import scanpy as sc
from GraphST.utils import clustering
import numpy as np
from time import time


device = torch.device('cuda:0')

def load_DLPFC_data(id, path='./', dim_RNA=3000):

    adata = sc.read_h5ad(os.path.join(path, id, 'sampledata.h5ad'))
    adata.var_names_make_unique()
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=dim_RNA, check_values=False)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    Ann_df = pd.read_csv('%s/%s/annotation.txt'%(path, id), sep='\t', header=None, index_col=0)
    Ann_df.columns = ['Ground Truth']
    adata.obs['Ground Truth'] = Ann_df.loc[adata.obs_names, 'Ground Truth']
    adata = adata[adata.obs.notna().all(axis=1)].copy()
    sc.tl.rank_genes_groups(adata, "Ground Truth", method="wilcoxon")
    
    adata_ =  adata[:, adata.var['highly_variable']]
    adata = adata_.copy()
    adata.X = adata_.X.toarray()
    RNA_emb = adata.X.copy()

    labels = list(adata.obs['Ground Truth'].values)
    labels_set = set(labels)
    labels_dict = {k:v for k, v in zip(labels_set, list(range(len(labels_set))))}
    gt = np.array([labels_dict[i] for i in labels])

    return RNA_emb, gt, adata


ids = ['151507', '151508', '151509', '151510', '151669', '151670', '151671', '151672', '151673', '151674', '151675', '151676']

for id in ids:
    s_time = time()
    RNA_emb, gt, adata = load_DLPFC_data(id, path='../DLPFC/')

    model = GraphST.GraphST(adata, device=device)
    adata = adata[adata.obs.notna().all(axis=1)]
    adata = model.train()
    e_time = time()
    print(f'{id} done, time: {e_time - s_time:.2f}s')