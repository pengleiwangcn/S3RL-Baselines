import numpy as np
import pandas as pd
import scanpy as sc

import os

def load_DLPFC_data(id, path='./', dim_RNA=2000):

    adata = sc.read_h5ad(os.path.join(path, id, 'sampledata.h5ad'))
    adata.var_names_make_unique()
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=dim_RNA, check_values=False)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    Ann_df = pd.read_csv('%s/%s/annotation.txt'%(path, id), sep='\t', header=None, index_col=0)
    Ann_df.columns = ['Ground Truth']
    adata.obs['Ground Truth'] = Ann_df.loc[adata.obs_names, 'Ground Truth']
    adata = adata[adata.obs.notna().all(axis=1)].copy()

    adata =  adata[:, adata.var['highly_variable']]

    labels = list(adata.obs['Ground Truth'].values)
    labels_set = set(labels)
    labels_dict = {k:v for k, v in zip(labels_set, list(range(len(labels_set))))}
    gt = np.array([labels_dict[i] for i in labels])

    return gt, adata


