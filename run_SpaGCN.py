import pandas as pd
import numpy as np
import scanpy as sc
import SpaGCN as spg
import random, torch
from sklearn import metrics
from pathlib import Path
import cv2

BASE_PATH = Path('../DLPFC')

sample_list = ['151507', '151508', '151509', '151510', 
                '151669', '151670', '151671', '151672', 
                '151673', '151674', '151675', '151676']

ARI_list = []
for sample_name in sample_list:
    dir_input = Path(f'{BASE_PATH}/{sample_name}/')

    n_clusters = 5 if sample_name in ['151669', '151670', '151671', '151672'] else 7

    adata = sc.read_10x_h5(f'{dir_input}/filtered_feature_bc_matrix.h5')
    adata.var_names_make_unique()

    spatial = pd.read_csv(f"{dir_input}/spatial/tissue_positions_list.csv", sep=",", header=None, na_filter=False, index_col=0)
    adata.obs["x1"] = spatial[1]
    adata.obs["x2"] = spatial[2]  # x_array
    adata.obs["x3"] = spatial[3]  # y_array
    adata.obs["x4"] = spatial[4]  # x_pixel
    adata.obs["x5"] = spatial[5]  # y_pixel
    adata = adata[adata.obs["x1"] == 1]
    adata.var_names = [i.upper() for i in adata.var_names]

    x_pixel = adata.obs["x4"].tolist()
    y_pixel = adata.obs["y_pixel"].tolist()
    x_array = adata.obs["x2"].tolist()
    y_array = adata.obs["x3"].tolist()

    img = cv2.imread(f"{dir_input}/spatial/full_image.tif")
    adj = spg.calculate_adj_matrix(
        x=x_pixel, y=y_pixel, x_pixel=x_pixel, y_pixel=y_pixel,
        image=img, beta=49, alpha=1, histology=True
    )

    spg.prefilter_genes(adata, min_cells=3)
    spg.prefilter_specialgenes(adata)
    sc.pp.normalize_per_cell(adata)
    sc.pp.log1p(adata)

    p = 0.5
    l = spg.find_l(p=p, adj=adj, start=100, end=500, sep=1, tol=0.01)
    r_seed = t_seed = n_seed = 100
    res = spg.search_res(
        adata, adj, l, n_clusters, start=0.7, step=0.1, tol=5e-3,
        lr=0.05, max_epochs=20, r_seed=r_seed, t_seed=t_seed, n_seed=n_seed
    )

    clf = spg.SpaGCN()
    clf.set_l(l)
    random.seed(r_seed)
    torch.manual_seed(t_seed)
    np.random.seed(n_seed)
    clf.train(
        adata, adj, init_spa=True, init="louvain", res=res,
        tol=5e-3, lr=0.05, max_epochs=200
    )
    y_pred, _ = clf.predict()
    adata.obs["pred"] = y_pred.astype('category')

    df_meta = pd.read_csv(f'{dir_input}/metadata.tsv', sep='\t')
    df_meta['SpaGCN'] = adata.obs["refined_pred"].tolist()
    df_meta = df_meta[~pd.isnull(df_meta['layer_guess'])]
    ARI = metrics.adjusted_rand_score(df_meta['layer_guess'], df_meta['SpaGCN'])
    print(f'===== Sample: {sample_name} ARI score: {ARI:.3f}')