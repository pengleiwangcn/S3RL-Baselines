import warnings
warnings.filterwarnings("ignore")
import scanpy as sc
import os
import STAGATE
import tensorflow as tf


data_path = '../../DLPFC'
data_names = os.listdir(data_path)
data_names = [i for i in data_names if i.isdigit()]

for section_id in data_names:

    n_clusters = 5 if section_id in ['151669','151670','151671','151672'] else 7 
    adata = sc.read_visium(path=os.path.join(data_path,section_id), count_file='filtered_feature_bc_matrix.h5')
    adata.var_names_make_unique()

    #Normalization
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # construct the spatial network
    STAGATE.Cal_Spatial_Net(adata, rad_cutoff=150)
    STAGATE.Stats_Spatial_Net(adata)

    adata = STAGATE.train_STAGATE(adata, alpha=0)

    adata = STAGATE.mclust_R(adata, used_obsm='STAGATE', num_cluster=n_clusters)