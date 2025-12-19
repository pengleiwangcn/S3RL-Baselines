import os
import pandas as pd
import numpy as np
import scanpy as sc
from pathlib import Path
import matplotlib.pyplot as plt
import anndata
from sdmbench import compute_ARI, compute_NMI, compute_CHAOS, compute_PAS, compute_ASW, compute_HOM, compute_COM
import time
import tracemalloc
from SpaceFlow import SpaceFlow


def search_resolution(adata, n_clusters):
    for res in sorted(list(np.arange(0.1, 0.5, 0.01)), reverse=True):
        sc.tl.leiden(adata, random_state=0, resolution=res)
        if len(pd.DataFrame(adata.obs['leiden']).leiden.unique()) == n_clusters:
            print(f"Resolution: {res}")
            break
    return res

BASE_PATH = Path('../../DLPFC')
output_path = Path('./')

sample_list = ['151507', '151508', '151509', '151510', 
                '151669', '151670', '151671', '151672', 
                '151673', '151674', '151675', '151676']
        

for sample in sample_list:
    print(f"================ Start Processing {sample} ======================")
    dir_input = Path(f'{BASE_PATH}/{sample}/')
    dir_output = Path(f'{output_path}/{sample}/')
    dir_output.mkdir(parents=True, exist_ok=True)
    
    if sample in ['151669', '151670', '151671', '151672']:
        n_clusters = 5
    else:
        n_clusters = 7
    
    start_time = time.time()
    
    adata = sc.read_visium(dir_input)
    adata.var_names_make_unique()
    gt_df = pd.read_csv(dir_input / 'metadata.tsv', sep='\t')
    adata.obs['layer_guess'] = gt_df['layer_guess']

    sc.pp.filter_genes(adata, min_cells=3)
    sf = SpaceFlow.SpaceFlow(adata=adata)
    sf.preprocessing_data(n_top_genes=3000)
    
    sf.train(
        spatial_regularization_strength=0.1,
        z_dim=50,
        lr=1e-3,
        epochs=1000,
        max_patience=50,
        min_stop=100,
        random_seed=42,
        gpu=4,
        regularization_acceleration=True,
        edge_subset_sz=1000000,
        embedding_save_filepath=os.path.join(dir_output, "low_dim_data.csv"),    
    )
    
    sc.pp.neighbors(adata, n_neighbors=50)
    sc.tl.umap(adata)
    
    embedding = anndata.AnnData(sf.embedding)
    sc.pp.neighbors(embedding, n_neighbors=50, use_rep='X')
    res = search_resolution(embedding, n_clusters)
        
    sf.segmentation(domain_label_save_filepath=os.path.join(dir_output, "domain_labels.csv"),                   
                    n_neighbors=50,
                    resolution=res)

    pred = pd.read_csv(os.path.join(dir_output, "domain_labels.csv"), header=None)
    adata.obs['pred'] = pred.values
    adata.obs["pred"] = adata.obs["pred"].astype("category") 
    adata.obsm['SpaceFlow'] = sf.embedding
    

    print(f"================ End Processing {sample} ======================")
    