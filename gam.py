#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 28 09:46:08 2021

@author: vpremier
"""
import os

from downscaling import scf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import xarray as xr
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, brier_score_loss, roc_curve,
                             roc_auc_score)
from pygam import (LogisticGAM, s, l)
import _pickle as pickle
import matplotlib.gridspec as gridspec
import gc
from copy import deepcopy
from memory_runtime import iter_parallel_results

from utils import *
from loading import *


def get_CP_sca(sca, sca_range_dic, CP_sca_dic):
    """Select the historical HR probability map for a basin-wide SCA value."""
    if sca_range_dic is None or CP_sca_dic is None:
        raise ValueError(
            "CP_sca requires both sca_range_dic and CP_sca_dic"
        )
    if not CP_sca_dic:
        raise ValueError("CP_sca_dic cannot be empty")

    cp_shape = np.shape(next(iter(CP_sca_dic.values())))
    cp_map = np.full(cp_shape, np.nan, dtype=float)

    for key, (sca_lower, sca_upper) in sca_range_dic.items():
        if key not in CP_sca_dic:
            raise KeyError(f"Missing CP_sca map for SCA range {key}")
        if sca_lower == 0:
            in_range = sca_lower <= sca <= sca_upper
        else:
            in_range = sca_lower < sca <= sca_upper
        if in_range:
            cp_map[:] = np.asarray(CP_sca_dic[key])
            break

    # These two basin-wide states have deterministic spatial maps.
    if sca == 0:
        cp_map[:] = 0
    elif sca == 100:
        cp_map[:] = 1

    return cp_map


def get_CP_sca_samples(sca, sample, sca_range_dic, CP_sca_dic):
    """Return CP_sca only at selected ``(row, column)`` coordinates."""
    if sca_range_dic is None or CP_sca_dic is None:
        raise ValueError(
            "CP_sca requires both sca_range_dic and CP_sca_dic"
        )
    if not CP_sca_dic:
        raise ValueError("CP_sca_dic cannot be empty")

    if sca == 0:
        return np.zeros(len(sample), dtype=float)
    if sca == 100:
        return np.ones(len(sample), dtype=float)

    for key, (sca_lower, sca_upper) in sca_range_dic.items():
        if key not in CP_sca_dic:
            raise KeyError(f"Missing CP_sca map for SCA range {key}")
        if sca_lower == 0:
            in_range = sca_lower <= sca <= sca_upper
        else:
            in_range = sca_lower < sca <= sca_upper
        if in_range:
            cp_map = np.asarray(CP_sca_dic[key])
            return cp_map[sample[:, 0], sample[:, 1]]

    return np.full(len(sample), np.nan, dtype=float)


def get_temporal_label_values(
    stack_hr,
    historical_dates,
    target_date,
    rows,
    columns,
    direction,
):
    """Find the nearest observed 0/100 label for selected pixels."""
    stack_hr = np.asarray(stack_hr)
    historical_dates = pd.DatetimeIndex(historical_dates)
    rows = np.asarray(rows)
    columns = np.asarray(columns)

    if stack_hr.ndim != 3:
        raise ValueError(
            "stack_hr must have dimensions (row, column, time)"
        )
    if len(historical_dates) != stack_hr.shape[2]:
        raise ValueError(
            "historical_dates must match the stack time dimension"
        )
    if rows.shape != columns.shape:
        raise ValueError("rows and columns must have the same shape")
    if direction not in ("before", "after"):
        raise ValueError("direction must be 'before' or 'after'")

    target_date = pd.Timestamp(target_date)
    if direction == "before":
        candidate_indices = np.flatnonzero(
            historical_dates < target_date
        )
        candidate_indices = candidate_indices[
            np.argsort(historical_dates.asi8[candidate_indices])[::-1]
        ]
    else:
        candidate_indices = np.flatnonzero(
            historical_dates > target_date
        )
        candidate_indices = candidate_indices[
            np.argsort(historical_dates.asi8[candidate_indices])
        ]

    values = np.full(rows.shape, np.nan, dtype=np.float32)
    unresolved = np.arange(rows.size)
    for time_index in candidate_indices:
        if unresolved.size == 0:
            break
        candidates = stack_hr[
            rows[unresolved], columns[unresolved], time_index
        ]
        valid = np.logical_or(candidates == 0, candidates == 100)
        values[unresolved[valid]] = candidates[valid]
        unresolved = unresolved[~valid]

    return values


def estimate_sca_from_scf(SCFMap, mask_LR):
    """Estimate basin SCA from a coarse SCF map, excluding masked cells."""
    valid_mask = np.logical_and.reduce(
        (SCFMap >= 0, SCFMap <= 100, ~mask_LR)
    )
    denominator = SCFMap.size - np.sum(mask_LR)
    if denominator == 0:
        return np.nan
    return np.sum(SCFMap[valid_mask]) / denominator



def create_training_set(csv_path, features, stack_HR_complete, df_HR_complete, 
                        scf_range_dic, CP_scf_dic, mask, indices, dem_path, 
                        folder_list=None, nsamples = 1000, pixel_ratio = 20, 
                        nv_thres = 40, codes = [205, 210, 254, 255], 
                        cloud_thres_train = 2, N_proc = -1,
                        CP_sca_dic=None, sca_range_dic=None):
    
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    
    # list of the possible features
    possible_features = ['SCA','elevation', 'slope','aspect','CP','CP_sca',
                         'label_before', 'label_after', 'ndsi_before',
                         'ndsi_after', 'ndvi_before','ndvi_after', 'tc',
                         'skyview', 'wind', 'forest', 'doy','N_S_aspect',
                         'E_W_aspect']
    
    # check if the input features are implemented in the script
    if not all(item in possible_features for item in features):  
        print('Some features are not implemented. Please, check:')
        print(*list(set(features) - set(possible_features)))
        raise ValueError
      
    
    # create a dictionary with the features
    feature_list = ['i','j','label']
    feature_list.extend(features)
    # dictionary with the training
    d = dict.fromkeys(feature_list)
    d = {k: [] for k in d}
    
    dic_features = load_GMfeatures(features, dem_path, indices)
    # load ndvi/ndsi for the complete time-series
    if any("ndvi" in f for f in feature_list):

        stack_ndvi = load_ND_stack(df_HR_complete, stack_HR_complete, indices, 'NDVI', 
                                   folder_list=folder_list, N_proc = N_proc,
                                   cloud_thres = cloud_thres_train, 
                                   cloud_flt = True)
    
        # convert to xarray to perform the linear regression
        data_ndvi = xr.DataArray(stack_ndvi, dims=('x', 'y','time'),
                       coords={'time': df_HR_complete.index})
        del stack_ndvi
        ndvi_before = data_ndvi.ffill(dim='time')
        ndvi_after = data_ndvi.bfill(dim='time')
        del data_ndvi
    
    if any("ndsi" in f for f in feature_list):

        stack_ndsi = load_ND_stack(df_HR_complete, stack_HR_complete, indices, 'NDSI', 
                                   folder_list=folder_list, N_proc = N_proc, 
                                   cloud_thres = cloud_thres_train, 
                                   cloud_flt = True)
    
        data_ndsi = xr.DataArray(stack_ndsi, dims=('x', 'y','time'),
                           coords={'time': df_HR_complete.index})
        del stack_ndsi
        ndsi_before = data_ndsi.ffill(dim='time')
        ndsi_after = data_ndsi.bfill(dim='time')
        del data_ndsi
        
    #create the dataframe
    #select random pixels
    try:
        xy = np.mgrid[:np.shape(stack_HR_complete)[0],
                      :np.shape(stack_HR_complete)[1]].reshape(2, -1).T    
        masked_xy = np.array(np.where(mask[j0:jend+1,i0:iend+1])).T
        
        #remove indices which are masked out
        dims = np.maximum(xy.max(0),masked_xy.max(0))+1
        xy_fltd = xy[~np.in1d(np.ravel_multi_index(xy.T,dims),
                              np.ravel_multi_index(masked_xy.T,dims))]
    except:
        #no pixels to maks
        xy_fltd = xy


    for i,date in enumerate(df_HR_complete.index): 
        print ('')
        print ('Elaborating date: ' + str(date))
        
        if df_HR_complete['cloud_perc_HR'][date]>cloud_thres_train:
            continue
        if i == 0 or i == len(df_HR_complete)-1:
            continue
        
        sample = xy_fltd.take(np.random.choice(xy_fltd.shape[0], nsamples, 
                                               replace=False), axis=0)
        
        d['i'].extend(sample[:,0])
        d['j'].extend(sample[:,1])
        d['label'].extend(stack_HR_complete[sample[:,0],sample[:,1],i])
        
        if 'SCA' in feature_list:
            d['SCA'].extend([df_HR_complete['sca_HR'][date]]*nsamples)
        
        for f in features:
            if dic_features[f] is None:
                continue
            
            d[f].extend(dic_features[f][sample[:,0],sample[:,1]])
            
            
        if any("ndsi" in f for f in feature_list):
            d['ndsi_before'].extend(np.array(ndsi_before[:,:,i-1])[sample[:,0],sample[:,1]])
            d['ndsi_after'].extend(np.array(ndsi_after[:,:,i+1])[sample[:,0],sample[:,1]])
        
        if any("ndvi" in f for f in feature_list):
            d['ndvi_before'].extend(np.array(ndvi_before[:,:,i-1])[sample[:,0],sample[:,1]])
            d['ndvi_after'].extend(np.array(ndvi_after[:,:,i+1])[sample[:,0],sample[:,1]])
            
        if 'doy' in feature_list:
            d['doy'].extend([date.timetuple().tm_yday]*nsamples)
            
        if 'CP' in feature_list:
            SCFMap = scf(
                stack_HR_complete[:, :, i], pixel_ratio=pixel_ratio,
                codes=codes, nv_thres=nv_thres
            )
            cp_map = get_CP(
                SCFMap, scf_range_dic, CP_scf_dic,
                pixel_ratio=pixel_ratio
            )
            d['CP'].extend(cp_map[sample[:, 0], sample[:, 1]])
            del SCFMap, cp_map

        if 'CP_sca' in feature_list:
            d['CP_sca'].extend(
                get_CP_sca_samples(
                    df_HR_complete.iloc[i]['sca_HR'], sample,
                    sca_range_dic, CP_sca_dic
                )
            )

        if 'label_before' in feature_list:
            d['label_before'].extend(
                get_temporal_label_values(
                    stack_HR_complete, df_HR_complete.index, date,
                    sample[:, 0], sample[:, 1], "before"
                )
            )

        if 'label_after' in feature_list:
            d['label_after'].extend(
                get_temporal_label_values(
                    stack_HR_complete, df_HR_complete.index, date,
                    sample[:, 0], sample[:, 1], "after"
                )
            )
    
    
    df = pd.DataFrame(d)
    for c in codes:
        df.label = df.label.replace(c, np.nan)
    df = df.dropna(how='any')
    df.to_csv(csv_path, index=False)
    
    if any("ndvi" in f for f in feature_list):
        del ndvi_before
        del ndvi_after
        
    if any("ndsi" in f for f in feature_list):
        del ndsi_before
        del ndsi_after
        
    #clear memory
    gc.collect()
    
    return df




def train_gam(csv_path, pickle_path, features, terms, stack_HR_complete, df_HR_complete,
              scf_range_dic, CP_scf_dic, mask, indices, dem_path, folder_list=None,
              nsamples = 1000, pixel_ratio = 20, nv_thres = 40, codes = [205, 210, 254, 255],
              nclusters=5, lam_par={'lam_min':1e-2, 'lam_max': 1e4, 'n':100}, 
              cloud_thres_train = 2, N_proc = -1, ow=False,
              CP_sca_dic=None, sca_range_dic=None):

    training_rebuilt = False
    if os.path.exists(csv_path) and not ow:
        # read dataframe with training samples from the saved csv file
        df_train = pd.read_csv(csv_path)
        cached_features = [
            column for column in df_train.columns
            if column not in ('i', 'j', 'label', 'cluster')
        ]
        if cached_features != features:
            training_rebuilt = True
            df_train = create_training_set(
                csv_path, features, stack_HR_complete, df_HR_complete,
                scf_range_dic, CP_scf_dic, mask, indices, dem_path,
                folder_list=folder_list, nsamples=nsamples,
                pixel_ratio=pixel_ratio, nv_thres=nv_thres, codes=codes,
                cloud_thres_train=cloud_thres_train, N_proc=N_proc,
                CP_sca_dic=CP_sca_dic, sca_range_dic=sca_range_dic,
            )
    else:
        #create the training set
        training_rebuilt = True
        df_train = create_training_set(csv_path, features, stack_HR_complete, 
                        df_HR_complete, scf_range_dic, CP_scf_dic, mask, indices, dem_path, 
                        folder_list=folder_list, nsamples=nsamples, pixel_ratio=pixel_ratio, 
                        nv_thres = nv_thres, codes = codes,
                        cloud_thres_train = cloud_thres_train, N_proc = N_proc,
                        CP_sca_dic=CP_sca_dic, sca_range_dic=sca_range_dic)
    
    nFeature = len(features)
    
    #cluster on the position i,j
    X_xy = np.squeeze([df_train['i'],df_train['j']]).transpose()
    # define the model
    kmeans = KMeans(n_clusters=nclusters, random_state=0).fit(X_xy)
    # assign a cluster to each example
    yhat = kmeans.predict(X_xy)
    # retrieve unique clusters
    clusters_classes = np.unique(yhat)
    df_train['cluster'] = yhat
    
#    plt.figure()
#    for c in clusters_classes:
#        X_xy_flt = X_xy[yhat==c]
#        plt.scatter(X_xy_flt[:,0] , X_xy_flt[:,1])

    if not os.path.exists(pickle_path) or ow or training_rebuilt:
        
        #set parameters to calibrate
        lams= np.random.uniform(lam_par['lam_min'], lam_par['lam_max'],
                                (lam_par['n'], nFeature))
    
        df_out = pd.DataFrame(columns =['cluster','terms','OA', 'Brier', 'AUC'])
    
        for c in clusters_classes:
            y_test = np.array(df_train[df_train['cluster'] == c]['label'])/100
            y_train = np.array(df_train[df_train['cluster'] != c]['label'])/100
            
            X_test = np.array(df_train[df_train['cluster'] == c][features])
            X_train = np.array(df_train[df_train['cluster'] != c][features])
    
            gam = LogisticGAM(terms).gridsearch(X_train, y_train, lam=lams)
            
            # fit the test set and compute some metrics
            probs = gam.predict_proba(X_test)
            label = gam.predict(X_test) #true false
            
            #OA
            OA_gam = accuracy_score(y_test.astype(int), label*1)
            #Brier
            try:
                brier = brier_score_loss(label*1, probs)
            except:
                brier = None
                    
            #ROC curve 
            try: 
                fpr, tpr, _ = roc_curve(y_test*1,  probs)
                auc = roc_auc_score(y_test*1, probs)
            except:
                auc = None
                                  
            df_out.loc[len(df_out)] = [c,gam.terms.info,OA_gam,brier,auc]
      
        # save terms that result in higher OA
        d_spline = df_out[df_out['OA']==df_out['OA'].max()]
        with open(pickle_path, 'wb') as file:
                pickle.dump(d_spline, file)
        
    else:

        # read terms from the pickle       
        d_spline = pickle.load(open(pickle_path, 'rb'))                
        
    data_spline = d_spline['terms'].values[0]
    c = d_spline['cluster'].values[0]
    
    y_test = np.array(df_train[df_train['cluster'] == c]['label'])/100
    y_train = np.array(df_train[df_train['cluster'] != c]['label'])/100
    
    X_test = np.array(df_train[df_train['cluster'] == c][features])
    X_train = np.array(df_train[df_train['cluster'] != c][features])
    
    fitted_terms = deepcopy(terms)
    for i in range(nFeature):
        fitted_terms[i].lam = data_spline['terms'][i]['lam']
    gam = LogisticGAM(terms=fitted_terms).fit(X_train, y_train)
                      
 
    # plotting
    plt.rcParams.update({'font.size':22})
    plot_columns = min(4, nFeature)
    plot_rows = int(np.ceil(nFeature / plot_columns))
    fig = plt.figure(figsize=(7.5 * plot_columns, 5 * plot_rows))
    gs1 = gridspec.GridSpec(plot_rows, plot_columns)
    gs1.update(wspace=0.2, hspace=0.3)
        
    titles = {'SCA':'SCA [%]','elevation': 'Elevation [m]','slope':'Slope [$^o$]',
              'N_S_aspect':'Northness [-]','E_W_aspect':'Eastness [-]', 
              'ndsi_before':'NDSI before [-]', 'ndsi_after':'NDSI after [-]',
              'CP':'$P(\omega_{s}|SCF)$ [-]',
              'CP_sca':'$P(\omega_{s}|SCA)$ [-]',
              'label_before':'Previous observed snow class [-]',
              'label_after':'Next observed snow class [-]',
              'aspect':'Aspect [$^o$]'}

    for i, f in enumerate(features):
        ax = plt.subplot(gs1[i])
        XX = gam.generate_X_grid(term=i)
        pdep, confi = gam.partial_dependence(term=i, width=.95)
    
        ax.plot(XX[:, i], pdep)
        ax.plot(XX[:, i], confi, c='r', ls='--')
        ax.set_xlabel(titles[f])
        ax.set_ylim(-10,10)
        ax.set_yticks([])
        ax.set_yticks([0,5])
        ax.set_yticklabels([0,5])
            
        if i % plot_columns == 0:
            ax.set_ylabel('logit(P($\omega_s$)) [-]')
        if f=='N_S_aspect':
            ax.set_xticks([])
            ax.set_xticks([-1,1])
            ax.set_xticklabels(['S','N'])
        if f=='E_W_aspect':
            ax.set_xticks([])
            ax.set_xticks([-1,1])
            ax.set_xticklabels(['W','E'])
        
        if f == 'ndsi_before' or f=='ndsi_after':
            ax.set_xlim(-1,1)
            
        if i % plot_columns != 0:
            ax.yaxis.set_ticklabels([])
            
    plt.gcf().subplots_adjust(bottom=0.1)
    fig.savefig(os.path.dirname(pickle_path) + os.sep + 'partial_dependence.png')

    return gam
  
    



def predict_in_batches(model, feature_values, features, count, batch_size=25000):
    """Bound the feature and spline matrices while preserving pixel order."""
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("gam_prediction_batch_size must be a positive integer")
    labels = np.empty(count, dtype=bool)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        columns = [
            np.full(stop - start, feature_values[name])
            if np.ndim(feature_values[name]) == 0
            else feature_values[name][start:stop]
            for name in features
        ]
        labels[start:stop] = model.predict(np.column_stack(columns))
    return labels


def run_gam(csv_path, pickle_path, features, terms, df, df_HR_complete,
            stack_SCF, stack_HR, stack_HR_complete, scf_range_dic, CP_scf_dic, 
            mask, indices, dem_path, folder_list=None,
            nsamples = 1000, pixel_ratio = 20, nv_thres = 40, codes = [205, 210, 254, 255],
            nclusters=5, lam_par={'lam_min':1e-2, 'lam_max': 1e4, 'n':100}, 
            cloud_thres_train = 2, N_proc = -1, ow=False,
            CP_sca_dic=None, sca_range_dic=None, prediction_batch_size=25000,
            mask_nv_thres=None):
    
    if not isinstance(prediction_batch_size, (int, np.integer)) or prediction_batch_size <= 0:
        raise ValueError("gam_prediction_batch_size must be a positive integer")
    print(f"GAM prediction: {N_proc} workers, {prediction_batch_size} pixels per batch",
          flush=True)
    # get the indices of valid pixels
    i0, iend, j0, jend = indices
    
    # load gam model
    gam = train_gam(csv_path, pickle_path, features, terms, stack_HR_complete, 
                    df_HR_complete, scf_range_dic, CP_scf_dic, mask, indices, dem_path, 
                    folder_list=folder_list, nsamples = nsamples, 
                    pixel_ratio = pixel_ratio, nv_thres = nv_thres, 
                    codes = codes, nclusters=nclusters, lam_par= lam_par, 
                    cloud_thres_train = cloud_thres_train, N_proc = N_proc, 
                    ow=ow, CP_sca_dic=CP_sca_dic,
                    sca_range_dic=sca_range_dic)
    
    
    mask_LR = get_LR_mask(
        mask[j0:jend+1, i0:iend+1], pixel_ratio=pixel_ratio,
        nv_thres=nv_thres if mask_nv_thres is None else mask_nv_thres,
    )
    use_basin_sca = 'SCA' in features or 'CP_sca' in features
    if use_basin_sca:
        basin_sca = [
            estimate_sca_from_scf(stack_SCF[:, :, i], mask_LR) for i in range(len(df))
        ]
    dic_features = load_GMfeatures(features, dem_path, indices)
    
    
    
    # consider the complete dataset but limted at 5 months before
    # and after the analysed period
    begin = df.index[0].normalize() - pd.Timedelta(days=150)
    end = df.index[-1].normalize() + pd.Timedelta(days=150)
    # df_tmp = df_HR_complete[begin:end]
    df_tmp = df_HR_complete.loc[(df_HR_complete.index >= begin) & (df_HR_complete.index <= end)]
    
    i_begin = df_HR_complete.index.get_loc(df_tmp.index[0])
    i_end = df_HR_complete.index.get_loc(df_tmp.index[-1])
    
    stack_tmp = stack_HR_complete[:,:,i_begin:i_end+1]
        
    # load ndvi and ndsi if they are selected as features
    if any("ndvi" in f for f in features):     
        stack_ndvi = load_ND_stack(df_tmp, stack_tmp, indices, 'NDVI',
                                   folder_list=folder_list, N_proc=N_proc)

        # convert to xarray to perform the linear regression
        # first load the complete dataset
        data_ndvi = xr.DataArray(stack_ndvi,
                           dims=('x', 'y','time'),
                           coords={'time': df_tmp.index})
        del stack_ndvi
        ndvi_before_complete = data_ndvi.ffill(dim='time')
        ndvi_after_complete = data_ndvi.bfill(dim='time')
        del data_ndvi
        
        #keep only the period of interest
        ndvi_before = ndvi_before_complete.reindex({"time": df.index})
        ndvi_before = ndvi_before.ffill(dim='time')
        del ndvi_before_complete
        
        ndvi_after = ndvi_after_complete.reindex({"time": df.index})
        ndvi_after = ndvi_after.bfill(dim='time')
        del ndvi_after_complete
        
    if any("ndsi" in f for f in features):
        stack_ndsi = load_ND_stack(df_tmp, stack_tmp, indices, 'NDSI',
                                   folder_list=folder_list, N_proc=N_proc)
        
        # convert to xarray to perform the linear regression
        data_ndsi = xr.DataArray(stack_ndsi,
                           dims=('x', 'y','time'),
                           coords={'time': df_tmp.index})
        del stack_ndsi
        ndsi_before_complete = data_ndsi.ffill(dim='time')
        ndsi_after_complete = data_ndsi.bfill(dim='time')
        del data_ndsi

        #keep only the period of interest
        ndsi_before = ndsi_before_complete.reindex({"time": df.index})
        ndsi_before = ndsi_before.ffill(dim='time')
        try:
            ndsi_before[:,:,0] = ndsi_before_complete.sel(
                time=df_tmp.truncate(after=df.index[0].normalize()).index[-1]
            )
        except:
            ndsi_before[:,:,0] = ndsi_before_complete.sel(time=df_tmp.index[0])
        
        del ndsi_before_complete
        
        ndsi_after = ndsi_after_complete.reindex({"time": df.index})
        ndsi_after = ndsi_after.bfill(dim='time')
        ndsi_after[:,:,-1] = ndsi_after_complete.sel(
            time=df_tmp.truncate(before=df.index[-1].normalize()).index[0]
        )
        
        del ndsi_after_complete

    def load_date(i):
        test_dic = dict.fromkeys(features)
        date = df.index[i]
        print ('\nElaborating date: ' + str(date.date()))

        snowMap = stack_HR[:,:,i].copy()
        SCFMap = stack_SCF[:,:,i].copy()
        
        if any("ndsi" in f for f in features):
            ndsi_mask_bef = ~np.isnan(np.array(ndsi_before[:,:,i]))
            ndsi_mask_aft = ~np.isnan(np.array(ndsi_after[:,:,i]))
            mask_rec = np.logical_and.reduce((snowMap == 205, ndsi_mask_bef,ndsi_mask_aft))
        else:
            mask_rec = snowMap == 205

        temporal_label_values = {}
        temporal_features = [
            feature for feature in ('label_before', 'label_after')
            if feature in features
        ]
        if temporal_features and np.any(mask_rec):
            rows, columns = np.where(mask_rec)
            temporal_valid = np.ones(rows.size, dtype=bool)
            for feature in temporal_features:
                direction = feature.removeprefix('label_')
                values = get_temporal_label_values(
                    stack_tmp, df_tmp.index, date, rows, columns, direction
                )
                temporal_label_values[feature] = values
                temporal_valid &= np.isfinite(values)

            valid_temporal_mask = np.zeros(mask_rec.shape, dtype=bool)
            valid_temporal_mask[
                rows[temporal_valid], columns[temporal_valid]
            ] = True
            mask_rec &= valid_temporal_mask
            for feature in temporal_features:
                temporal_label_values[feature] = \
                    temporal_label_values[feature][temporal_valid]
        
  
        
        if np.sum(mask_rec).item(0) != 0:
            # if there are pixels to reconstruct, start the GAM
            
            # first, load the geomorphological static features
            for f in features:
                if dic_features[f] is None:
                    continue
                test_dic[f] = dic_features[f][mask_rec].flatten()
    
            # then load the features that are time-dependent
            if 'CP' in features:
                
                # get CP for current date
                cpMap = get_CP(SCFMap, scf_range_dic, CP_scf_dic, pixel_ratio=pixel_ratio)
                # if CP was not determined, replace with 0.5
                cpMap[np.logical_and(np.isnan(cpMap), ~mask[j0:jend+1,i0:iend+1])] = 0.5
                test_dic['CP']= cpMap[mask_rec].flatten()
                cpMap = None
    
            if any("ndvi" in f for f in features):
                test_dic['ndvi_before'] = np.array(ndvi_before[:,:,i])[mask_rec].flatten()
                test_dic['ndvi_after'] = np.array(ndvi_after[:,:,i])[mask_rec].flatten()
                
            if any("ndsi" in f for f in features):
                test_dic['ndsi_before'] = np.array(ndsi_before[:,:,i])[mask_rec].flatten()
                test_dic['ndsi_after'] = np.array(ndsi_after[:,:,i])[mask_rec].flatten()

            for feature, values in temporal_label_values.items():
                test_dic[feature] = values
                
            if use_basin_sca:
                sca = basin_sca[i]

            if 'SCA' in features:
                test_dic['SCA'] = sca

            if 'CP_sca' in features:
                cp_sca_map = get_CP_sca(
                    sca, sca_range_dic, CP_sca_dic
                )
                cp_sca_map[
                    np.logical_and(
                        np.isnan(cp_sca_map),
                        ~mask[j0:jend+1, i0:iend+1],
                    )
                ] = 0.5
                test_dic['CP_sca'] = cp_sca_map[mask_rec].flatten()
            
                
            label = predict_in_batches(
                gam, test_dic, features, int(np.count_nonzero(mask_rec)),
                batch_size=prediction_batch_size,
            )
            snowMap[mask_rec] = label*100
        
        snowMap[mask[j0:jend+1,i0:iend+1]] = 255
            
        SCFMap = scf(snowMap, pixel_ratio=pixel_ratio, codes=codes, nv_thres=nv_thres)
        
        valid_HR = np.shape(snowMap)[0]*np.shape(snowMap)[1]-(np.sum(snowMap>100))
        cloud_perc = np.sum(snowMap==205)*100/((np.shape(snowMap)[0]*np.shape(snowMap)[1])-\
                        np.sum(mask[j0:jend+1,i0:iend+1]))                
        sca = np.sum(snowMap==100)*100/((np.shape(snowMap)[0]*np.shape(snowMap)[1]) - \
                        np.sum(mask[j0:jend+1,i0:iend+1]))
        cloud_perc_LR = np.sum(SCFMap==205)*100/((np.shape(SCFMap)[0]*np.shape(SCFMap)[1]) -\
                            np.sum(mask_LR)) 
        valid_mask = np.logical_and.reduce((~mask_LR, SCFMap>=0, SCFMap <=100))
        sca_LR = (np.sum(SCFMap[valid_mask]))/((np.shape(SCFMap)[0]*np.shape(SCFMap)[1]) -\
                            np.sum(mask_LR)) 
      
            
        return (snowMap, SCFMap, cloud_perc, sca, valid_HR, cloud_perc_LR, sca_LR)
    
    output_hr = None
    output_scf = None
    statistics = [None] * len(df)
    for i, result in iter_parallel_results(
        (delayed(load_date)(i) for i in range(len(df))), N_proc
    ):
        snow_map, scf_map, *stats = result
        if output_hr is None:
            output_hr = np.moveaxis(np.empty(
                (len(df), *snow_map.shape), dtype=snow_map.dtype
            ), 0, -1)
            output_scf = np.moveaxis(np.empty(
                (len(df), *scf_map.shape), dtype=scf_map.dtype
            ), 0, -1)
        output_hr[:, :, i] = snow_map
        output_scf[:, :, i] = scf_map
        statistics[i] = stats
    cloud_perc, sca, valid_HR, cloud_perc_LR, sca_LR = zip(*statistics)
    
    
  
    df['valid HR final'] = np.array(valid_HR)
    df['SCA final'] = np.array(sca)
    df['Cloud final'] = np.array(cloud_perc)
    df['SCA LR final'] = np.array(sca_LR)
    df['Cloud LR final'] = np.array(cloud_perc_LR)
    if use_basin_sca:
        df['SCA_for_CP_sca'] = basin_sca
    
    
    #clear memory
    gc.collect()
    
    return output_hr, output_scf, df
