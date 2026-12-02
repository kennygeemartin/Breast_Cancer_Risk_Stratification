"""Fold-held-out reruns with training-only preprocessing and resumable fold artifacts."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['TF_ENABLE_ONEDNN_OPTS']='1'
import argparse, json, gc, time
import run_experiments as base
base.faulthandler.cancel_dump_traceback_later()
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2, joblib
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

OUT=ROOT/'results'/'cross_validation'; OUT.mkdir(exist_ok=True)
CONFIG=dict(seed=42,wdbc_repeats=3,outer_folds=5,development_validation_fraction=.2,max_epochs=50,batch_size=32,early_stopping_patience=8,reduce_lr_patience=4,threshold=.5,cnn_batchnorm_momentum=.9,cnn_training_augmentation='horizontal flip, rotation +/-10.8 degrees, zoom +/-8%; training only',cnn_class_weights='inverse training-fold frequency',cnn_learning_rate=.0001,lstm_learning_rate=.001,onednn=True)

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def set_seed(seed):
    tf.keras.backend.clear_session(); gc.collect(); tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed); tf.config.experimental.enable_op_determinism()

def fold_folder(dataset,repeat,fold):
    folder=OUT/dataset/f'repeat_{repeat+1}'/f'fold_{fold+1}'; folder.mkdir(parents=True,exist_ok=True)
    return folder

def save_manifest(folder,df,train,val,test):
    manifest=df[['id','y']].copy(); manifest['split']='unused'
    if 'group' in df: manifest['group']=df.group
    for name,idx in [('train',train),('validation',val),('test',test)]: manifest.loc[idx,'split']=name
    assert (manifest.split!='unused').all()
    if 'group' in manifest: assert manifest.groupby('group').split.nunique().max()==1
    manifest.to_csv(folder/'split_manifest.csv',index=False)

def record(folder,name,df,y,predictions,indices,extra=None):
    dest=folder/name; dest.mkdir(exist_ok=True)
    rows=[]
    for split,idx in indices.items():
        p=np.asarray(predictions[split],dtype=np.float64).ravel()
        assert len(p)==len(idx) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        table=pd.DataFrame(dict(id=df.iloc[idx].id.to_numpy(),y_true=y[idx],probability_malignant=p,y_pred=(p>=.5).astype(int)))
        table['group']=df.iloc[idx].group.to_numpy() if 'group' in df else table.id
        table.to_csv(dest/f'{split}_predictions.csv',index=False)
        rows.append(dict(split=split,n=len(idx),**base.metrics(y[idx],p)))
    pd.DataFrame(rows).to_csv(dest/'metrics_by_split.csv',index=False)
    dump(dest/'completed.json',extra or {})
    print(folder.parent.name,folder.name,name,rows[-1],flush=True)

def fit_neural(folder,name,df,x,y,idx,seed,kind):
    dest=folder/name; dest.mkdir(exist_ok=True)
    if (dest/'completed.json').exists(): return
    set_seed(seed)
    if kind=='lstm':
        model=tf.keras.Sequential([tf.keras.Input((10,3)),tf.keras.layers.LSTM(64,return_sequences=True),tf.keras.layers.Dropout(.3),tf.keras.layers.LSTM(32),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(16,activation='relu'),tf.keras.layers.Dense(1,activation='sigmoid')])
        learning_rate=.001; weights=None
    else:
        inp=tf.keras.Input((128,128,1)); z=tf.keras.layers.RandomFlip('horizontal',seed=seed)(inp)
        z=tf.keras.layers.RandomRotation(.03,fill_mode='reflect',seed=seed+1)(z)
        z=tf.keras.layers.RandomZoom(.08,fill_mode='reflect',seed=seed+2)(z)
        for n in [32,64,128,256]:
            z=tf.keras.layers.Conv2D(n,3,padding='same',activation='relu',name=f'conv_{n}')(z)
            z=tf.keras.layers.BatchNormalization(momentum=.9)(z); z=tf.keras.layers.MaxPooling2D(2)(z)
        z=tf.keras.layers.GlobalAveragePooling2D()(z); z=tf.keras.layers.Dense(128,activation='relu')(z); z=tf.keras.layers.Dropout(.4)(z); z=tf.keras.layers.Dense(64,activation='relu')(z); output=tf.keras.layers.Dense(1,activation='sigmoid')(z)
        model=tf.keras.Model(inp,output); learning_rate=.0001
        counts=np.bincount(y[idx['train']],minlength=2); weights={i:float(len(idx['train'])/(2*counts[i])) for i in range(2)}
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),loss='binary_crossentropy',metrics=['accuracy'])
    started=time.time()
    history=model.fit(x[idx['train']],y[idx['train']],validation_data=(x[idx['validation']],y[idx['validation']]),epochs=50,batch_size=32,callbacks=base.callbacks(dest),class_weight=weights,verbose=2)
    model.save(dest/'model.keras'); base.training_plot(history,dest)
    predictions={s:model.predict(x[i],batch_size=32,verbose=0).ravel() for s,i in idx.items()}
    record(folder,name,df,y,predictions,idx,dict(seed=seed,epochs=len(history.history['loss']),best_epoch=int(np.argmin(history.history['val_loss']))+1,seconds=time.time()-started,class_weights=weights,parameter_count=model.count_params()))
    del model; tf.keras.backend.clear_session(); gc.collect()

def wdbc():
    df=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str}); df['y']=(df.diagnosis=='M').astype(int)
    y=df.y.to_numpy(); raw=df[base.COLS].to_numpy()
    for repeat in range(3):
        seed=42+repeat
        outer=StratifiedKFold(5,shuffle=True,random_state=seed)
        for fold,(dev,test) in enumerate(outer.split(raw,y)):
            local_seed=seed*100+fold
            train,val=train_test_split(dev,test_size=.2,stratify=y[dev],random_state=local_seed)
            idx=dict(train=train,validation=val,test=test); folder=fold_folder('wdbc',repeat,fold); save_manifest(folder,df,train,val,test)
            scaler=StandardScaler().fit(raw[train]); scaled=scaler.transform(raw).astype('float32'); joblib.dump(scaler,folder/'scaler.joblib')
            models={'Logistic_Regression':LogisticRegression(max_iter=5000,random_state=local_seed),'Random_Forest':RandomForestClassifier(n_estimators=100,random_state=local_seed,n_jobs=1),'XGBoost':XGBClassifier(n_estimators=100,max_depth=6,learning_rate=.3,random_state=local_seed,n_jobs=4,eval_metric='logloss'),'MLP':MLPClassifier(hidden_layer_sizes=(100,),max_iter=2000,random_state=local_seed)}
            for name,model in models.items():
                dest=folder/name; dest.mkdir(exist_ok=True)
                if (dest/'completed.json').exists(): continue
                xx=raw if name in ['Random_Forest','XGBoost'] else scaled
                model.fit(xx[train],y[train]); joblib.dump(model,dest/'model.joblib')
                record(folder,name,df,y,{s:model.predict_proba(xx[i])[:,1] for s,i in idx.items()},idx,dict(seed=local_seed,parameters=model.get_params()))
            svm_dest=folder/'SVM'; calibrated_dest=folder/'SVM_Calibrated'
            if not (svm_dest/'completed.json').exists() or not (calibrated_dest/'completed.json').exists():
                # Entire inner pipeline refits scaling in each training-only tuning fold.
                inner=StratifiedKFold(3,shuffle=True,random_state=local_seed)
                search=GridSearchCV(make_pipeline(StandardScaler(),SVC(kernel='rbf',probability=True,random_state=local_seed)),{'svc__C':[.1,1,10,100],'svc__gamma':['scale',.01,.1]},scoring='neg_log_loss',cv=inner,n_jobs=1,refit=True)
                search.fit(raw[train],y[train]); pd.DataFrame(search.cv_results_).to_csv(folder/'svm_inner_search.csv',index=False)
                for name,model in [('SVM',search.best_estimator_),('SVM_Calibrated',CalibratedClassifierCV(make_pipeline(StandardScaler(),SVC(kernel='rbf',C=search.best_params_['svc__C'],gamma=search.best_params_['svc__gamma'],random_state=local_seed)),method='sigmoid',cv=inner,n_jobs=1,ensemble=True))]:
                    dest=folder/name; dest.mkdir(exist_ok=True)
                    if (dest/'completed.json').exists(): continue
                    if name=='SVM_Calibrated': model.fit(raw[train],y[train])
                    joblib.dump(model,dest/'model.joblib'); record(folder,name,df,y,{s:model.predict_proba(raw[i])[:,1] for s,i in idx.items()},idx,dict(seed=local_seed,inner_selected_parameters=search.best_params_))
            fit_neural(folder,'LSTM',df,base.lstm_input(scaled),y,idx,local_seed,'lstm')

def busi():
    df=pd.read_csv(ROOT/'results'/'busi'/'split_manifest.csv')
    # Keep the existing audited inclusion set and group identifiers; form new CV folds.
    images=[]
    for filename in df.id:
        image=cv2.imread(str(ROOT/'data'/'busi'/filename),cv2.IMREAD_GRAYSCALE)
        if image is None: raise ValueError(filename)
        images.append(cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA))
    x=np.array(images)[...,None].astype('float32')/255.; y=df.y.to_numpy(); groups=df.group.to_numpy()
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for fold,(dev,test) in enumerate(outer.split(x,y,groups)):
        seed=4200+fold
        inner=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
        train_local,val_local=next(inner.split(x[dev],y[dev],groups[dev])); train,val=dev[train_local],dev[val_local]
        folder=fold_folder('busi',0,fold); save_manifest(folder,df,train,val,test)
        fit_neural(folder,'CNN_augmented_balanced',df,x,y,dict(train=train,validation=val,test=test),seed,'cnn')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('branch',choices=['wdbc','busi']); args=parser.parse_args()
    dump(OUT/'configuration.json',CONFIG)
    globals()[args.branch]()
