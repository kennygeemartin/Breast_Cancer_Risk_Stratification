"""Validation-selected improvements; retain original split and baseline artifacts."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['KERAS_HOME']=str(ROOT/'.runtime'/'keras')
import argparse, json, hashlib
import run_experiments as base
base.faulthandler.cancel_dump_traceback_later()
import numpy as np
import pandas as pd
import cv2, joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
IMP=ROOT/'results'/'improvement'
IMP.mkdir(exist_ok=True)
base.OUT=IMP

def write(path,obj): path.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')

def wdbc():
    df=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str})
    split=pd.read_csv(ROOT/'results'/'wdbc'/'split_manifest.csv',dtype={'id':str}).set_index('id').loc[df.id]
    y=(df.diagnosis=='M').astype(int).to_numpy(); x=df[base.COLS].to_numpy()
    train=np.flatnonzero(split.split=='train'); val=np.flatnonzero(split.split=='validation'); test=np.flatnonzero(split.split=='test')
    scaler=StandardScaler().fit(x[train]); x=scaler.transform(x)
    folder=IMP/'wdbc'/'SVM_validation_selected'; folder.mkdir(parents=True,exist_ok=True)
    candidates=[]; models=[]
    for c in [.1,1,10,100]:
        for gamma in ['scale',.01,.1]:
            model=SVC(C=c,gamma=gamma,kernel='rbf',probability=True,random_state=42)
            model.fit(x[train],y[train]); p=model.predict_proba(x[val])[:,1]
            candidates.append(dict(C=c,gamma=gamma,val_log_loss=log_loss(y[val],p),val_auc=roc_auc_score(y[val],p),val_accuracy=accuracy_score(y[val],p>=.5)))
            models.append(model)
    pd.DataFrame(candidates).to_csv(folder/'validation_search.csv',index=False)
    chosen=min(range(len(candidates)),key=lambda i:candidates[i]['val_log_loss'])
    model=models[chosen]; joblib.dump(model,folder/'model.joblib'); joblib.dump(scaler,folder/'scaler.joblib')
    write(folder/'selection.json',dict(rule='minimum validation log loss; no test selection',selected=candidates[chosen]))
    base.evaluate('wdbc',folder.name,y[test],model.predict_proba(x[test])[:,1],df.id.to_numpy()[test])

def load_busi():
    df=pd.read_csv(ROOT/'results'/'busi'/'split_manifest.csv')
    images=[]
    for filename in df.id:
        image=cv2.imread(str(ROOT/'data'/'busi'/filename),cv2.IMREAD_GRAYSCALE)
        if image is None: raise ValueError(filename)
        images.append(cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA))
    x=np.array(images)[...,None].astype('float32')/255.
    return df,x,{s:np.flatnonzero(df.split==s) for s in ['train','validation','test']}

def transfer():
    base.seed(); df,x,idx=load_busi(); y=df.y.to_numpy()
    folder=IMP/'busi'/'MobileNetV2_frozen'; folder.mkdir(parents=True,exist_ok=True)
    backbone=tf.keras.applications.MobileNetV2(input_shape=(128,128,3),include_top=False,weights='imagenet',pooling='avg')
    backbone.trainable=False
    # Only train/validation features are computed during model selection.
    features={}
    for split in ['train','validation']:
        rgb=np.repeat(x[idx[split]],3,axis=-1)*255.
        rgb=tf.keras.applications.mobilenet_v2.preprocess_input(rgb)
        features[split]=backbone.predict(rgb,batch_size=32,verbose=0)
    scaler=StandardScaler().fit(features['train'])
    train=scaler.transform(features['train']); val=scaler.transform(features['validation'])
    rows=[]; models=[]
    for c in [.001,.01,.1,1,10]:
        for weight in [None,'balanced']:
            model=LogisticRegression(C=c,class_weight=weight,max_iter=3000,random_state=42)
            model.fit(train,y[idx['train']]); p=model.predict_proba(val)[:,1]
            rows.append(dict(C=c,class_weight=weight,val_log_loss=log_loss(y[idx['validation']],p),val_auc=roc_auc_score(y[idx['validation']],p),val_accuracy=accuracy_score(y[idx['validation']],p>=.5)))
            models.append(model)
    chosen=min(range(len(rows)),key=lambda i:rows[i]['val_log_loss'])
    pd.DataFrame(rows).to_csv(folder/'validation_search.csv',index=False)
    model=models[chosen]; joblib.dump(model,folder/'head.joblib'); joblib.dump(scaler,folder/'feature_scaler.joblib'); backbone.save(folder/'backbone.keras')
    sigmoid=tf.keras.layers.Dense(1,activation='sigmoid',name='malignant_probability')
    classifier=tf.keras.Model(backbone.inputs,sigmoid(backbone.output))
    coefficient=(model.coef_[0]/scaler.scale_).astype('float32')
    intercept=(model.intercept_[0]-np.sum(model.coef_[0]*scaler.mean_/scaler.scale_)).astype('float32')
    sigmoid.set_weights([coefficient[:,None],np.array([intercept],dtype='float32')])
    classifier.save(folder/'classifier.keras')
    p=model.predict_proba(val)[:,1]
    pd.DataFrame(dict(id=df.iloc[idx['validation']].id,y_true=y[idx['validation']],probability=p)).to_csv(folder/'validation_predictions.csv',index=False)
    write(folder/'selection.json',dict(rule='minimum validation log loss',selected=rows[chosen],external_pretraining='ImageNet; official Keras MobileNetV2 weights',features=1280,preprocessing='original grayscale replicated to RGB; resized 128x128; MobileNetV2 preprocessing [-1,1]',training='Frozen CNN with L2-regularized logistic sigmoid head; no test feature extraction before selection'))
    print('TRANSFER VALIDATION',rows[chosen],flush=True)

def scratch():
    base.seed(); df,x,idx=load_busi(); y=df.y.to_numpy()
    folder=IMP/'busi'/'CNN_BN090'; folder.mkdir(parents=True,exist_ok=True)
    inp=tf.keras.Input((128,128,1)); z=inp
    for n in [32,64,128,256]:
        z=tf.keras.layers.Conv2D(n,3,padding='same',activation='relu',name=f'conv_{n}')(z)
        z=tf.keras.layers.BatchNormalization(momentum=.9)(z); z=tf.keras.layers.MaxPooling2D(2)(z)
    z=tf.keras.layers.GlobalAveragePooling2D()(z); z=tf.keras.layers.Dense(128,activation='relu')(z); z=tf.keras.layers.Dropout(.4)(z); z=tf.keras.layers.Dense(64,activation='relu')(z); p=tf.keras.layers.Dense(1,activation='sigmoid')(z)
    model=tf.keras.Model(inp,p); model.compile(optimizer=tf.keras.optimizers.Adam(.0001),loss='binary_crossentropy',metrics=['accuracy'])
    history=model.fit(x[idx['train']],y[idx['train']],validation_data=(x[idx['validation']],y[idx['validation']]),epochs=50,batch_size=32,callbacks=base.callbacks(folder),verbose=2)
    model.save(folder/'model.keras'); base.training_plot(history,folder)
    p=model.predict(x[idx['validation']],verbose=0).ravel()
    pd.DataFrame(dict(id=df.iloc[idx['validation']].id,y_true=y[idx['validation']],probability=p)).to_csv(folder/'validation_predictions.csv',index=False)
    selection=dict(change='Only BatchNorm momentum .99 -> .90; all other architecture/training settings unchanged',val_log_loss=log_loss(y[idx['validation']],p),val_auc=roc_auc_score(y[idx['validation']],p),val_accuracy=accuracy_score(y[idx['validation']],p>=.5),epochs=len(history.history['loss']))
    write(folder/'selection.json',selection); print('SCRATCH VALIDATION',selection,flush=True)

def finalize():
    folders=[IMP/'busi'/name for name in ['CNN_BN090','MobileNetV2_frozen']]
    selections=[json.loads((folder/'selection.json').read_text()) for folder in folders]
    losses=[s['val_log_loss'] if 'val_log_loss' in s else s['selected']['val_log_loss'] for s in selections]
    chosen=int(np.argmin(losses)); folder=folders[chosen]
    write(IMP/'busi'/'selected_model.json',dict(rule='minimum validation log loss across two prespecified candidate families',candidates=[dict(model=f.name,val_log_loss=l) for f,l in zip(folders,losses)],selected=folder.name,threshold=.5,test_reuse='Original test set previously inspected for baseline; improved test results are exploratory, not a fresh independent confirmation.'))
    df,x,idx=load_busi(); test=idx['test']; y=df.y.to_numpy()
    if chosen==0:
        model=tf.keras.models.load_model(folder/'model.keras'); p=model.predict(x[test],verbose=0).ravel()
        classifier=model; conv_name='conv_256'; explanation_inputs=x[test]
    else:
        backbone=tf.keras.models.load_model(folder/'backbone.keras'); scaler=joblib.load(folder/'feature_scaler.joblib'); model=joblib.load(folder/'head.joblib')
        rgb=tf.keras.applications.mobilenet_v2.preprocess_input(np.repeat(x[test],3,axis=-1)*255.)
        f=backbone.predict(rgb,batch_size=32,verbose=0); p=model.predict_proba(scaler.transform(f))[:,1]
        sigmoid=tf.keras.layers.Dense(1,activation='sigmoid',name='malignant_probability')
        classifier=tf.keras.Model(backbone.inputs,sigmoid(backbone.output))
        coefficient=(model.coef_[0]/scaler.scale_).astype('float32')
        intercept=np.float32(model.intercept_[0]-np.sum(model.coef_[0]*scaler.mean_/scaler.scale_))
        sigmoid.set_weights([coefficient[:,None],np.array([intercept],dtype='float32')])
        classifier.save(folder/'classifier.keras')
        equivalent=classifier.predict(rgb,batch_size=32,verbose=0).ravel()
        assert np.allclose(equivalent,p,atol=2e-5)
        conv_name='Conv_1'; explanation_inputs=rgb
    base.evaluate('busi',folder.name,y[test],p,df.id.to_numpy()[test],df.group.to_numpy()[test])
    grad=tf.keras.Model(classifier.inputs,[classifier.get_layer(conv_name).output,classifier.output])
    picks=[]
    for actual,predicted in [(0,0),(0,1),(1,0),(1,1)]:
        matches=np.flatnonzero((y[test]==actual)&((p>=.5)==bool(predicted)))
        if len(matches): picks.append(int(matches[0]))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(picks),2,figsize=(8,3.5*len(picks)),squeeze=False); maps=[]; selected=[]
    for row,k in enumerate(picks):
        sample=explanation_inputs[k:k+1]
        with tf.GradientTape() as tape:
            conv,prob=grad([sample],training=False); score=prob[:,0]
        gradients=tape.gradient(score,conv); weights=tf.reduce_mean(gradients,axis=(0,1,2))
        heat=tf.nn.relu(tf.reduce_sum(conv[0]*weights,axis=-1)).numpy(); maximum=float(heat.max())
        if maximum>0: heat/=maximum
        heat=cv2.resize(heat,(128,128)); maps.append(heat)
        for ax in axes[row]: ax.imshow(x[test[k],:,:,0],cmap='gray'); ax.axis('off')
        if maximum>0: axes[row,1].imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1)
        axes[row,0].set_title(f'True={y[test[k]]}; p(M)={p[k]:.3f}')
        axes[row,1].set_title('Malignant Grad-CAM' if maximum>0 else 'No positive Grad-CAM activation')
        selected.append(dict(id=df.iloc[test[k]].id,y=int(y[test[k]]),probability=float(p[k]),positive_activation_max=maximum))
    fig.tight_layout(); fig.savefig(folder/'gradcam_examples.png',dpi=180); plt.close(fig)
    np.savez(folder/'gradcam_maps.npz',heatmaps=np.array(maps),ids=np.array([s['id'] for s in selected])); write(folder/'gradcam_selection.json',selected)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('branch',choices=['wdbc','transfer','scratch','finalize']); args=parser.parse_args()
    base.seed()
    globals()[args.branch]()
