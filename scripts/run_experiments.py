"""Separate WDBC and BUSI experiments. Run from the workspace root."""
import os
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120, repeat=False)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MPLCONFIGDIR'] = str(__import__('pathlib').Path(__file__).resolve().parents[1]/'.runtime'/'matplotlib')
os.environ['NUMBA_CACHE_DIR'] = str(__import__('pathlib').Path(__file__).resolve().parents[1]/'.runtime'/'numba')
import argparse, hashlib, json, platform, random, re, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2, joblib, psutil
import tensorflow as tf
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT/'data', ROOT/'results'
FEATURES = ['radius','texture','perimeter','area','smoothness','compactness','concavity','concave_points','symmetry','fractal_dimension']
COLS = [f'{f}_{s}' for s in ['mean','se','worst'] for f in FEATURES]
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

def seed():
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def callbacks(folder):
    return [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=4, min_lr=1e-6),
            tf.keras.callbacks.ModelCheckpoint(str(folder/'best.keras'), monitor='val_loss', save_best_only=True),
            tf.keras.callbacks.CSVLogger(str(folder/'training.csv'))]

def training_plot(history, folder):
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for ax, metric in zip(axes,['loss','accuracy']):
        ax.plot(history.history[metric],label='Training'); ax.plot(history.history['val_'+metric],label='Validation')
        ax.set(xlabel='Epoch (zero based)',ylabel=metric.capitalize()); ax.legend()
    fig.tight_layout(); fig.savefig(folder/'training_curves.png',dpi=180); plt.close(fig)

def metrics(y,p):
    tn,fp,fn,tp = confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
    div = lambda a,b: float(a/b) if b else float('nan')
    return dict(TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn),accuracy=div(tp+tn,len(y)),
                sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),precision=div(tp,tp+fp),
                f1=div(2*tp,2*tp+fp+fn),roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else float('nan'),
                brier=brier_score_loss(y,p),ece=ece(y,p))

def ece(y,p):
    bins=np.minimum((p*10).astype(int),9)
    return float(sum(np.mean(bins==i)*abs(y[bins==i].mean()-p[bins==i].mean()) for i in range(10) if np.any(bins==i)))

def evaluate(dataset,name,y,p,ids,groups=None):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=np.float64)
    folder=OUT/dataset/name; folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(id=ids,y_true=y,probability_malignant=p,y_pred=(p>=.5).astype(int),group=groups if groups is not None else ids)).to_csv(folder/'test_predictions.csv',index=False)
    result=metrics(y,p)
    rng=np.random.default_rng(SEED)
    units=np.unique(groups) if groups is not None else np.arange(len(y))
    members=[np.flatnonzero(groups==u) for u in units] if groups is not None else None
    samples=[]
    for _ in range(1000):
        picked=rng.integers(0,len(units),len(units))
        idx=np.concatenate([members[i] for i in picked]) if members is not None else picked
        samples.append(metrics(y[idx],p[idx]))
    rows=[]
    for metric in ['accuracy','sensitivity','specificity','precision','f1','roc_auc','brier','ece']:
        values=np.array([s[metric] for s in samples]); valid=values[np.isfinite(values)]
        lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else [np.nan,np.nan]
        rows.append(dict(dataset=dataset,model=name,metric=metric,estimate=result[metric],ci_lower=lo,ci_upper=hi,valid_bootstrap=len(valid)))
    pd.DataFrame(rows).to_csv(folder/'confidence_intervals.csv',index=False)
    dump(folder/'metrics.json',result)
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    cm=confusion_matrix(y,p>=.5,labels=[0,1]); axs[0].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2): axs[0].text(j,i,str(cm[i,j]),ha='center',va='center')
    axs[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-malignant','Malignant'],yticklabels=['Non-malignant','Malignant'],xlabel='Predicted',ylabel='Actual',title='Confusion matrix')
    fpr,tpr,_=roc_curve(y,p); axs[1].plot(fpr,tpr,label=f'AUC = {result["roc_auc"]:.3f}'); axs[1].plot([0,1],[0,1],'--',color='gray'); axs[1].legend(); axs[1].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC')
    observed,predicted=calibration_curve(y,p,n_bins=10,strategy='uniform'); axs[2].plot(predicted,observed,'o-'); axs[2].plot([0,1],[0,1],'--',color='gray'); axs[2].set(xlabel='Mean predicted probability',ylabel='Observed malignant fraction',title='Reliability',xlim=(0,1),ylim=(0,1))
    fig.suptitle(f'{dataset.upper()} — {name}; held-out test cases; threshold 0.5'); fig.tight_layout(); fig.savefig(folder/'evaluation.png',dpi=180); plt.close(fig)
    print(dataset,name,result,flush=True)

def lstm_input(x): return x.reshape(-1,3,10).transpose(0,2,1)

def wdbc():
    folder=OUT/'wdbc'; folder.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(DATA/'wdbc.zip') as z:
        filename=next(n for n in z.namelist() if n.endswith('wdbc.data'))
        with z.open(filename) as f: df=pd.read_csv(f,header=None,names=['id','diagnosis']+COLS)
    assert len(df)==569 and df.id.is_unique and not df.isna().any().any()
    y=(df.diagnosis=='M').astype(int).to_numpy(); x=df[COLS].to_numpy()
    train,rest=train_test_split(np.arange(len(y)),test_size=.30,stratify=y,random_state=SEED)
    val,test=train_test_split(rest,test_size=.50,stratify=y[rest],random_state=SEED)
    split=np.full(len(y),'train',dtype=object); split[val]='validation'; split[test]='test'
    pd.DataFrame(dict(id=df.id,diagnosis=df.diagnosis,y=y,split=split)).to_csv(folder/'split_manifest.csv',index=False)
    df.to_csv(DATA/'wdbc.csv',index=False)
    scaler=StandardScaler().fit(x[train]); joblib.dump(scaler,folder/'scaler.joblib')
    scaled=scaler.transform(x).astype('float32')
    models={'Logistic_Regression':LogisticRegression(max_iter=5000,random_state=SEED),
            'Random_Forest':RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1),
            'XGBoost':XGBClassifier(n_estimators=100,max_depth=6,learning_rate=.3,random_state=SEED,n_jobs=4,eval_metric='logloss'),
            'MLP':MLPClassifier(hidden_layer_sizes=(100,),max_iter=2000,random_state=SEED)}
    for name,model in models.items():
        mdir=folder/name; mdir.mkdir(exist_ok=True)
        xx=x if name in ['Random_Forest','XGBoost'] else scaled
        model.fit(xx[train],y[train]); joblib.dump(model,mdir/'model.joblib')
        dump(mdir/'parameters.json',model.get_params())
        evaluate('wdbc',name,y[test],model.predict_proba(xx[test])[:,1],df.id.to_numpy()[test])
    seed(); mdir=folder/'LSTM'; mdir.mkdir(exist_ok=True)
    model=tf.keras.Sequential([tf.keras.Input((10,3)),tf.keras.layers.LSTM(64,return_sequences=True),tf.keras.layers.Dropout(.3),tf.keras.layers.LSTM(32),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dropout(.3),tf.keras.layers.Dense(16,activation='relu'),tf.keras.layers.Dense(1,activation='sigmoid')])
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss='binary_crossentropy',metrics=['accuracy'])
    xx=lstm_input(scaled)
    history=model.fit(xx[train],y[train],validation_data=(xx[val],y[val]),epochs=50,batch_size=32,callbacks=callbacks(mdir),verbose=2)
    model.save(mdir/'model.keras'); (mdir/'architecture.json').write_text(model.to_json(),encoding='utf-8'); training_plot(history,mdir)
    p=model.predict(xx[test],verbose=0).ravel(); evaluate('wdbc','LSTM',y[test],p,df.id.to_numpy()[test])
    # Explain the flat standardized inputs; wrapper preserves the documented feature grouping.
    import shap
    background=scaled[train[np.random.default_rng(SEED).choice(len(train),50,replace=False)]]
    explainer=shap.KernelExplainer(lambda a:model(lstm_input(a),training=False).numpy().ravel(),background)
    values=explainer.shap_values(scaled[test],nsamples=128,silent=True)
    np.savez(mdir/'shap_values.npz',values=values,x=scaled[test],feature_names=np.array(COLS),background=background)
    shap.summary_plot(values,scaled[test],feature_names=COLS,max_display=20,show=False)
    plt.tight_layout(); plt.savefig(mdir/'shap_summary.png',dpi=180,bbox_inches='tight'); plt.close()

def busi_prepare():
    folder=OUT/'busi'; folder.mkdir(parents=True,exist_ok=True)
    extracted=DATA/'busi'
    if not extracted.exists():
        with zipfile.ZipFile(DATA/'busi_verified.zip') as z:
            for n in z.namelist():
                target=(extracted/n).resolve()
                if not target.is_relative_to(extracted.resolve()): raise ValueError('Unsafe archive path')
            z.extractall(extracted)
    rows=[]; imgs=[]; hashes=[]
    for path in sorted(extracted.rglob('*.png')):
        if '_mask' in path.stem.lower(): continue
        label=path.parent.name.lower()
        if label not in ['normal','benign','malignant']: continue
        im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if im is None: raise ValueError(path)
        small=cv2.resize(im,(32,32)).astype('float32'); dct=cv2.dct(small)[:8,:8].ravel()[1:]
        bits=dct>np.median(dct)
        rows.append(dict(id=str(path.relative_to(extracted)),original_class=label,y=int(label=='malignant'),sha256=sha(path),pixel_hash=hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest()))
        hashes.append(bits); imgs.append(cv2.resize(im,(128,128),interpolation=cv2.INTER_AREA))
    df=pd.DataFrame(rows); assert len(df)>0
    parents=list(range(len(df)))
    def find(i):
        while parents[i]!=i: parents[i]=parents[parents[i]]; i=parents[i]
        return i
    pairs=[]; hs=np.array(hashes)
    # Include the independently published affine-transform/visual duplicate audit.
    # Its continuous IDs map benign 1..437, malignant 438..647, normal 648..780.
    correspondence=DATA/'busi_correspondence.xml'
    if not correspondence.exists(): raise FileNotFoundError('Published BUSI duplicate audit is required')
    root=ET.parse(correspondence).getroot()
    table=next(t for t in root.iter('table-wrap') if t.attrib.get('id')=='tbl0004')
    reported=re.findall(r'\{\s*(\d+)\s*,\s*(\d+)\s*\}', ''.join(table.itertext()))
    def published_name(number):
        n=int(number)
        return f'benign ({n}).png' if n<=437 else (f'malignant ({n-437}).png' if n<=647 else f'normal ({n-647}).png')
    byname={Path(v).name:i for i,v in enumerate(df.id)}
    for a,b in reported:
        i,j=byname[published_name(a)],byname[published_name(b)]
        parents[find(j)]=find(i)
        pairs.append(dict(id_a=df.iloc[i].id,id_b=df.iloc[j].id,phash_hamming=int(np.count_nonzero(hs[i]!=hs[j])),same_label=bool(df.iloc[i].y==df.iloc[j].y),source='published_Table_B1'))
    for i in range(len(df)):
        dist=np.count_nonzero(hs[i+1:]!=hs[i],axis=1)
        for j0 in np.flatnonzero(dist<=6):
            j=i+1+int(j0); parents[find(j)]=find(i)
            pairs.append(dict(id_a=df.iloc[i].id,id_b=df.iloc[j].id,phash_hamming=int(dist[j0]),same_label=bool(df.iloc[i].y==df.iloc[j].y),source='perceptual_hash'))
    df['group']=[find(i) for i in range(len(df))]
    conflict=set(df.groupby('group').y.nunique().loc[lambda a:a>1].index)
    df['excluded']=df.group.isin(conflict)
    pd.DataFrame(pairs).to_csv(folder/'duplicate_candidates.csv',index=False)
    df.to_csv(folder/'image_audit.csv',index=False)
    keep=~df.excluded.to_numpy(); df=df.loc[keep].reset_index(drop=True); xx=np.array(imgs)[keep,...,None].astype('float32')/255.
    y=df.y.to_numpy(); groups=df.group.to_numpy()
    splitter=StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=SEED)
    fold=np.zeros(len(df),dtype=int)
    for k,(_,idx) in enumerate(splitter.split(xx,y,groups)): fold[idx]=k
    df['fold']=fold; df['split']=np.where(fold<3,'test',np.where(fold<6,'validation','train'))
    df.to_csv(folder/'split_manifest.csv',index=False)
    counts=df.groupby(['split','original_class']).size().unstack(fill_value=0)
    counts.to_csv(folder/'class_distribution.csv')
    dump(folder/'audit_summary.json',dict(raw_images=len(rows),raw_class_counts=pd.Series([r['original_class'] for r in rows]).value_counts().to_dict(),excluded_conflicting_images=int((~keep).sum()),retained_images=len(df),retained_groups=int(df.group.nunique()),split_counts=df.split.value_counts().to_dict(),phash_threshold=6,patient_ids_available=False,limitation='Heuristic image groups are not verified patient groups. Near-duplicate audit requires visual review; performance is exploratory image-level internal validation.'))
    print(counts,flush=True)
    return df,xx

def busi():
    seed(); df,xx=busi_prepare(); y=df.y.to_numpy()
    masks={s:np.flatnonzero(df.split==s) for s in ['train','validation','test']}
    for a,b in [('train','validation'),('train','test'),('validation','test')]: assert not set(df.iloc[masks[a]].group)&set(df.iloc[masks[b]].group)
    mdir=OUT/'busi'/'CNN'; mdir.mkdir(parents=True,exist_ok=True)
    inp=tf.keras.Input((128,128,1)); x=inp
    for filters in [32,64,128,256]:
        x=tf.keras.layers.Conv2D(filters,3,padding='same',activation='relu',name=f'conv_{filters}')(x)
        x=tf.keras.layers.BatchNormalization()(x); x=tf.keras.layers.MaxPooling2D(2)(x)
    x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dense(128,activation='relu')(x); x=tf.keras.layers.Dropout(.4)(x); x=tf.keras.layers.Dense(64,activation='relu')(x); output=tf.keras.layers.Dense(1,activation='sigmoid')(x)
    model=tf.keras.Model(inp,output); model.compile(optimizer=tf.keras.optimizers.Adam(.0001),loss='binary_crossentropy',metrics=['accuracy'])
    history=model.fit(xx[masks['train']],y[masks['train']],validation_data=(xx[masks['validation']],y[masks['validation']]),epochs=50,batch_size=32,callbacks=callbacks(mdir),verbose=2)
    model.save(mdir/'model.keras'); (mdir/'architecture.json').write_text(model.to_json(),encoding='utf-8'); training_plot(history,mdir)
    test=masks['test']; p=model.predict(xx[test],batch_size=32,verbose=0).ravel(); evaluate('busi','CNN',y[test],p,df.id.to_numpy()[test],df.group.to_numpy()[test])
    grad_model=tf.keras.Model(model.inputs,[model.get_layer('conv_256').output,model.output])
    picks=[]
    for true,pred in [(0,0),(0,1),(1,0),(1,1)]:
        matches=np.flatnonzero((y[test]==true)&((p>=.5)==bool(pred)))
        if len(matches): picks.append(int(matches[0]))
    fig,axes=plt.subplots(len(picks),2,figsize=(7,3*len(picks)),squeeze=False)
    maps=[]; selections=[]
    for row,k in enumerate(picks):
        sample=xx[test[k]:test[k]+1]
        with tf.GradientTape() as tape:
            conv,prob=grad_model([sample],training=False); score=prob[:,0] # Always explain malignant probability.
        gradients=tape.gradient(score,conv); weights=tf.reduce_mean(gradients,axis=(0,1,2))
        heat=tf.nn.relu(tf.reduce_sum(conv[0]*weights,axis=-1)).numpy(); maximum=float(heat.max())
        if maximum>0: heat/=maximum
        heat=cv2.resize(heat,(128,128)); maps.append(heat)
        selections.append(dict(id=df.iloc[test[k]].id,y=int(y[test[k]]),probability=float(p[k]),positive_activation_max=maximum,gradcam_status='positive activation' if maximum>0 else 'no positive activation after ReLU'))
        axes[row,0].imshow(sample[0,:,:,0],cmap='gray'); axes[row,1].imshow(sample[0,:,:,0],cmap='gray')
        if maximum>0: axes[row,1].imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1)
        axes[row,0].set_title(f'True={y[test[k]]}; p(M)={p[k]:.3f}'); axes[row,1].set_title('Grad-CAM: malignant output' if maximum>0 else 'No positive Grad-CAM activation')
        for ax in axes[row]: ax.axis('off')
    fig.tight_layout(); fig.savefig(mdir/'gradcam_examples.png',dpi=180); plt.close(fig)
    dump(mdir/'gradcam_selection.json',selections)
    np.savez(mdir/'gradcam_maps.npz',heatmaps=np.array(maps),ids=np.array([s['id'] for s in selections]))

def consolidate():
    rows=[]; ci=[]
    for path in sorted(OUT.glob('*/*/metrics.json')):
        rows.append(dict(dataset=path.parent.parent.name,model=path.parent.name,**json.loads(path.read_text())))
        ci.append(pd.read_csv(path.parent/'confidence_intervals.csv'))
    if rows:
        pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv',index=False)
        pd.concat(ci).to_csv(OUT/'confidence_intervals.csv',index=False)

def main():
    faulthandler.cancel_dump_traceback_later()
    parser=argparse.ArgumentParser(); parser.add_argument('--branch',choices=['wdbc','busi','all','audit','consolidate','reevaluate'],default='all'); args=parser.parse_args()
    OUT.mkdir(exist_ok=True); seed()
    dump(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),logical_cpus=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,tensorflow=tf.__version__,keras=tf.keras.__version__,devices=[str(d) for d in tf.config.list_physical_devices()],seed=SEED,deterministic=True,bootstrap_resamples=1000,threshold=.5))
    if args.branch in ['wdbc','all']: wdbc()
    if args.branch in ['busi','all']: busi()
    if args.branch=='audit': busi_prepare()
    if args.branch=='reevaluate':
        for path in sorted(OUT.glob('*/*/test_predictions.csv')):
            df=pd.read_csv(path,dtype={'id':str})
            dataset,name=path.parent.parent.name,path.parent.name
            evaluate(dataset,name,df.y_true.to_numpy(),df.probability_malignant.to_numpy(),df.id.to_numpy(),df.group.to_numpy() if dataset=='busi' else None)
    consolidate()

if __name__=='__main__': main()
