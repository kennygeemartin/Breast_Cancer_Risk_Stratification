"""Verify and summarize saved outer-fold predictions; never select models."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime'/'matplotlib')
import json, shutil, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve
OUT=ROOT/'results'/'cross_validation'

def metrics(df):
    y=df.y_true.to_numpy(); p=df.probability_malignant.to_numpy(); h=p>=.5
    tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
    ratio=lambda a,b: a/b if b else np.nan
    ece=0.
    bins=np.minimum(np.floor(p*10).astype(int),9)
    for bin_number in range(10):
        mask=bins==bin_number
        if mask.any(): ece+=mask.mean()*abs(y[mask].mean()-p[mask].mean())
    positive=int(y.sum()); negative=len(y)-positive
    auc=(rankdata(p)[y==1].sum()-positive*(positive+1)/2)/(positive*negative)
    return dict(TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn),accuracy=float(np.mean(y==h)),sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),precision=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fp+fn),roc_auc=float(auc),brier=float(np.mean((p-y)**2)),ece=ece)

def main():
    required={'wdbc':105,'busi':5}
    for dataset,count in required.items():
        found=list((OUT/dataset).glob('repeat_*/fold_*/*/completed.json'))
        if len(found)!=count: raise RuntimeError(f'{dataset}: {len(found)}/{count} completed; do not publish partial results')
    foldrows=[]; predictions=[]; training=[]; distributions=[]
    for path in sorted(OUT.glob('*/repeat_*/fold_*/*/completed.json')):
        dataset,repeat,fold,model=path.relative_to(OUT).parts[:4]
        metadata=json.loads(path.read_text())
        manifest=pd.read_csv(path.parent.parent/'split_manifest.csv',dtype={'id':str})
        assert manifest.id.is_unique
        if 'group' in manifest: assert manifest.groupby('group').split.nunique().max()==1
        if model in ['LSTM','CNN_augmented_balanced']:
            if dataset=='wdbc':
                reference=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str}).set_index('id')
                reference['y']=(reference.diagnosis=='M').astype(int)
            else: reference=pd.read_csv(ROOT/'results'/'busi'/'split_manifest.csv',dtype={'id':str}).set_index('id')
            assert set(manifest.id)==set(reference.index)
            assert np.array_equal(manifest.y,reference.loc[manifest.id].y)
            if dataset=='busi': assert np.array_equal(manifest.group,reference.loc[manifest.id].group)
            for split,rows in manifest.groupby('split'):
                distributions.append(dict(dataset=dataset,repeat=repeat,fold=fold,split=split,non_malignant=int((rows.y==0).sum()),malignant=int((rows.y==1).sum()),groups=rows.group.nunique() if 'group' in rows else len(rows)))
        if dataset=='wdbc' and model=='LSTM':
            source=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str}).set_index('id')
            columns=[c for c in source.columns if c!='diagnosis']
            training_ids=manifest.loc[manifest.split=='train','id']
            scaler=joblib.load(path.parent.parent/'scaler.joblib')
            assert np.allclose(scaler.mean_,source.loc[training_ids,columns].mean().to_numpy())
        for split in ['train','validation','test']:
            df=pd.read_csv(path.parent/f'{split}_predictions.csv',dtype={'id':str})
            assert np.isfinite(df.probability_malignant).all() and df.probability_malignant.between(0,1).all()
            expected=manifest[manifest.split==split]
            assert set(df.id)==set(expected.id) and df.id.is_unique
            assert np.array_equal(df.set_index('id').loc[expected.id].y_true,expected.y)
            if 'group' in manifest: assert np.array_equal(df.set_index('id').loc[expected.id].group,expected.group)
            assert np.array_equal(df.y_pred,(df.probability_malignant>=.5).astype(int))
            result=metrics(df)
            saved=pd.read_csv(path.parent/'metrics_by_split.csv').set_index('split').loc[split]
            for key,value in result.items(): assert np.isclose(value,saved[key],rtol=0,atol=1e-10), (path,key)
            foldrows.append(dict(dataset=dataset,repeat=repeat,fold=fold,model=model,split=split,n=len(df),**result))
            if split=='test':
                for key,value in dict(dataset=dataset,repeat=repeat,fold=fold,model=model).items(): df[key]=value
                predictions.append(df)
        if 'epochs' in metadata: training.append(dict(dataset=dataset,repeat=repeat,fold=fold,model=model,**metadata))
    folds=pd.DataFrame(foldrows); pred=pd.concat(predictions,ignore_index=True)
    pooled=[]
    for (dataset,repeat,model),df in pred.groupby(['dataset','repeat','model']):
        assert df.id.is_unique and len(df)==(569 if dataset=='wdbc' else 765)
        pooled.append(dict(dataset=dataset,repeat=repeat,model=model,n=len(df),**metrics(df)))
    pooled=pd.DataFrame(pooled)
    folds.to_csv(OUT/'fold_metrics.csv',index=False); pred.to_csv(OUT/'outer_fold_predictions.csv',index=False)
    pd.DataFrame(distributions).to_csv(OUT/'fold_class_distributions.csv',index=False)
    pooled.to_csv(OUT/'repeat_pooled_metrics.csv',index=False); pd.DataFrame(training).to_csv(OUT/'training_summary.csv',index=False)
    keys=['accuracy','sensitivity','specificity','precision','f1','roc_auc','brier','ece']
    overall=pooled.groupby(['dataset','model'])[keys].agg(['mean','std'])
    overall.columns=['_'.join(c) for c in overall.columns]; overall.to_csv(OUT/'overall_metrics.csv')
    splits=folds.groupby(['dataset','model','split'])[keys].agg(['mean','std']); splits.columns=['_'.join(c) for c in splits.columns]; splits.to_csv(OUT/'split_summary.csv')
    # Each BUSI image has exactly one out-of-fold prediction. Resample recorded groups.
    ci=[]
    for (dataset,repeat,model),df in pred.groupby(['dataset','repeat','model']):
        rng=np.random.default_rng(42)
        df=df.sort_values('id').reset_index(drop=True); groups=[np.array(v) for v in df.groupby('group').groups.values()]
        draws=[]
        for _ in range(1000):
            sample=df.iloc[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])]
            if sample.y_true.nunique()==2: draws.append(metrics(sample))
        for metric in keys:
            values=np.array([d[metric] for d in draws]); values=values[np.isfinite(values)]; lo,hi=np.quantile(values,[.025,.975])
            ci.append(dict(dataset=dataset,repeat=repeat,model=model,metric=metric,estimate=metrics(df)[metric],lower=lo,upper=hi,valid_resamples=len(values)))
    pd.DataFrame(ci).to_csv(OUT/'conditional_bootstrap_intervals.csv',index=False)
    import xlsxwriter
    delivery=ROOT/'outputs'/'cross_validation'; delivery.mkdir(parents=True,exist_ok=True)
    book=xlsxwriter.Workbook(delivery/'cross_validation_metrics.xlsx',{'nan_inf_to_errors':True})
    header=book.add_format({'bold':True,'font_color':'white','bg_color':'#17365D','font_name':'Arial'})
    number=book.add_format({'num_format':'0.0000','font_name':'Arial'})
    text_format=book.add_format({'font_name':'Arial'})
    for name,table in [('Overall',overall.reset_index()),('Repeat counts and metrics',pooled),('Fold split metrics',folds),('Training summary',pd.DataFrame(training)),('Class distributions',pd.DataFrame(distributions)),('Conditional intervals',pd.DataFrame(ci)),('Outer predictions',pred)]:
        sheet=book.add_worksheet(name); sheet.freeze_panes(1,3)
        for j,col in enumerate(table.columns): sheet.write(0,j,col,header)
        for i,row in enumerate(table.itertuples(index=False,name=None),1):
            for j,value in enumerate(row):
                if isinstance(value,(dict,list)): value=json.dumps(value)
                if pd.isna(value): sheet.write_blank(i,j,None)
                elif isinstance(value,(float,np.floating)): sheet.write_number(i,j,float(value),number)
                elif isinstance(value,(int,np.integer)): sheet.write_number(i,j,int(value),text_format)
                else: sheet.write_string(i,j,str(value),text_format)
        sheet.autofilter(0,0,len(table),len(table.columns)-1); sheet.set_column(0,len(table.columns)-1,17); sheet.set_column(0,2,24)
        if name=='Repeat counts and metrics':
            # Cached values come from independently recomputed saved predictions.
            positions={c:j for j,c in enumerate(table.columns)}
            from xlsxwriter.utility import xl_rowcol_to_cell
            for i,row in enumerate(table.itertuples(index=False),1):
                cell=lambda key: xl_rowcol_to_cell(i,positions[key])
                expressions={'accuracy':f'({cell("TP")}+{cell("TN")})/{cell("n")}', 'sensitivity':f'{cell("TP")}/({cell("TP")}+{cell("FN")})','specificity':f'{cell("TN")}/({cell("TN")}+{cell("FP")})','precision':f'{cell("TP")}/({cell("TP")}+{cell("FP")})','f1':f'2*{cell("TP")}/(2*{cell("TP")}+{cell("FP")}+{cell("FN")})'}
                for key,formula in expressions.items(): sheet.write_formula(i,positions[key],'='+formula,number,getattr(row,key))
    note=book.add_worksheet('Read me')
    notes=['Actual cross-validation rerun; all folds reported.', 'WDBC: three repeats, 569 held-out predictions per repeat. Do not treat repeated cases as independent.', 'BUSI: 765 images, five outer folds, recorded duplicate groups kept together.', 'Overall WDBC SD is between repeat-level pooled metrics; fold SD is descriptive.', 'Conditional intervals resample observations (WDBC) or recorded duplicate groups (BUSI), without refitting.', 'Repeat-sheet accuracy, sensitivity, specificity, precision and F1 use Excel formulas with verified cached values.', 'AUC, Brier, ECE and intervals are computed from saved probabilities. ECE uses ten equal-width bins.', 'Native Excel recalculation was unavailable. Sources and complete settings are recorded in the included protocol and provenance.']
    for i,line in enumerate(notes): note.write(i,0,line,text_format)
    note.set_column(0,0,115); book.close()
    for dataset in ['wdbc','busi']:
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for (repeat,model),df in pred[pred.dataset==dataset].groupby(['repeat','model']):
            if repeat!='repeat_1': continue
            fpr,tpr,_=roc_curve(df.y_true,df.probability_malignant)
            axes[0].plot(fpr,tpr,label=f'{model} ({roc_auc_score(df.y_true,df.probability_malignant):.3f})')
            observed,prob=calibration_curve(df.y_true,df.probability_malignant,n_bins=10)
            axes[1].plot(prob,observed,'o-',label=model)
        for ax in axes: ax.plot([0,1],[0,1],'k--',alpha=.4); ax.legend(fontsize=7)
        axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=f'{dataset.upper()} outer-fold ROC, repeat 1')
        axes[1].set(xlabel='Predicted malignant probability',ylabel='Observed malignant fraction',title='Reliability: ten equal-width bins')
        fig.tight_layout(); fig.savefig(OUT/f'{dataset}_roc_calibration.png',dpi=180); plt.close(fig)
        selected=pred[(pred.dataset==dataset)&(pred.repeat=='repeat_1')]
        models=sorted(selected.model.unique()); fig,axes=plt.subplots(1,len(models),figsize=(3*len(models),3.4),squeeze=False)
        for ax,model in zip(axes[0],models):
            df=selected[selected.model==model]; cm=confusion_matrix(df.y_true,df.y_pred,labels=[0,1]); ax.imshow(cm,cmap='Blues')
            for i in range(2):
                for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
            ax.set(title=model.replace('_','\n'),xlabel='Predicted (0, 1)',ylabel='Actual (0, 1)',xticks=[0,1],yticks=[0,1])
        fig.tight_layout(); fig.savefig(OUT/f'{dataset}_confusion_matrices.png',dpi=180); plt.close(fig)
    for dataset,model in [('busi','CNN_augmented_balanced'),('wdbc','LSTM')]:
        paths=sorted((OUT/dataset/'repeat_1').glob(f'fold_*/{model}/training.csv'))
        fig,axes=plt.subplots(1,5,figsize=(18,3.5),sharey=True)
        for ax,path in zip(axes,paths):
            df=pd.read_csv(path); ax.plot(df.epoch+1,df.loss,label='Training'); ax.plot(df.epoch+1,df.val_loss,label='Validation')
            ax.set(title=path.parents[1].name,xlabel='Epoch'); ax.legend(fontsize=7)
        axes[0].set_ylabel('Loss (CNN training loss is class weighted)')
        fig.tight_layout(); fig.savefig(OUT/f'{dataset}_training_curves.png',dpi=180); plt.close(fig)
        fig,axes=plt.subplots(1,5,figsize=(18,3.5),sharey=True)
        for ax,path in zip(axes,paths):
            df=pd.read_csv(path); ax.plot(df.epoch+1,df.accuracy,label='Training'); ax.plot(df.epoch+1,df.val_accuracy,label='Validation')
            ax.set(title=path.parents[1].name,xlabel='Epoch',ylim=(0,1)); ax.legend(fontsize=7)
        axes[0].set_ylabel('Accuracy'); fig.tight_layout(); fig.savefig(OUT/f'{dataset}_training_accuracy.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    w=overall.loc['wdbc'].sort_values('accuracy_mean')
    axes[0].barh(w.index,w.accuracy_mean,xerr=w.accuracy_std,color='#326A9A',capsize=3)
    axes[0].set(xlim=(.90,1),xlabel='Accuracy: mean ± SD across three repeats',title='WDBC repeated outer-fold performance')
    for i,value in enumerate(w.accuracy_mean): axes[0].text(.902,i,f'{value:.2%}',va='center',color='white')
    b=overall.loc[('busi','CNN_augmented_balanced')]
    labels=['accuracy','sensitivity','specificity','roc_auc']; values=[b[k+'_mean'] for k in labels]
    axes[1].bar(labels,values,color=['#326A9A','#C65B4B','#53916C','#7C6AA0'])
    axes[1].set(ylim=(0,1),ylabel='Pooled outer-fold estimate',title='BUSI: one held-out prediction per image')
    for i,value in enumerate(values): axes[1].text(i,value+.015,f'{value:.3f}',ha='center')
    fig.tight_layout(); fig.savefig(OUT/'model_comparison.png',dpi=180); plt.close(fig)
    lines=['# Cross-validation rerun results','', 'Actual reruns on the downloaded WDBC and audited BUSI images. Each outer-fold prediction is from a model that excluded that observation from training, preprocessing and selection. WDBC uses three repeats of five folds; BUSI uses five folds with recorded duplicate groups kept together. Training/validation/test proportions are approximately 64%/16%/20% per fold.','', '## Overall held-out performance','', 'WDBC values are the mean ± sample SD of three complete out-of-fold repeats (569 cases per repeat). BUSI values pool one out-of-fold prediction for each of 765 images. SD describes repeat variation; it is not a confidence interval.','', '| Dataset | Model | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | Brier | ECE |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for (dataset,model),row in overall.iterrows():
        values=[f'{row[k+"_mean"]:.4f}'+(f' ± {row[k+"_std"]:.4f}' if dataset=='wdbc' else '') for k in ['accuracy','sensitivity','specificity','f1','roc_auc','brier','ece']]
        lines.append('| '+' | '.join([dataset.upper(),model]+values)+' |')
    lines+=['', 'WDBC contains 357 benign and 212 malignant cases. Audited BUSI contains 562 non-malignant and 203 malignant images; normal and benign map to 0, malignant to 1. Per-fold class counts are saved in `cross_validation/fold_class_distributions.csv`.','', '## Training and generalization','', 'Accuracy below is measured in inference mode at the restored validation-loss checkpoint, without random augmentation. Values are fold means ± sample SD. CNN training loss during fitting uses class weights, while validation loss is unweighted; their magnitudes are not directly comparable.','', '| Dataset | Model | Training accuracy | Validation accuracy | Outer-test accuracy |','|---|---|---:|---:|---:|']
    for (dataset,model),rows in splits.groupby(level=[0,1]):
        vals=[f'{rows.loc[(dataset,model,s),"accuracy_mean"]:.4f} ± {rows.loc[(dataset,model,s),"accuracy_std"]:.4f}' for s in ['train','validation','test']]
        lines.append('| '+' | '.join([dataset.upper(),model]+vals)+' |')
    lines+=['','## Neural training runs','', '| Dataset | Model | Fits | Epochs run, range | Best epoch, range |','|---|---|---:|---:|---:|']
    for (dataset,model),rows in pd.DataFrame(training).groupby(['dataset','model']):
        lines.append(f'| {dataset.upper()} | {model} | {len(rows)} | {rows.epochs.min()}–{rows.epochs.max()} | {rows.best_epoch.min()}–{rows.best_epoch.max()} |')
    lines+=['','[BUSI loss curves](cross_validation/busi_training_curves.png) · [BUSI accuracy curves](cross_validation/busi_training_accuracy.png) · [WDBC LSTM loss curves, repeat 1](cross_validation/wdbc_training_curves.png)','', 'All fold histories, checkpoints, confusion counts, predictions, repeat results and conditional bootstrap intervals are saved in `cross_validation/`. [Protocol](cross_validation/PROTOCOL.md) records the settings and statistical scope. These are internal public-dataset reruns; BUSI group identifiers are duplicate groups, not verified patient identifiers. No fused or clinical deployment performance is claimed.','']
    report='\n'.join(lines)
    xai_section=OUT/'xai'/'RESULTS_SECTION.md'
    if xai_section.exists(): report+='\n'+xai_section.read_text(encoding='utf-8')
    (OUT/'RESULTS.md').write_text(report.replace('(cross_validation/','(').replace('`cross_validation/fold_class_distributions.csv`','`fold_class_distributions.csv`'),encoding='utf-8')
    main=ROOT/'results'/'RESULTS.md'; history=ROOT/'results'/'history'; history.mkdir(exist_ok=True)
    if main.exists() and not (history/'single_split_results.md').exists(): shutil.copy2(main,history/'single_split_results.md')
    main.write_text(report,encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(completed_models=110,predictions_verified=True,fold_group_separation=True,full_outer_coverage=True,metrics_recomputed=True),indent=2))
    print(overall.to_string())

if __name__=='__main__': main()
