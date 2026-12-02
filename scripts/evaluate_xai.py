"""Quantitative held-out explanation evaluation, without selected image examples."""
import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='1'
import run_experiments as base
base.faulthandler.cancel_dump_traceback_later()
import argparse,gc,json,itertools,re
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2,joblib
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
ROOT=base.ROOT; CV=ROOT/'results'/'cross_validation'; OUT=CV/'xai'; OUT.mkdir(exist_ok=True)

def wdbc():
    import shap
    for fold in sorted((CV/'wdbc').glob('repeat_*/fold_*')):
        dest=OUT/'wdbc'/fold.parent.name/fold.name; dest.mkdir(parents=True,exist_ok=True)
        if (dest/'completed.json').exists(): continue
        base.seed(); manifest=pd.read_csv(fold/'split_manifest.csv',dtype={'id':str})
        df=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str}).set_index('id').loc[manifest.id]
        x=joblib.load(fold/'scaler.joblib').transform(df[base.COLS].to_numpy()).astype('float32')
        train=np.flatnonzero(manifest.split=='train'); test=np.flatnonzero(manifest.split=='test')
        rng=np.random.default_rng(42); background=x[rng.choice(train,50,replace=False)]
        selected=np.sort(rng.choice(test,min(40,len(test)),replace=False)); xx=x[selected]
        model=tf.keras.models.load_model(fold/'LSTM'/'model.keras')
        predict=lambda a:model(base.lstm_input(a),training=False).numpy().ravel()
        np.random.seed(42); explainer=shap.KernelExplainer(predict,background)
        values=np.asarray(explainer.shap_values(xx,nsamples=128,l1_reg="num_features(10)",silent=True))
        probability=predict(xx); expected=float(np.asarray(explainer.expected_value).item())
        saved=pd.read_csv(fold/'LSTM'/'test_predictions.csv',dtype={'id':str}).set_index('id')
        assert np.allclose(probability,saved.loc[manifest.iloc[selected].id].probability_malignant,atol=1e-6,rtol=0)
        reference=background.mean(axis=0); top=np.argsort(np.abs(values),axis=1)[:,-5:]
        masked=xx.copy()
        for i,columns in enumerate(top): masked[i,columns]=reference[columns]
        top_change=np.abs(probability-predict(masked)); random_changes=[]
        for _ in range(10):
            masked=xx.copy()
            for i in range(len(xx)):
                columns=rng.choice(30,5,replace=False); masked[i,columns]=reference[columns]
            random_changes.append(np.abs(probability-predict(masked)))
        random_change=np.mean(random_changes,axis=0)
        np.savez_compressed(dest/'shap_values.npz',values=values,x=xx,background=background,expected_value=expected,ids=manifest.iloc[selected].id.to_numpy(dtype=str))
        pd.DataFrame(dict(id=manifest.iloc[selected].id.to_numpy(),probability=probability,additivity_error=np.abs(values.sum(axis=1)+expected-probability),top5_probability_change=top_change,random5_probability_change=random_change)).to_csv(dest/'case_metrics.csv',index=False)
        pd.DataFrame(dict(feature=base.COLS,mean_absolute_shap=np.abs(values).mean(axis=0))).to_csv(dest/'importance.csv',index=False)
        (dest/'completed.json').write_text(json.dumps(dict(cases=len(xx),background=50,nsamples=128,seed=42)))
        print('SHAP completed',fold.parent.name,fold.name,flush=True)
        del model,explainer,predict; tf.keras.backend.clear_session(); gc.collect()

def busi():
    for fold in sorted((CV/'busi'/'repeat_1').glob('fold_*')):
        dest=OUT/'busi'/fold.name; dest.mkdir(parents=True,exist_ok=True)
        if (dest/'completed.json').exists(): continue
        base.seed(); saved=pd.read_csv(fold/'CNN_augmented_balanced'/'test_predictions.csv')
        model=tf.keras.models.load_model(fold/'CNN_augmented_balanced'/'model.keras')
        gradient_model=tf.keras.Model(model.inputs,[model.get_layer('conv_256').output,model.output])
        rows=[]; maps=[]
        for start in range(0,len(saved),8):
            batch=saved.iloc[start:start+8]; images=[]; masks=[]; mask_counts=[]
            for row in batch.itertuples():
                path=ROOT/'data'/'busi'/row.id; image=cv2.imread(str(path),0); assert image is not None
                mask_paths=[p for p in path.parent.glob(path.stem+'_mask*.png') if re.fullmatch(re.escape(path.stem)+r'_mask(?:_\d+)?\.png',p.name)]
                assert mask_paths,row.id
                mask=np.zeros(image.shape,dtype=np.uint8)
                for mask_path in mask_paths:
                    piece=cv2.imread(str(mask_path),0); assert piece is not None and piece.shape==image.shape
                    mask|=(piece>0).astype('uint8')
                images.append(cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA).astype('float32')/255)
                masks.append(cv2.resize(mask,(128,128),interpolation=cv2.INTER_NEAREST)>0); mask_counts.append(len(mask_paths))
            x=np.array(images)[...,None]
            with tf.GradientTape() as tape:
                activation,output=gradient_model([x],training=False); score=tf.reduce_sum(output[:,0])
            gradient=tape.gradient(score,activation); assert gradient is not None
            weights=tf.reduce_mean(gradient,axis=(1,2),keepdims=True)
            heat=tf.nn.relu(tf.reduce_sum(activation*weights,axis=-1)).numpy()
            assert np.isfinite(heat).all()
            assert np.allclose(output.numpy().ravel(),batch.probability_malignant,atol=1e-6,rtol=0)
            for i,row in enumerate(batch.itertuples()):
                maximum=float(heat[i].max()); normalized=heat[i]/maximum if maximum>0 else heat[i]
                cam=cv2.resize(normalized,(128,128),interpolation=cv2.INTER_LINEAR); mask=masks[i]; area=float(mask.mean()); maps.append(cam)
                result=dict(id=row.id,group=row.group,y_true=row.y_true,y_pred=row.y_pred,probability=row.probability_malignant,mask_files=mask_counts[i],lesion_pixels=int(mask.sum()),lesion_fraction=area,positive_cam=maximum>0)
                if mask.any():
                    attention=(cam>=.5) if maximum>0 else np.zeros_like(mask)
                    intersection=int((attention&mask).sum()); energy=float(cam[mask].sum()/cam.sum()) if cam.sum()>0 else 0.
                    result.update(pointing_hit=bool(mask.flat[int(cam.argmax())]) if maximum>0 else False,iou=intersection/int((attention|mask).sum()),dice=2*intersection/(int(attention.sum())+int(mask.sum())),energy_inside=energy,energy_enrichment=energy/area)
                rows.append(result)
        pd.DataFrame(rows).to_csv(dest/'localization_metrics.csv',index=False)
        np.savez_compressed(dest/'heldout_gradcam_maps.npz',maps=np.array(maps,dtype='float32'),ids=saved.id.to_numpy(dtype=str))
        (dest/'completed.json').write_text(json.dumps(dict(images=len(rows),target='malignant probability',cam_threshold=.5)))
        print('Grad-CAM completed',fold.name,len(rows),flush=True)
        del model,gradient_model; tf.keras.backend.clear_session(); gc.collect()

def summarize():
    paths=sorted((OUT/'wdbc').glob('repeat_*/fold_*/importance.csv')); assert len(paths)==15
    vectors=[]; foldrows=[]; cases=[]
    for path in paths:
        table=pd.read_csv(path).set_index('feature').loc[base.COLS]; vector=table.mean_absolute_shap.to_numpy(); vectors.append(vector)
        rank=np.argsort(np.argsort(-vector))+1
        for feature,value,r in zip(base.COLS,vector,rank): foldrows.append(dict(repeat=path.parents[1].name,fold=path.parent.name,feature=feature,importance=value,rank=int(r),top5=r<=5))
        df=pd.read_csv(path.parent/'case_metrics.csv',dtype={'id':str}); df['repeat']=path.parents[1].name; df['fold']=path.parent.name; cases.append(df)
    stability=[]
    for i,j in itertools.combinations(range(15),2):
        a=set(np.argsort(vectors[i])[-5:]); b=set(np.argsort(vectors[j])[-5:])
        stability.append(dict(fold_a=str(paths[i].parent.relative_to(OUT)),fold_b=str(paths[j].parent.relative_to(OUT)),spearman=float(spearmanr(vectors[i],vectors[j]).statistic),top5_jaccard=len(a&b)/len(a|b)))
    stability=pd.DataFrame(stability); stability.to_csv(OUT/'shap_rank_stability.csv',index=False)
    long=pd.DataFrame(foldrows); long.to_csv(OUT/'shap_fold_importance.csv',index=False)
    importance=long.groupby('feature').agg(mean_absolute_shap=('importance','mean'),importance_sd=('importance','std'),mean_rank=('rank','mean'),top5_folds=('top5','sum')).sort_values('mean_absolute_shap',ascending=False)
    importance.to_csv(OUT/'shap_feature_summary.csv'); cases=pd.concat(cases,ignore_index=True); cases.to_csv(OUT/'shap_case_metrics.csv',index=False)
    paths=sorted((OUT/'busi').glob('fold_*/localization_metrics.csv')); assert len(paths)==5
    local=pd.concat([pd.read_csv(p).assign(fold=p.parent.name) for p in paths],ignore_index=True)
    assert len(local)==765 and local.id.is_unique
    expected=pd.read_csv(ROOT/'results'/'busi'/'split_manifest.csv').set_index('id')
    assert set(local.id)==set(expected.index) and np.array_equal(local.y_true,expected.loc[local.id].y)
    local.to_csv(OUT/'busi_localization_metrics.csv',index=False)
    lesion=local[local.lesion_pixels>0].copy(); fields=['pointing_hit','iou','dice','energy_inside','lesion_fraction','energy_enrichment']
    lesion.pointing_hit=lesion.pointing_hit.astype(float)
    summary=[]; rng=np.random.default_rng(42)
    for label,df in [('All lesions',lesion),('Benign lesions',lesion[lesion.y_true==0]),('Malignant lesions',lesion[lesion.y_true==1]),('Correct classifications',lesion[lesion.y_true==lesion.y_pred]),('Incorrect classifications',lesion[lesion.y_true!=lesion.y_pred])]:
        groups=[np.array(v) for v in df.reset_index(drop=True).groupby('group').groups.values()]; df=df.reset_index(drop=True)
        draws=[]
        for _ in range(1000): draws.append(df.iloc[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])][fields].mean().to_numpy())
        for k,field in enumerate(fields):
            lo,hi=np.quantile(np.array(draws)[:,k],[.025,.975]); summary.append(dict(subset=label,metric=field,n=len(df),estimate=df[field].mean(),lower=lo,upper=hi))
    summary=pd.DataFrame(summary); summary.to_csv(OUT/'busi_localization_summary.csv',index=False)
    local.groupby('fold').agg(images=('id','count'),lesion_images=('lesion_pixels',lambda s:int((s>0).sum())),positive_maps=('positive_cam','sum'),pointing_hit=('pointing_hit','mean'),iou=('iou','mean'),dice=('dice','mean'),energy_inside=('energy_inside','mean')).to_csv(OUT/'busi_fold_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5)); top=importance.head(10).iloc[::-1]
    axes[0].barh(top.index,top.mean_absolute_shap,xerr=top.importance_sd,color='#326A9A'); axes[0].set(xlabel='Mean absolute SHAP ± fold SD',title='WDBC: 15 outer-fold LSTM models')
    selected=summary[summary.subset=='All lesions'].set_index('metric'); keys=['pointing_hit','iou','dice','energy_inside','lesion_fraction']; values=selected.loc[keys,'estimate'].to_numpy()
    axes[1].bar(range(5),values,color='#53916C',yerr=np.array([values-selected.loc[keys,'lower'],selected.loc[keys,'upper']-values]),capsize=3)
    axes[1].set(xticks=range(5),xticklabels=['Peak in\nlesion','IoU','Dice','Energy\nin lesion','Lesion\narea'],ylim=(0,1),title='BUSI: held-out lesion-mask comparison')
    fig.tight_layout(); fig.savefig(OUT/'quantitative_xai.png',dpi=180); plt.close(fig)
    stats=dict(shap_fold_models=15,shap_explanations=len(cases),shap_unique_cases=cases.id.nunique(),mean_rank_spearman=stability.spearman.mean(),mean_top5_jaccard=stability.top5_jaccard.mean(),mean_additivity_error=cases.additivity_error.mean(),max_additivity_error=cases.additivity_error.max(),top5_probability_change=cases.top5_probability_change.mean(),random5_probability_change=cases.random5_probability_change.mean(),busi_images=len(local),busi_lesion_images=len(lesion),busi_empty_masks=int((local.lesion_pixels==0).sum()),zero_positive_maps=int((~local.positive_cam).sum()))
    (OUT/'evaluation_summary.json').write_text(json.dumps(stats,indent=2,default=lambda v:v.item()))
    lines=['# Quantitative explainable AI results','',f'WDBC: {len(cases)} held-out SHAP explanations across 15 LSTM models, covering {cases.id.nunique()} unique cases. Forty cases per fold were sampled with seed 42; repeated-case explanations are not independent observations.','', '| Feature | Mean absolute SHAP | Fold SD | Top-five folds (of 15) |','|---|---:|---:|---:|']
    for feature,row in importance.head(10).iterrows(): lines.append(f'| {feature} | {row.mean_absolute_shap:.4f} | {row.importance_sd:.4f} | {int(row.top5_folds)} |')
    lines += ['',f'Mean pairwise feature-ranking Spearman correlation: **{stats["mean_rank_spearman"]:.3f}**. Mean top-five Jaccard overlap: **{stats["mean_top5_jaccard"]:.3f}**. These describe differences among fitted models and their sampled held-out cases; the 105 model pairs are dependent.', '',f'Replacing each case\'s five largest absolute-SHAP features with training-background means changed malignant probability by **{stats["top5_probability_change"]:.4f}** on average, versus **{stats["random5_probability_change"]:.4f}** for five random features (ten random sets per case). This perturbation check can create unrealistic combinations of correlated measurements; it is not causal validation. Mean SHAP additivity residual: {stats["mean_additivity_error"]:.2e}; maximum: {stats["max_additivity_error"]:.2e}. Additivity is an arithmetic check, not evidence of clinical validity.','',f'BUSI: all **{len(local)}** held-out images from five CNN folds were evaluated. **{len(lesion)}** have nonempty lesion masks; **{stats["busi_empty_masks"]}** empty-mask images are excluded from lesion-localization metrics. All available masks for an image are combined. Zero-positive Grad-CAM maps: **{stats["zero_positive_maps"]}** of {len(local)}.','', '| Subset | Lesion images | Peak inside lesion | Mean IoU | Mean Dice | Energy inside lesion | Lesion area fraction |','|---|---:|---:|---:|---:|---:|---:|']
    for subset in summary.subset.unique():
        s=summary[summary.subset==subset].set_index('metric'); vals=[f'{s.loc[k,"estimate"]:.4f}' for k in fields[:-1]]
        lines.append('| '+' | '.join([subset,str(int(s.iloc[0]['n']))]+vals)+' |')
    lines+=['','Peak-inside-lesion 95% recorded-group bootstrap intervals:']
    for subset in ['All lesions','Malignant lesions']:
        row=summary[(summary.subset==subset)&(summary.metric=='pointing_hit')].iloc[0]
        lines.append(f'- {subset}: {row.estimate:.1%} ({row.lower:.1%} to {row.upper:.1%}).')
    lines += ['', 'IoU and Dice compare the bilinearly resized map thresholded at 50% of its coarse positive maximum against the lesion mask; this threshold was fixed before evaluation. Peak-inside-lesion tests the highest-activation pixel. Energy measures the fraction of total positive map activation within the mask; lesion area is its uniform-attention reference. Zero-positive maps count as misses and zero overlap/energy. The target is malignant probability even for benign images; benign-mask overlap therefore describes malignant-score attention rather than an expectation that the model should detect benign lesions. Grad-CAM is a coarse attention method, not a segmentation model.','', 'Recorded-group bootstrap 95% intervals (1,000 resamples), per-image measurements, maps, mask counts, fold summaries, SHAP values and feature rankings are saved here. Intervals condition on these fitted models and known duplicate groups. No selected image examples are included.','', '[Quantitative summary figure](quantitative_xai.png)','', 'Method references: [Grad-CAM original paper](https://arxiv.org/abs/1610.02391), [SHAP documentation](https://shap.readthedocs.io/en/stable/).','']
    report='\n'.join(lines); (OUT/'RESULTS_XAI.md').write_text(report,encoding='utf-8')
    section=['<!-- QUANTITATIVE_XAI -->','## Quantitative explainable AI results','',f'SHAP was evaluated on {len(cases)} held-out explanations from all 15 WDBC LSTM models ({cases.id.nunique()} unique cases; 40 sampled cases per fold). Mean pairwise feature-rank Spearman correlation was {stats["mean_rank_spearman"]:.3f}; mean top-five Jaccard overlap was {stats["mean_top5_jaccard"]:.3f}.','', '| Feature | Mean absolute SHAP | Top-five folds (of 15) |','|---|---:|---:|']
    for feature,row in importance.head(5).iterrows(): section.append(f'| {feature} | {row.mean_absolute_shap:.4f} | {int(row.top5_folds)} |')
    section+=['',f'Mean absolute probability change after replacing the five highest-attribution features was {stats["top5_probability_change"]:.4f}, versus {stats["random5_probability_change"]:.4f} for five random features. These perturbations can break feature correlations.','',f'Grad-CAM was evaluated on all {len(local)} held-out BUSI images. Lesion localization uses {len(lesion)} nonempty masks; {stats["busi_empty_masks"]} empty masks are excluded.','', '| Subset | Images | Peak inside lesion | Mean IoU | Mean Dice | Energy inside lesion |','|---|---:|---:|---:|---:|---:|']
    for subset in ['All lesions','Benign lesions','Malignant lesions']:
        s=summary[summary.subset==subset].set_index('metric'); section.append('| '+' | '.join([subset,str(int(s.iloc[0]['n']))]+[f'{s.loc[k,"estimate"]:.4f}' for k in ['pointing_hit','iou','dice','energy_inside']])+' |')
    section+=['','[Full quantitative XAI results and definitions](cross_validation/xai/RESULTS_XAI.md) · [Aggregate figure](cross_validation/xai/quantitative_xai.png). Per-image measurements, recorded-group bootstrap intervals and raw explanation arrays are saved alongside the report. No selected image examples are retained.','']
    section='\n'.join(section); (OUT/'RESULTS_SECTION.md').write_text(section,encoding='utf-8')
    for path in [ROOT/'results'/'RESULTS.md',CV/'RESULTS.md']:
        original=path.read_text(encoding='utf-8').split('<!-- QUANTITATIVE_XAI -->')[0]
        original='\n'.join(line for line in original.splitlines() if 'First-fold LSTM SHAP' not in line and 'First-fold CNN Grad-CAM' not in line).rstrip()
        addition=section.replace('(cross_validation/','(') if path.parent==CV else section
        path.write_text(original+'\n\n'+addition,encoding='utf-8')
    print(json.dumps(stats,indent=2,default=lambda v:v.item()),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('branch',choices=['wdbc','busi','summarize']); args=parser.parse_args(); globals()[args.branch]()
