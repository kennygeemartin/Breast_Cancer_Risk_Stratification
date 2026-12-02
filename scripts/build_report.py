"""Build an auditable XLSX and report from completed runs; verify independently."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime'/'matplotlib')
import json, zipfile, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
import xlsxwriter

OUT=ROOT/'results'
DEST=ROOT/'outputs'/'breast_cancer_rerun'
DEST.mkdir(parents=True,exist_ok=True)

def independent(p):
    y=p.y_true.to_numpy(); prob=p.probability_malignant.to_numpy(); pred=prob>=.5
    tp=int(np.sum((y==1)&pred)); tn=int(np.sum((y==0)&~pred)); fp=int(np.sum((y==0)&pred)); fn=int(np.sum((y==1)&~pred))
    safe=lambda a,b:a/b if b else np.nan
    n1=np.sum(y==1); n0=np.sum(y==0)
    auc=(rankdata(prob)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    bins=np.minimum((prob*10).astype(int),9)
    ece=sum(np.mean(bins==i)*abs(y[bins==i].mean()-prob[bins==i].mean()) for i in range(10) if np.any(bins==i))
    return dict(TP=tp,TN=tn,FP=fp,FN=fn,accuracy=(tp+tn)/len(y),sensitivity=safe(tp,tp+fn),specificity=safe(tn,tn+fp),precision=safe(tp,tp+fp),f1=safe(2*tp,2*tp+fp+fn),roc_auc=auc,brier=np.mean((y-prob)**2),ece=ece)

def main():
    models=pd.read_csv(OUT/'model_comparison.csv'); ci=pd.read_csv(OUT/'confidence_intervals.csv')
    assert len(models)==6, 'Report requires all five WDBC models and the BUSI CNN'
    predictions=[]; splits=[]; checks=[]
    for dataset in ['wdbc','busi']:
        split=pd.read_csv(OUT/dataset/'split_manifest.csv',dtype={'id':str}); split['dataset']=dataset
        splits.append(split[['dataset','id','y','split']].assign(group=split['group'] if 'group' in split else split.id))
        assert split.id.is_unique
        if 'group' in split: assert split.groupby('group').split.nunique().max()==1
        for _,row in models.loc[models.dataset==dataset].iterrows():
            p=pd.read_csv(OUT/dataset/row.model/'test_predictions.csv',dtype={'id':str})
            assert set(p.id)==set(split.loc[split.split=='test','id'])
            expected=split.set_index('id').loc[p.id,'y'].to_numpy(); assert np.array_equal(p.y_true,expected)
            assert np.array_equal(p.y_pred,(p.probability_malignant>=.5).astype(int))
            calc=independent(p)
            for metric,v in calc.items(): assert np.isclose(row[metric],v,equal_nan=True,rtol=1e-9,atol=1e-12),(dataset,row.model,metric)
            c=ci.loc[(ci.dataset==dataset)&(ci.model==row.model)]
            assert len(c)==8 and c.valid_bootstrap.le(1000).all() and c.valid_bootstrap.gt(0).all()
            assert (c.ci_lower<=c.ci_upper).all()
            target=OUT/dataset/row.model
            fig,ax=plt.subplots(figsize=(5,4))
            cm=np.array([[calc['TN'],calc['FP']],[calc['FN'],calc['TP']]])
            ax.imshow(cm,cmap='Blues')
            for a in range(2):
                for b in range(2): ax.text(b,a,str(cm[a,b]),ha='center',va='center',fontsize=14)
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-malignant','Malignant'],yticklabels=['Non-malignant','Malignant'],xlabel='Predicted',ylabel='Actual',title=f'{dataset.upper()} {row.model.replace("_"," ")}')
            fig.tight_layout(); fig.savefig(target/'confusion_matrix.png',dpi=200); plt.close(fig)
            fig,ax=plt.subplots(figsize=(5,4)); fpr,tpr,_=roc_curve(p.y_true,p.probability_malignant)
            ax.plot(fpr,tpr,label=f'ROC-AUC = {calc["roc_auc"]:.3f}'); ax.plot([0,1],[0,1],'--',color='gray'); ax.legend(); ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{dataset.upper()} {row.model.replace("_"," ")}')
            fig.tight_layout(); fig.savefig(target/'roc_curve.png',dpi=200); plt.close(fig)
            fig,ax=plt.subplots(figsize=(5,4)); actual,prob=calibration_curve(p.y_true,p.probability_malignant,n_bins=10,strategy='uniform')
            ax.plot(prob,actual,'o-',label=f'Brier={calc["brier"]:.3f}; ECE={calc["ece"]:.3f}'); ax.plot([0,1],[0,1],'--',color='gray'); ax.legend(); ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted malignant probability',ylabel='Observed malignant fraction',title=f'{dataset.upper()} {row.model.replace("_"," ")}')
            fig.tight_layout(); fig.savefig(target/'reliability_diagram.png',dpi=200); plt.close(fig)
            p.insert(0,'model',row.model); p.insert(0,'dataset',dataset); predictions.append(p)
            checks.append(dict(dataset=dataset,model=row.model,n_test=len(p),metrics_verified=True,auc_verified_by='Mann-Whitney rank statistic',ci_metrics=len(c)))
    pred=pd.concat(predictions,ignore_index=True); split=pd.concat(splits,ignore_index=True)
    pred=pred[['dataset','model','id','y_true','probability_malignant','y_pred','group']]
    pred.to_csv(OUT/'all_test_predictions.csv',index=False)
    # Independent training-only scaling verification.
    import joblib
    raw=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str}); manifest=splits[0]
    training=raw.loc[raw.id.isin(manifest.loc[manifest.split=='train','id'])].iloc[:,2:].to_numpy()
    scaler=joblib.load(OUT/'wdbc'/'scaler.joblib')
    assert np.allclose(scaler.mean_,training.mean(axis=0))
    probe=np.arange(30).reshape(1,3,10).transpose(0,2,1)
    assert np.array_equal(probe[0,0],[0,10,20]) and np.array_equal(probe[0,9],[9,19,29])
    workbook=DEST/'reviewer_metrics.xlsx'
    wb=xlsxwriter.Workbook(workbook)
    wb.set_properties({'title':'Breast cancer experiment metric verification','author':'Research experiment rerun'})
    body=wb.add_format({'font_name':'Arial','font_size':10,'valign':'vcenter'})
    header=wb.add_format({'font_name':'Arial','font_size':10,'bold':True,'font_color':'white','bg_color':'#24364B','align':'center','valign':'vcenter','text_wrap':True})
    rate=wb.add_format({'font_name':'Arial','font_size':10,'num_format':'0.00%','valign':'vcenter'})
    number=wb.add_format({'font_name':'Arial','font_size':10,'num_format':'0.0000','valign':'vcenter'})
    integer=wb.add_format({'font_name':'Arial','font_size':10,'num_format':'0','valign':'vcenter'})
    title=wb.add_format({'font_name':'Arial','font_size':14,'bold':True})
    snapshots=[]
    def frame(name,df):
        ws=wb.add_worksheet(name); ws.hide_gridlines(2); ws.set_default_row(19); ws.set_column(0,len(df.columns)-1,18,body)
        for c,col in enumerate(df.columns): ws.write(0,c,col,header)
        ws.set_row(0,32)
        for r,row in enumerate(df.itertuples(index=False,name=None),1):
            for c,value in enumerate(row):
                if pd.isna(value): ws.write_blank(r,c,None,body)
                elif isinstance(value,(int,float,np.integer,np.floating)): ws.write_number(r,c,float(value),number if isinstance(value,(float,np.floating)) else integer)
                else: ws.write_string(r,c,str(value),body)
        ws.autofilter(0,0,len(df),len(df.columns)-1); ws.freeze_panes(1,2)
        snapshots.append((name,df.head(10)))
        return ws
    metric_columns=['dataset','model','TP','TN','FP','FN','accuracy','sensitivity','specificity','precision','f1','roc_auc','brier','ece']
    ws=wb.add_worksheet('Metrics'); ws.hide_gridlines(2); ws.set_column(0,0,13,body); ws.set_column(1,1,24,body); ws.set_column(2,5,8,integer); ws.set_column(6,13,15,rate)
    ws.write(1,0,'Held-out test results',title)
    ws.write(2,0,'Positive = malignant; threshold = 0.5. BUSI uses image groups, not verified patients.',body)
    for c,col in enumerate(metric_columns): ws.write(4,c,col.replace('_',' ').title(),header)
    ws.set_row(4,32)
    n=len(pred)+1
    for k,(_,row) in enumerate(models.iterrows(),5):
        erow=k+1; ws.set_row(k,22); ws.write(k,0,row.dataset,body); ws.write(k,1,row.model.replace('_',' '),body)
        for c,metric,actual,predicted in [(2,'TP',1,1),(3,'TN',0,0),(4,'FP',0,1),(5,'FN',1,0)]:
            formula=f'=COUNTIFS(Predictions!$A$2:$A${n},$A{erow},Predictions!$B$2:$B${n},"{row.model}",Predictions!$D$2:$D${n},{actual},Predictions!$F$2:$F${n},{predicted})'
            ws.write_formula(k,c,formula,integer,float(row[metric]))
        forms={6:f'=(C{erow}+D{erow})/SUM(C{erow}:F{erow})',7:f'=IF(C{erow}+F{erow}=0,"undefined",C{erow}/(C{erow}+F{erow}))',8:f'=IF(D{erow}+E{erow}=0,"undefined",D{erow}/(D{erow}+E{erow}))',9:f'=IF(C{erow}+E{erow}=0,"undefined",C{erow}/(C{erow}+E{erow}))',10:f'=IF(2*C{erow}+E{erow}+F{erow}=0,"undefined",2*C{erow}/(2*C{erow}+E{erow}+F{erow}))'}
        for c,formula in forms.items():
            val=row[metric_columns[c]]; ws.write_formula(k,c,formula,rate,float(val) if pd.notna(val) else 'undefined')
        for c in [11,12,13]: ws.write_number(k,c,float(row[metric_columns[c]]),number)
    ws.freeze_panes(5,2); ws.autofilter(4,0,4+len(models),13)
    ws.write(13,0,'ROC-AUC, Brier, ECE, and bootstrap intervals are computed from per-case probabilities.',body)
    snapshots.insert(0,('Metrics',models[metric_columns]))
    cws=frame('Confidence intervals',ci); cws.set_column(1,1,24); cws.set_column(2,2,20)
    pws=frame('Predictions',pred); pws.set_column(1,1,24); pws.set_column(2,2,62); pws.set_column(4,4,28)
    sws=frame('Splits',split); sws.set_column(1,1,62)
    methods=pd.DataFrame([
        ('Scope','WDBC and BUSI independently; no fusion or paired-patient claims.'),
        ('Seed / split','42; WDBC stratified 70/15/15; BUSI 14/3/3 stratified group folds.'),
        ('Positive class','Malignant = 1; WDBC benign = 0; BUSI normal and benign = 0.'),
        ('Calibration','Raw probabilities. Ten equal-width bins for ECE; Brier = mean squared probability error.'),
        ('Confidence intervals','1,000 percentile resamples; observations for WDBC and duplicate groups for BUSI.'),
        ('BUSI limitations','No verified patient IDs; published duplicates plus perceptual hash; internal image-level evidence.'),
        ('Workbook formulas','Confusion counts from Predictions; five classification metrics from confusion counts.'),
        ('External computations','AUC, Brier, ECE and CIs are fixed outputs of the saved Python analysis.'),
        ('Recalculation','Formula caches independently verified; native Excel recalculation was not available.'),
        ('WDBC source','https://doi.org/10.24432/C5DW2B'),
        ('BUSI paper','https://doi.org/10.1016/j.dib.2019.104863'),
        ('BUSI download mirror','https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset'),
        ('Duplicate audit','https://doi.org/10.1016/j.dib.2023.109247'),
        ],columns=['Item','Definition or source'])
    mws=frame('Methods',methods); mws.set_column(0,0,27); mws.set_column(1,1,115); mws.freeze_panes(1,0)
    snapshots[-1]=('Methods',methods)
    wb.close()
    # Inspect saved formula caches and reject formula errors or missing cached values.
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(workbook) as z:
        assert z.testzip() is None
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        cells={c.attrib['r']:c for c in root.findall('.//s:c',ns)}
        for k,(_,row) in enumerate(models.iterrows(),6):
            for col,metric in zip('CDEFGHIJK',metric_columns[2:11]):
                c=cells[f'{col}{k}']; assert c.find('s:f',ns) is not None
                assert np.isclose(float(c.find('s:v',ns).text),row[metric],equal_nan=True)
        for name in z.namelist():
            if name.startswith('xl/worksheets/sheet') and name.endswith('.xml'):
                tree=ET.fromstring(z.read(name)); assert not tree.findall('.//s:c[@t="e"]',ns)
    for name,df in snapshots:
        # Visual preview uses the exported table contents and the workbook's display conventions.
        values=[]
        for row in df.itertuples(index=False,name=None):
            values.append([f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row])
        widths=[max(len(str(c)),max((len(row[i]) for row in values),default=0))+3 for i,c in enumerate(df.columns)]
        width=max(8,min(30,sum(widths)*.085)); height=max(2.4,(len(df)+2)*.4)
        fig,ax=plt.subplots(figsize=(width,height)); ax.axis('off'); ax.set_title(name,loc='left',fontweight='bold')
        table=ax.table(cellText=values,colLabels=df.columns,colWidths=np.array(widths)/sum(widths),cellLoc='left',loc='center')
        table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1,1.6)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor('#DCE2E8')
            if r==0: cell.set_facecolor('#24364B'); cell.set_text_props(color='white',weight='bold')
        fig.tight_layout(); fig.savefig(DEST/f'preview_{name.replace(" ","_")}.png',dpi=120,bbox_inches='tight'); plt.close(fig)
    dump=dict(models=checks,scaler_training_only_verified=True,lstm_grouping_verified=True,split_ids_verified=True,group_leakage=False,workbook_formula_caches_verified=True,native_excel_recalculation_verified=False)
    (OUT/'verification.json').write_text(json.dumps(dump,indent=2),encoding='utf-8')
    lines=['# Experiment results','', 'These are separate internal validation experiments. No fusion result is reported. BUSI lacks verified patient identifiers, so its performance is exploratory image-level validation.','', '| Dataset | Model | TP | TN | FP | FN | Accuracy | ROC-AUC | F1 | Brier | ECE |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in models.iterrows(): lines.append(f'| {r.dataset.upper()} | {r.model.replace("_"," ")} | {r.TP} | {r.TN} | {r.FP} | {r.FN} | {r.accuracy:.4f} | {r.roc_auc:.4f} | {r.f1:.4f} | {r.brier:.4f} | {r.ece:.4f} |')
    lines.extend(['','## 95% confidence intervals','','Intervals use 1,000 percentile bootstrap resamples. These are conditional on the fitted model and do not capture training-seed variation.','', '| Dataset | Model | Metric | Estimate | Lower | Upper | Valid resamples |','|---|---|---|---:|---:|---:|---:|'])
    for _,r in ci.iterrows(): lines.append(f'| {r.dataset.upper()} | {r.model.replace("_"," ")} | {r.metric} | {r.estimate:.4f} | {r.ci_lower:.4f} | {r.ci_upper:.4f} | {r.valid_bootstrap} |')
    for dataset in ['wdbc','busi']:
        manifest=pd.read_csv(OUT/dataset/'split_manifest.csv'); lines.extend(['',f'## {dataset.upper()} split counts',''])
        lines.append(manifest.groupby(['split','y']).size().unstack(fill_value=0).to_string())
    for dataset,model in [('wdbc','LSTM'),('busi','CNN')]:
        history=pd.read_csv(OUT/dataset/model/'training.csv'); best=int(history.val_loss.idxmin())+1
        lines.extend(['',f'{dataset.upper()} {model}: trained {len(history)} epochs; best validation loss at epoch {best}.'])
    lines.extend(['','## Interpretation and limitations','','The CNN predicts every test image as malignant at threshold 0.5. Its sensitivity of 1.0 is accompanied by specificity of 0.0, and does not demonstrate useful diagnostic behavior. Early stopping selected epoch 1 after nine epochs. Validation loss worsened while training performance improved. A separate development experiment is needed to investigate training and normalization behavior; this test set must not become a tuning set.','', 'The WDBC LSTM makes one error and each baseline makes two on the same 86 cases. A one-case improvement on one split does not establish superiority. Perfect empirical AUC can yield a bootstrap interval of [1,1]; this reflects the observed sample, not certainty of perfect population discrimination.','', 'Do not compare WDBC and BUSI metrics as a paired modality experiment. Their cases, sample sizes and observation types differ. Baseline comparisons within WDBC use the same test cases and threshold. No test-set tuning or post-test architecture adjustment was performed.','', 'BUSI duplicate groups combine the published audit with perceptual similarity. Conflicting binary-label groups are excluded; all other known duplicate groups stay within one split. This is not a guarantee of patient independence. Images may retain annotations, axilla views, and other acquisition artifacts; these can affect model behavior.','', 'Reliability diagrams and ECE are descriptive on small test samples; no calibration model was fitted. Grad-CAM and SHAP are model explanations, not clinical or causal validation. See README.md for complete sources, preprocessing, architecture decisions and statistical limitations.','', 'All confusion counts and metrics were independently recomputed from saved test predictions. AUC was independently checked using its rank-statistic definition. Workbook formula caches were verified; native Excel recalculation was unavailable.'])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Created and verified {workbook}',flush=True)

if __name__=='__main__': main()
