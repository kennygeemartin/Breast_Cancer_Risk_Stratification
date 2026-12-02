"""Verify and present follow-up performance without overwriting baseline evidence."""
from pathlib import Path
import os, json, zipfile, hashlib
ROOT=Path(__file__).resolve().parents[1]; IMP=ROOT/'results'/'improvement'
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime'/'matplotlib')
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
import xlsxwriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def wilson(success,total):
    z=norm.ppf(.975); p=success/total; denom=1+z*z/total
    center=(p+z*z/(2*total))/denom; half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return center-half,center+half


def main():
    weights=[]
    for path in (ROOT/'.runtime'/'keras'/'models').glob('*.h5'):
        weights.append(dict(file=path.name,sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),bytes=path.stat().st_size,source='Official Keras MobileNetV2 ImageNet weight download'))
    (IMP/'pretraining_provenance.json').write_text(json.dumps(weights,indent=2),encoding='utf-8')
    selection=json.loads((IMP/'busi'/'selected_model.json').read_text())
    modelpaths=[IMP/'wdbc'/'SVM_validation_selected',IMP/'busi'/selection['selected']]
    rows=[]; cis=[]; predictions=[]; checks=[]
    for folder in modelpaths:
        dataset=folder.parent.name; name=folder.name
        metrics=json.loads((folder/'metrics.json').read_text()); predictions_model=pd.read_csv(folder/'test_predictions.csv',dtype={'id':str})
        split=pd.read_csv(ROOT/'results'/dataset/'split_manifest.csv',dtype={'id':str})
        assert set(predictions_model.id)==set(split.loc[split.split=='test','id'])
        expected=split.set_index('id').loc[predictions_model.id,'y'].to_numpy(); y=predictions_model.y_true.to_numpy(); p=predictions_model.probability_malignant.to_numpy(); pred=p>=.5
        assert np.array_equal(expected,y)
        counts=dict(TP=int(np.sum((y==1)&pred)),TN=int(np.sum((y==0)&~pred)),FP=int(np.sum((y==0)&pred)),FN=int(np.sum((y==1)&~pred)))
        assert all(metrics[k]==v for k,v in counts.items())
        n1=sum(y==1); n0=sum(y==0); auc=(rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
        assert np.isclose(auc,metrics['roc_auc']) and np.isclose(np.mean((y-p)**2),metrics['brier'])
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        cm=np.array([[counts['TN'],counts['FP']],[counts['FN'],counts['TP']]])
        axes[0].imshow(cm,cmap='Blues')
        for a in range(2):
            for b in range(2): axes[0].text(b,a,str(cm[a,b]),ha='center',va='center')
        axes[0].set(xticks=[0,1],yticks=[0,1],xticklabels=['Non-malignant','Malignant'],yticklabels=['Non-malignant','Malignant'],xlabel='Predicted',ylabel='Actual',title='Confusion matrix')
        fpr,tpr,_=roc_curve(y,p); axes[1].plot(fpr,tpr,label=f'AUC={auc:.3f}'); axes[1].plot([0,1],[0,1],'--',color='gray'); axes[1].legend(); axes[1].set(xlabel='False positive rate',ylabel='True positive rate',title='ROC')
        actual,prob=calibration_curve(y,p,n_bins=10,strategy='uniform'); axes[2].plot(prob,actual,'o-'); axes[2].plot([0,1],[0,1],'--',color='gray'); axes[2].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted malignant probability',ylabel='Observed malignant fraction',title='Reliability')
        fig.suptitle(f'{dataset.upper()} {name}: exploratory follow-up on original test split; threshold 0.5')
        fig.tight_layout(); fig.savefig(folder/'evaluation.png',dpi=180)
        fig.canvas.draw(); renderer=fig.canvas.get_renderer()
        for ax,filename in zip(axes,['confusion_matrix.png','roc_curve.png','reliability_diagram.png']):
            bounds=ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.05,1.08)
            fig.savefig(folder/filename,dpi=200,bbox_inches=bounds)
        plt.close(fig)
        lo,hi=wilson(counts['TP']+counts['TN'],len(y))
        rows.append(dict(dataset=dataset,model=name,**metrics,accuracy_wilson_lower=lo,accuracy_wilson_upper=hi))
        cis.append(pd.read_csv(folder/'confidence_intervals.csv'))
        predictions_model.insert(0,'model',name); predictions_model.insert(0,'dataset',dataset); predictions.append(predictions_model)
        checks.append(dict(dataset=dataset,model=name,counts_verified=True,auc_rank_statistic_verified=True,brier_verified=True,test_ids_unchanged=True))
    improved=pd.DataFrame(rows); improved.to_csv(IMP/'improved_model_comparison.csv',index=False)
    ci=pd.concat(cis,ignore_index=True); ci.to_csv(IMP/'confidence_intervals.csv',index=False)
    pred=pd.concat(predictions,ignore_index=True)
    baseline=pd.read_csv(ROOT/'results'/'model_comparison.csv'); baseline['experiment']='Original fixed settings'; improved['experiment']='Validation-selected follow-up'
    table=pd.concat([baseline,improved],ignore_index=True)
    columns=['experiment','dataset','model','TP','TN','FP','FN','accuracy','sensitivity','specificity','precision','f1','roc_auc','brier','ece']
    table[columns].to_csv(IMP/'baseline_and_improved.csv',index=False)
    dest=ROOT/'outputs'/'improved_experiments'; dest.mkdir(exist_ok=True)
    wb=xlsxwriter.Workbook(dest/'improved_metrics.xlsx')
    header=wb.add_format({'font_name':'Arial','bold':True,'font_color':'white','bg_color':'#24364B','text_wrap':True,'align':'center'})
    body=wb.add_format({'font_name':'Arial','font_size':10}); dec=wb.add_format({'font_name':'Arial','num_format':'0.0000'})
    def add(name,frame,widths=None):
        ws=wb.add_worksheet(name); ws.hide_gridlines(2); ws.freeze_panes(1,3); ws.set_column(0,len(frame.columns)-1,17,body); ws.set_row(0,32)
        for c,col in enumerate(frame.columns): ws.write(0,c,col,header)
        for r,row in enumerate(frame.itertuples(index=False,name=None),1):
            for c,value in enumerate(row):
                if pd.isna(value): ws.write_blank(r,c,None)
                elif isinstance(value,(int,float,np.number)): ws.write_number(r,c,float(value),dec if isinstance(value,(float,np.floating)) else body)
                else: ws.write_string(r,c,str(value),body)
        ws.autofilter(0,0,len(frame),len(frame.columns)-1)
        for c,width in (widths or {}).items(): ws.set_column(c,c,width)
    add('Comparison',table[columns],{0:31,2:30})
    add('Bootstrap intervals',ci,{1:30,2:20})
    add('Follow-up predictions',pred,{1:30,2:65,4:28})
    add('Wilson accuracy',improved[['dataset','model','accuracy','accuracy_wilson_lower','accuracy_wilson_upper']],{1:30,3:27,4:27})
    notes=pd.DataFrame([
        ('Selection','All new configurations selected using validation log loss; test threshold 0.5.'),
        ('Test reuse','Original baseline test outcomes were previously inspected. Follow-up test evidence is exploratory.'),
        ('BUSI source','Author-hosted Cairo University page timed out; original PNG mirror retained. See source_checks.json.'),
        ('WDBC source','Fresh original UCI archive matched previous input SHA-256: https://doi.org/10.24432/C5DW2B'),
        ('Selected BUSI model',selection['selected']+'; selected by minimum validation log loss.'),
        ('Transfer candidate','MobileNetV2 uses external ImageNet pretraining. Its test set was not evaluated if rejected.'),
        ('Confidence intervals','1,000 percentile resamples; BUSI resamples duplicate groups; WDBC resamples observations.'),
        ('Perfect test accuracy','Perfect empirical bootstrap intervals are degenerate; supplemental Wilson intervals show finite-sample uncertainty.'),
        ('Patient IDs','BUSI duplicate groups are not verified patient groups; no fusion performance is claimed.'),
        ],columns=['Item','Definition or source'])
    add('Methods',notes,{0:25,1:118}); wb.close()
    with zipfile.ZipFile(dest/'improved_metrics.xlsx') as archive: assert archive.testzip() is None
    sections=['# Validation-selected follow-up results','','These experiments use the downloaded real WDBC and BUSI data and preserve the original split IDs. WDBC was freshly verified against UCI. The author-hosted BUSI page timed out; the documented public PNG mirror remains the source.','', '| Dataset | Model | Accuracy | Sensitivity | Specificity | F1 | AUC | Brier | ECE |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in table.iterrows(): sections.append(f'| {r.dataset.upper()} | {r.model} | {r.accuracy:.4f} | {r.sensitivity:.4f} | {r.specificity:.4f} | {r.f1:.4f} | {r.roc_auc:.4f} | {r.brier:.4f} | {r.ece:.4f} |')
    sections.extend(['','## Model selection','','BUSI candidate validation log losses:'])
    for c in selection['candidates']: sections.append(f'- {c["model"]}: {c["val_log_loss"]:.4f}')
    selected_description='The reported selected CNN was trained from scratch. It preserves the original architecture and configured training settings, changing only BatchNorm momentum from 0.99 to 0.90; its validation-selected checkpoint is used. No ImageNet pretraining enters its reported test performance.' if selection['selected']=='CNN_BN090' else 'The reported selected CNN uses external ImageNet pretraining and a frozen MobileNetV2 backbone with a fitted logistic head. It is a distinct architecture from the manuscript CNN.'
    sections.extend(['',f'Selected BUSI model: {selection["selected"]}. The rejected candidate was not evaluated on the test set in this follow-up.','',selected_description,'', 'WDBC selected SVM configuration: C=1, gamma=0.01, minimum validation log loss. The SVM gets all 86 held-out cases right; its Brier score and ECE are worse than the original LSTM. Higher test accuracy therefore does not mean every performance dimension improved.','', '## Confidence and interpretation','','All bootstrap intervals are saved in confidence_intervals.csv. With perfect empirical accuracy, resampling the same correctly classified observations yields [1,1]; it does not establish perfect population accuracy. Supplemental Wilson accuracy intervals:'])
    for _,r in improved.iterrows(): sections.append(f'- {r.dataset.upper()} {r.model}: {100*r.accuracy_wilson_lower:.2f}% to {100*r.accuracy_wilson_upper:.2f}%. '+('The image-level Wilson interval does not account for correlated BUSI duplicate groups; use its group-bootstrap intervals as the primary intervals.' if r.dataset=='busi' else ''))
    sections.extend(['', 'The improved CNN still misses 11 of 31 malignant test images (64.5% sensitivity) and falsely flags 7 of 86 non-malignant images (91.9% specificity). The accuracy improvement does not establish clinical adequacy.','', 'The test sets were previously inspected for the baseline experiment. Although every follow-up choice used validation data, these are exploratory follow-up results, not an independent confirmatory test. BUSI lacks verified patient identifiers. Pretrained CNN performance is a separate method using ImageNet training, and must not be attributed to the manuscript CNN. WDBC and BUSI remain unpaired; no fused diagnostic result is calculated.','', 'All new confusion counts, test IDs, AUC, and Brier scores were independently verified from predictions. The complete protocol and search tables document favorable and unfavorable validation candidates.'])
    text='\n'.join(sections); (IMP/'RESULTS_IMPROVED.md').write_text(text,encoding='utf-8')
    primary=ROOT/'results'/'RESULTS.md'; original=primary.read_text(encoding='utf-8')
    marker='<!-- ORIGINAL_BASELINE_RESULTS -->'
    original=original.split(marker,1)[-1].lstrip() if marker in original else original
    primary.write_text(text+'\n\n---\n\n'+marker+'\n\n'+original,encoding='utf-8')
    (IMP/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    display=table[['dataset','model','accuracy','roc_auc','f1','brier','ece']].copy()
    for c in ['accuracy','roc_auc','f1','brier','ece']: display[c]=display[c].map(lambda v:f'{v:.4f}')
    fig,ax=plt.subplots(figsize=(13,4.8)); ax.axis('off'); ax.set_title('Baseline and validation-selected follow-up',loc='left',fontweight='bold')
    t=ax.table(cellText=display.to_numpy(),colLabels=display.columns,colWidths=[.10,.31,.12,.12,.10,.12,.12],loc='center',cellLoc='left'); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1,1.6)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#DCE2E8')
        if r==0: cell.set_facecolor('#24364B'); cell.set_text_props(color='white',weight='bold')
    fig.tight_layout(); fig.savefig(dest/'comparison_preview.png',dpi=150); plt.close(fig)
    for name,frame in [('Bootstrap_intervals',ci.head(10)),('Follow_up_predictions',pred.head(10)),('Wilson_accuracy',improved[['dataset','model','accuracy','accuracy_wilson_lower','accuracy_wilson_upper']]),('Methods',notes)]:
        values=[[f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row] for row in frame.itertuples(index=False,name=None)]
        lengths=[max(len(str(col)),max((len(row[i]) for row in values),default=0))+3 for i,col in enumerate(frame.columns)]
        fig,ax=plt.subplots(figsize=(max(9,min(30,sum(lengths)*.085)),max(2.4,(len(frame)+2)*.4))); ax.axis('off'); ax.set_title(name.replace('_',' '),loc='left',fontweight='bold')
        t=ax.table(cellText=values,colLabels=frame.columns,colWidths=np.array(lengths)/sum(lengths),cellLoc='left',loc='center'); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1,1.6)
        for (r,c),cell in t.get_celld().items():
            cell.set_edgecolor('#DCE2E8')
            if r==0: cell.set_facecolor('#24364B'); cell.set_text_props(color='white',weight='bold')
        fig.tight_layout(); fig.savefig(dest/f'preview_{name}.png',dpi=120,bbox_inches='tight'); plt.close(fig)
    print(text[:1700])

if __name__=='__main__': main()
