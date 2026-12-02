"""Package verified rerun artifacts, excluding raw data and environment caches."""
from pathlib import Path
import hashlib,json,zipfile,os
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime'/'matplotlib')
OUT=ROOT/'outputs'/'cross_validation'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def main():
    verification=json.loads((ROOT/'results'/'cross_validation'/'verification.json').read_text())
    assert verification['completed_models']==110 and verification['metrics_recomputed']
    workbook=OUT/'cross_validation_metrics.xlsx'
    with zipfile.ZipFile(workbook) as archive:
        ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        formulas=[]
        for name in archive.namelist():
            if name.startswith('xl/worksheets/sheet') and name.endswith('.xml'):
                for cell in ET.fromstring(archive.read(name)).findall('.//s:c',ns):
                    if cell.find('s:f',ns) is not None:
                        assert cell.find('s:v',ns) is not None
                        formulas.append(float(cell.find('s:v',ns).text))
        assert len(formulas)==110 and all(0<=v<=1 for v in formulas)
        table=pd.read_csv(ROOT/'results'/'cross_validation'/'repeat_pooled_metrics.csv')
        expected=[row[key] for _,row in table.iterrows() for key in ['accuracy','sensitivity','specificity','precision','f1']]
        assert np.allclose(formulas,expected,rtol=0,atol=1e-12)
        strings=[n.text or '' for n in ET.fromstring(archive.read('xl/sharedStrings.xml')).findall('s:si/s:t',ns)]
        rows=[]
        for xmlrow in ET.fromstring(archive.read('xl/worksheets/sheet1.xml')).findall('s:sheetData/s:row',ns):
            values={}
            for cell in xmlrow.findall('s:c',ns):
                value=cell.find('s:v',ns)
                if value is not None: values[''.join(c for c in cell.attrib['r'] if c.isalpha())]=strings[int(value.text)] if cell.attrib.get('t')=='s' else float(value.text)
            rows.append(values)
        headers=rows[0]; columns=['dataset','model','accuracy_mean','sensitivity_mean','specificity_mean','f1_mean','roc_auc_mean','brier_mean','ece_mean']
        columns=[next(k for k,v in headers.items() if v==name) for name in columns]
        cells=[[str(row.get(k,'')) if k in columns[:2] else f'{row[k]:.4f}' for k in columns] for row in rows[1:]]
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(16,4)); ax.axis('off')
        ax.set_title('Workbook overall-sheet preview: WDBC repeat means; BUSI pooled estimates',pad=12)
        preview=ax.table(cellText=cells,colLabels=['Dataset','Model','Accuracy','Sensitivity','Specificity','F1','AUC','Brier','ECE'],loc='center',cellLoc='center',colWidths=[.07,.22]+[.10]*7)
        preview.auto_set_font_size(False); preview.set_fontsize(10); preview.scale(1,1.65)
        for (i,j),cell in preview.get_celld().items():
            if i==0: cell.set_facecolor('#17365D'); cell.get_text().set_color('white')
            else: cell.set_facecolor('#F0F4F8' if i%2 else 'white')
        fig.tight_layout(); fig.savefig(OUT/'workbook_preview.png',dpi=150,bbox_inches='tight'); plt.close(fig)
    paths=list((ROOT/'results'/'cross_validation').rglob('*'))
    paths += [ROOT/'results'/'RESULTS.md',ROOT/'results'/'data_provenance.json',ROOT/'results'/'environment.json',ROOT/'results'/'busi'/'image_audit.csv',ROOT/'results'/'busi'/'duplicate_candidates.csv',ROOT/'results'/'busi'/'audit_summary.json',ROOT/'results'/'improvement'/'source_checks.json',ROOT/'README.md',ROOT/'requirements-lock.txt',ROOT/'scripts'/'run_cross_validation.py',ROOT/'scripts'/'report_cross_validation.py',ROOT/'scripts'/'package_cross_validation.py',ROOT/'scripts'/'run_experiments.py',workbook]
    paths += [ROOT/'scripts'/'explain_cross_validation.py',ROOT/'scripts'/'verify_cross_validation_inputs.py',ROOT/'results'/'busi'/'split_manifest.csv',ROOT/'results'/'history'/'single_split_results.md']
    paths += [OUT/'workbook_preview.png', ROOT/'scripts'/'evaluate_xai.py']
    paths=sorted(set(p for p in paths if p.is_file()))
    manifest=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]
    manifest_path=OUT/'artifact_manifest.json'; manifest_path.write_text(json.dumps(manifest,indent=2))
    target=OUT/'cross_validation_results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in paths+[manifest_path]: archive.write(path,path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for item in manifest: assert hashlib.sha256(archive.read(item['path'])).hexdigest()==item['sha256']
    print(json.dumps(dict(files=len(paths)+1,bytes=target.stat().st_size,sha256=sha(target),workbook_formula_caches_checked=len(formulas)),indent=2))
if __name__=='__main__': main()
