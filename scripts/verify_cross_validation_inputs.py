"""Verify rerun inputs against the downloaded archives and recorded image audit."""
from pathlib import Path
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def main():
    provenance=json.loads((ROOT/'results'/'data_provenance.json').read_text())
    hashes={}
    for row in provenance:
        path=ROOT/'data'/row['file']; digest=sha(path)
        assert digest==row['sha256'],str(path); hashes[row['file']]=digest
    csv=pd.read_csv(ROOT/'data'/'wdbc.csv',dtype={'id':str})
    with zipfile.ZipFile(ROOT/'data'/'wdbc.zip') as archive:
        member=next(n for n in archive.namelist() if n.endswith('wdbc.data'))
        original=pd.read_csv(io.BytesIO(archive.read(member)),header=None,dtype={0:str})
    assert csv.shape==original.shape
    assert np.array_equal(csv.iloc[:,:2].to_numpy(),original.iloc[:,:2].to_numpy())
    assert np.allclose(csv.iloc[:,2:].to_numpy(),original.iloc[:,2:].to_numpy(),rtol=0,atol=0)
    images=pd.read_csv(ROOT/'results'/'busi'/'split_manifest.csv')
    for row in images.itertuples(index=False):
        assert sha(ROOT/'data'/'busi'/row.id)==row.sha256,row.id
    summary=dict(archives=hashes,wdbc_rows=len(csv),wdbc_matches_original_uci_values=True,busi_images_checked=len(images),busi_png_hashes_match_audit=True)
    (ROOT/'results'/'cross_validation'/'input_verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
