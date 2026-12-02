from pathlib import Path
import requests, hashlib, json
root=Path(__file__).resolve().parents[1]
out=root/'results'/'improvement'; out.mkdir(exist_ok=True)
urls=['https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip','https://scholar.cu.edu.eg/?q=afahmy/pages/dataset','https://www.scholar.cu.edu.eg/?q=afahmy/pages/dataset']
rows=[]
for i,url in enumerate(urls):
    try:
        response=requests.get(url,timeout=25)
        row=dict(url=url,status=response.status_code,final_url=response.url,bytes=len(response.content),sha256=hashlib.sha256(response.content).hexdigest())
        (out/f'source_{i}.bin').write_bytes(response.content)
        if i==0:
            row['matches_previous_uci_archive']=row['sha256']==hashlib.sha256((root/'data'/'wdbc.zip').read_bytes()).hexdigest()
        rows.append(row)
    except Exception as e: rows.append(dict(url=url,error=str(e)))
(out/'source_checks.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
