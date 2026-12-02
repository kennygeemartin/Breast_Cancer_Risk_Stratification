"""Regenerate saved-case Grad-CAM figures; never refit the CNN."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime'/'matplotlib')
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)
folder=ROOT/'results'/'busi'/'CNN'
selected=json.loads((folder/'gradcam_selection.json').read_text())
model=tf.keras.models.load_model(folder/'model.keras')
grad=tf.keras.Model(model.inputs,[model.get_layer('conv_256').output,model.output])
fig,axes=plt.subplots(len(selected),2,figsize=(8,3.6*len(selected)),squeeze=False)
maps=[]
for row,item in enumerate(selected):
    image=cv2.imread(str(ROOT/'data'/'busi'/item['id']),cv2.IMREAD_GRAYSCALE)
    image=cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA).astype('float32')/255.
    sample=image[None,...,None]
    with tf.GradientTape() as tape:
        conv,prob=grad([sample],training=False); score=prob[:,0]
    gradients=tape.gradient(score,conv)
    weights=tf.reduce_mean(gradients,axis=(0,1,2))
    positive=tf.nn.relu(tf.reduce_sum(conv[0]*weights,axis=-1)).numpy()
    maximum=float(positive.max()); heat=positive/maximum if maximum>0 else positive
    heat=cv2.resize(heat,(128,128)); maps.append(heat)
    item['positive_activation_max']=maximum
    item['gradcam_status']='positive activation' if maximum>0 else 'no positive activation after ReLU'
    assert abs(float(prob.numpy().ravel()[0])-item['probability'])<1e-6
    for ax in axes[row]: ax.imshow(image,cmap='gray'); ax.axis('off')
    axes[row,0].set_title(f'True={item["y"]}; p(M)={item["probability"]:.3f}')
    if maximum>0:
        axes[row,1].imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1)
        axes[row,1].set_title('Grad-CAM: malignant output')
    else: axes[row,1].set_title('No positive Grad-CAM activation')
fig.tight_layout(); fig.savefig(folder/'gradcam_examples.png',dpi=180); plt.close(fig)
np.savez(folder/'gradcam_maps.npz',heatmaps=np.array(maps),ids=np.array([s['id'] for s in selected]))
(folder/'gradcam_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
print(json.dumps(selected,indent=2))
