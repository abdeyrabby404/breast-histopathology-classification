import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import io, json, threading, time
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
from model import build_classifier
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'run_config.json').read_text())
SIZE=int(CONFIG['image_size'])
THRESHOLD=float(os.getenv('DECISION_THRESHOLD',CONFIG.get('threshold',0.285)))
if not 0<THRESHOLD<1: raise ValueError('Invalid threshold')
NAMES={'efficientnetv2s':20339042,'densenet121':7043650}

def decode(data):
    if not data or len(data)>10*1024**2: raise ValueError('Invalid size')
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in {'JPEG','PNG','WEBP','TIFF'} or im.width*im.height>25_000_000: raise ValueError('Invalid image')
        return np.array(im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.uint8)

def cam(model,batch,target):
    x=tf.convert_to_tensor(batch); head=[]; seen=False
    for layer in model.layers[1:]:
        if layer.name=='backbone':
            A=layer(x,training=False); seen=True
        elif seen: head.append(layer)
        else: x=layer(x,training=False)
    with tf.GradientTape() as tape:
        tape.watch(A); s=A
        for layer in head: s=layer(s,training=False)
        s=s[:,target]
    g=tape.gradient(s,A)
    if g is None: raise RuntimeError('No gradient')
    g=tf.cast(g,tf.float32); A=tf.cast(A,tf.float32)
    second=g*g; third=second*g
    denom=2*second+tf.reduce_sum(A,(1,2),keepdims=True)*third
    denom=tf.where(tf.abs(denom)>1e-8,denom,tf.ones_like(denom))
    w=tf.reduce_sum(second/denom*tf.nn.relu(g),(1,2),keepdims=True)
    c=tf.nn.relu(tf.reduce_sum(w*A,-1)); lo=tf.reduce_min(c,(1,2),keepdims=True); hi=tf.reduce_max(c,(1,2),keepdims=True)
    return tf.image.resize(((c-lo)/(hi-lo+1e-8))[...,None],(SIZE,SIZE))[0,:,:,0].numpy()

class Engine:
    def __init__(self):
        self.lock=threading.Lock(); self.models={}
        tf.keras.utils.set_random_seed(CONFIG['seed'])
        for name,count in NAMES.items():
            path=ROOT/'models'/name/'best.weights.h5'
            if not path.exists(): raise FileNotFoundError(str(path))
            m,_=build_classifier(name,SIZE,CONFIG['dropout'],False)
            if m.count_params()!=count: raise ValueError('Parameter mismatch: '+name)
            m.load_weights(str(path)); m(tf.zeros((1,SIZE,SIZE,3)),training=False)
            self.models[name]=m
    def predict(self,rgb,heatmap=True):
        start=time.perf_counter(); batch=rgb.astype(np.float32)[None]/255.0
        with self.lock:
            probs={k:float(m(batch,training=False).numpy()[0,1]) for k,m in self.models.items()}
            p=sum(probs.values())/2
            if not np.isfinite(p): raise ValueError('Invalid scores')
            target=int(p>=THRESHOLD); overlay=None
            if heatmap:
                c=np.mean([cam(m,batch,target) for m in self.models.values()],axis=0)
                if not np.isfinite(c).all(): raise ValueError('Invalid heatmap')
                if np.ptp(c)>1e-8:
                    c=(c-c.min())/np.ptp(c)
                    # JET approximation, RGB channels
                    jet=np.stack([np.clip(1.5-abs(4*c-k),0,1) for k in (3,2,1)],axis=-1)*255
                    overlay=np.uint8(np.clip(.55*rgb+.45*jet,0,255))
                else: overlay=rgb.copy()
        return dict(label='malignant' if target else 'benign',p=p,score=p if target else 1-p,probs=probs,uncertain=abs(p-THRESHOLD)<=.1+1e-12,overlay=overlay,ms=(time.perf_counter()-start)*1000)
