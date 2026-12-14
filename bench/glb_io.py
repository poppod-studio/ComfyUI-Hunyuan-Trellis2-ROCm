"""Minimal GLB reader (positions, faces, UVs, base-color texture) for the bench scripts. numpy + Pillow only."""
import json, struct, io
import numpy as np
from PIL import Image
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}
def load(path):
    b=open(path,'rb').read(); off=12; js=None; bin_=None
    while off<len(b):
        ln,typ=struct.unpack_from('<II',b,off); data=b[off+8:off+8+ln]; off+=8+ln
        if typ==0x4E4F534A: js=json.loads(data)
        else: bin_=data
    def acc(i):
        a=js['accessors'][i]; bv=js['bufferViews'][a['bufferView']]; dt=CT[a['componentType']]; n=NC[a['type']]
        start=bv.get('byteOffset',0)+a.get('byteOffset',0); cnt=a['count']
        stride=bv.get('byteStride',0) or np.dtype(dt).itemsize*n
        raw=np.frombuffer(bin_,dtype=np.uint8,count=stride*(cnt-1)+np.dtype(dt).itemsize*n,offset=start)
        arr=np.lib.stride_tricks.as_strided(raw.view(dt) if stride==np.dtype(dt).itemsize*n else np.frombuffer(bin_,dt,cnt*n,start),shape=(cnt,n)) if stride==np.dtype(dt).itemsize*n else np.array([np.frombuffer(bin_,dt,n,start+k*stride) for k in range(cnt)])
        return np.array(arr).reshape(cnt,n)
    prim=js['meshes'][0]['primitives'][0]
    V=acc(prim['attributes']['POSITION']).astype(np.float64); F=acc(prim['indices']).reshape(-1,3).astype(np.int64)
    UV=acc(prim['attributes']['TEXCOORD_0']) if 'TEXCOORD_0' in prim['attributes'] else None
    tex=None
    try:
        m=js['materials'][prim['material']]; ti=m['pbrMetallicRoughness']['baseColorTexture']['index']
        img=js['images'][js['textures'][ti]['source']]; bv=js['bufferViews'][img['bufferView']]
        tex=np.asarray(Image.open(io.BytesIO(bin_[bv.get('byteOffset',0):bv.get('byteOffset',0)+bv['byteLength']])).convert('RGB'))/255.0
    except Exception: pass
    return V,F,UV,tex


def rotY(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
