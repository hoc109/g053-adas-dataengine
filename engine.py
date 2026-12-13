"""CPU inference for G053. No PyTorch or remote inference service required."""
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
NAMES = ('pedestrian','car','truck','bus','traffic sign')
cv2.setNumThreads(1)


def session(name):
    if name not in ('m0','e0','e1','e2','e3','e4','e5','r2','r3'):
        raise ValueError('Mô hình không có trong danh sách.')
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.enable_cpu_mem_arena = False
    opt.enable_mem_pattern = False
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(ROOT / 'models' / (name+'.onnx')), sess_options=opt,
                                providers=['CPUExecutionProvider'])


def prepare(rgb, side):
    """Match Ultralytics rect=True letterbox: stride 32 and aspect ratio preserved."""
    h,w = rgb.shape[:2]
    r = side / max(h,w)
    sw,sh = round(w*r),round(h*r)
    if min(sw,sh) < 2:
        raise ValueError('Ảnh quá hẹp. Hãy dùng ảnh đường phố có tỉ lệ thông thường.')
    dx,dy = (-sw)%32,(-sh)%32
    letter = cv2.copyMakeBorder(cv2.resize(rgb,(sw,sh), interpolation=cv2.INTER_LINEAR),
        dy//2,dy-dy//2,dx//2,dx-dx//2,cv2.BORDER_CONSTANT,value=(114,114,114))
    arr = np.ascontiguousarray(letter.transpose(2,0,1)[None], dtype=np.float32)
    arr *= 1/255
    return arr,(w,h,r,dx//2,dy//2)


def decode(output, geo):
    w,h,r,dx,dy = geo
    preds = output[0].T
    ids = np.argmax(preds[:,4:],axis=1)
    scores = preds[np.arange(len(ids)),ids+4]
    kept = np.flatnonzero(scores > 0.10)
    if not len(kept):
        return np.empty((0,6),dtype=np.float32)
    scores,ids = scores[kept],ids[kept]
    xywh = preds[kept,:4].copy()
    xywh[:,:2] -= xywh[:,2:] / 2
    # Per-class NMS, as in the original model.
    sel = []
    for label in np.unique(ids):
        group = np.flatnonzero(ids==label)
        pos = cv2.dnn.NMSBoxes(xywh[group].tolist(),scores[group].tolist(),0.10,0.50)
        for idx in np.asarray(pos).reshape(-1):
            sel.append(group[idx])
    sel = sorted(sel,key=lambda j:-scores[j])[:300]
    coords = xywh[sel]
    coords[:,2:] += coords[:,:2]
    coords[:,[0,2]] = ((coords[:,[0,2]]-dx)/r).clip(0,w)
    coords[:,[1,3]] = ((coords[:,[1,3]]-dy)/r).clip(0,h)
    return np.column_stack((coords,scores[sel],ids[sel])).astype(np.float32)


def infer_pair(rgb, sessions, side=960):
    arr,geo = prepare(rgb,side)
    result = []
    for net in sessions:
        start = time.perf_counter()
        pred = net.run(None,{net.get_inputs()[0].name:arr})[0]
        result.append((decode(pred,geo),round(1000*(time.perf_counter()-start))))
    return result
