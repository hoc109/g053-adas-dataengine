"""CPU inference for G053. No PyTorch or remote inference service required."""
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
NAMES = ('pedestrian','car','truck','bus','traffic sign')
LABELS = ('Người đi bộ','Ô tô','Xe tải','Xe buýt','Biển báo')
SHORT = ('Person','Car','Truck','Bus','Sign')
COLORS = [(43,249,187),(88,193,255),(226,140,252),(255,153,116),(255,219,75)]
cv2.setNumThreads(1)


def session(name):
    assert name in ('m0','r3')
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


def draw(rgb, boxes, gt=(), text=True):
    h,w = rgb.shape[:2]
    f = min(1.0,1440/max(h,w))
    im = cv2.resize(rgb,(max(1,round(w*f)),max(1,round(h*f)))) if f<1 else rgb.copy()
    unit = max(1,round(im.shape[1]/530))
    font = max(.32,min(.63,im.shape[1]/1830))
    for *coord,cls in gt:
        x,y,x2,y2 = np.rint(np.array(coord)*f).astype(int)
        for a in range(x,x2,11):
            for b in (y,y2):
                cv2.line(im,(a,b),(min(x2,a+6),b),(255,255,255),unit)
        for b in range(y,y2,11):
            for a in (x,x2):
                cv2.line(im,(a,b),(a,min(y2,b+6)),(255,255,255),unit)
    for x,y,x2,y2,conf,cls in reversed(boxes):
        cls=int(cls)
        color=COLORS[cls]
        x,y,x2,y2 = np.rint(np.array([x,y,x2,y2])*f).astype(int)
        cv2.rectangle(im,(x,y),(x2,y2),color,unit,cv2.LINE_AA)
        if not text: continue
        caption=f'{SHORT[cls]} {conf:.2f}'
        (tw,th),bl=cv2.getTextSize(caption,cv2.FONT_HERSHEY_SIMPLEX,font,1)
        left=max(0,min(x,im.shape[1]-tw-10))
        bottom=y-2 if y>th+bl+8 else y+th+bl+6
        cv2.rectangle(im,(left,bottom-th-bl-6),(left+tw+8,bottom),color,-1)
        cv2.putText(im,caption,(left+4,bottom-bl-2),cv2.FONT_HERSHEY_SIMPLEX,font,(8,30,41),1,cv2.LINE_AA)
    return im


def cvat(items):
    """CVAT for images 1.1: use the actual dimensions of each submitted image."""
    tree=ET.Element('annotations')
    ET.SubElement(tree,'version').text='1.1'
    task=ET.SubElement(ET.SubElement(tree,'meta'),'task')
    for k,v in [('name','G053_review'),('size',str(len(items))),('mode','annotation')]:
        ET.SubElement(task,k).text=v
    labels=ET.SubElement(task,'labels')
    for name in NAMES:
        lab=ET.SubElement(labels,'label')
        ET.SubElement(lab,'name').text=name
        attrs=ET.SubElement(lab,'attributes')
        attr=ET.SubElement(attrs,'attribute')
        for k,v in [('name','confidence'),('mutable','False'),('input_type','text'),('default_value',''),('values','')]:
            ET.SubElement(attr,k).text=v
    for i,(name,w,h,boxes) in enumerate(items):
        img=ET.SubElement(tree,'image',id=str(i),name=name,width=str(w),height=str(h))
        for x1,y1,x2,y2,cf,cls in boxes:
            el=ET.SubElement(img,'box',label=NAMES[int(cls)],source='auto',occluded='0',xtl=f'{x1:.2f}',
                  ytl=f'{y1:.2f}',xbr=f'{x2:.2f}',ybr=f'{y2:.2f}',z_order='0')
            ET.SubElement(el,'attribute',name='confidence').text=f'{cf:.4f}'
    ET.indent(tree)
    return ET.tostring(tree,encoding='utf-8',xml_declaration=True)
