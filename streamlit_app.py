"""Public UI for the private G053 deployment. Run with streamlit run streamlit_app.py."""
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from threading import Lock

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from engine import LABELS, NAMES, ROOT, cvat, draw, infer_pair, session

st.set_page_config(page_title="G053 · ADAS-DataEngine", page_icon="🚦", layout="wide", initial_sidebar_state="collapsed")
st.html("""
<style>
.stMainBlockContainer { padding-top: 2.35rem; padding-bottom: 2rem; max-width: 1470px }
.g-hero { padding: 21px 28px; border-radius: 17px; display:flex; gap:1rem; flex-wrap:wrap;
justify-content:space-between; align-items:center; color:white; background:linear-gradient(115deg,#081e30 18%,#0a3341 77%,#074e4d) }
.g-hero h1{font-size:clamp(23px,2.35vw,36px);padding:0;line-height:1.18;letter-spacing:-1px;color:#fff;margin:5px 0}
.g-tag{font-size:11px;letter-spacing:1.9px;font-weight:750;color:#7df0cf}
.g-hero .desc{color:#d3e7ed;font-size:14px;line-height:1.55}
.g-stat{display:flex;gap:23px;align-items:center}
.g-stat span{font-size:12px;color:#bddada;display:block}
.g-stat b{font-size:clamp(22px,2vw,29px);line-height:1.35}
.g-lab{display:flex;align-items:center;justify-content:space-between;gap:5px;border-left:4px solid #426381;
background:#eff4f8;padding:9px 14px;border-radius:0 8px 8px 0;font-size:15px;flex-wrap:wrap;font-weight:600}
.g-lab.mint {border-color:#00866c;background:#e4f6ee;color:#005b4b}
.g-lab small{font-size:13px;font-weight:500}
.g-note {padding:13px 17px;background:#eaf5f5;border-radius:10px;color:#123d48;font-size:15px;line-height:1.6}
[data-testid="stImage"] img{border-radius:10px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:1.25rem}
[data-testid="stTabs"] [data-baseweb="tab"] p{font-size:.96rem;font-weight:600}
[data-testid="stMetricValue"]{font-size:1.58rem}
@media(max-width:680px){.g-hero{padding:16px}.g-stat{gap:12px}.g-stat span{font-size:10px}.stMainBlockContainer{padding-left:1rem;padding-right:1rem}}
</style>
<div class="g-hero"><div><div class="g-tag">G053 &nbsp; / &nbsp; NOVATION ASSIST</div>
<h1>ADAS-DataEngine</h1><div class="desc">Phát hiện vật thể giao thông bằng YOLO26m · Tinh chỉnh trên ảnh khó</div></div>
<div class="g-stat"><div><span>Ảnh đánh giá</span><b>9.972</b></div>
<div><span>mAP@50 · M0</span><b>71,85%</b></div>
<div><span>mAP@50 · R3</span><b style="color:#83f5cb">73,66%</b></div></div></div>
""")
DATA = ROOT/'data'
ASSETS = ROOT/'assets'
SAMPLES = json.loads((DATA/'examples.json').read_text(encoding='utf-8'))
REF = json.loads((DATA/'reference.json').read_text(encoding='utf-8'))
MODELS = {'M0 · Ban đầu':'baseline', 'R1 · Chọn ảnh khó':'R1_E2_hard100', 'R2 · Vòng 2':'R2_R2_mix70_4k', 'R3 · Vòng 3':'R3_R3_mix70_4k'}


def table(name):
    return pd.read_csv(DATA/(name+'.csv'))


def figure(asset,caption=None):
    st.image(str(ASSETS/asset),caption=caption,width='stretch')


def note(text):
    st.html(f'<div class="g-note">{text}</div>')


@st.cache_resource(show_spinner=False)
def resources():
    # Share the models only, never the submitted images. Limit CPU and peak RAM.
    return Lock(), (session('m0'), session('r3'))


def predict(rgb,side=960):
    lock,sessions=resources()
    with lock:
        return infer_pair(rgb,sessions,side)


def load_rgb(source):
    with Image.open(source) as im:
        if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>16_000_000 or min(im.size)<24 or max(im.size)>12*min(im.size):
            raise ValueError("unsupported dimensions or format")
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def example(i):
    item=SAMPLES[i]
    rgb=load_rgb(ROOT/'examples'/item['name'])
    return rgb,[(np.array(p,dtype='float32').reshape(-1,6),None) for p in item['preds']]


def analyze(rgb,name,gt,raw,label,thr,draw_gt,show_text):
    filtered=[box[box[:,4] > thr] for box,_ in raw]
    ref=np.array([int(b[-1]) for b in gt],dtype=int)
    left,right=st.columns(2)
    for i,col in enumerate((left,right)):
        timing=raw[i][1]
        info=f'{len(filtered[i])} dự đoán' + (f' · {timing} ms' if timing is not None else '')
        col.html(f"""<div class="g-lab {'mint' if i else ''}"><span>{('M0 · Mô hình ban đầu','R3 · Sau tinh chỉnh')[i]}</span><small>{info}</small></div>""")
        col.image(draw(rgb,filtered[i],gt if draw_gt else [],text=show_text),width='stretch')
    st.caption(label + ('  ·  Khung trắng nét đứt là nhãn gốc.' if draw_gt else '') + '  ·  Mở rộng ảnh để xem chi tiết.')
    if name=='ba9f23d8-741fa7f7.jpg' and len(gt)>0 and abs(thr-.30)<1e-6:
        note('<b>Quan sát bên phải ảnh.</b> Ở ngưỡng 0,30, R3 phát hiện cả hai người đi bộ mà M0 bỏ sót. Kiểm tra thêm ca đêm có tuyết để xem khi nào R3 nhận diện kém hơn.')
    if name=='b2c7d048-fdd059eb.jpg' and len(gt)>0 and abs(thr-.30)<1e-6:
        note('<b>Phản ví dụ.</b> Ở ngưỡng 0,30, R3 bỏ sót một người đi bộ mà M0 đã phát hiện. Điểm trung bình cao hơn vẫn có thể đi kèm lỗi mới.')
    if not any(len(b) for b in filtered):
        st.info('Không có vật thể vượt ngưỡng này. Hãy thử giảm ngưỡng tin cậy.')
    counts={'Đối tượng':LABELS}
    if len(gt): counts['Nhãn gốc']=np.bincount(ref,minlength=5)
    for tag,b in zip(('M0','R3'),filtered):
        counts[tag]=np.bincount(b[:,5].astype(int),minlength=5)
    counts['R3 − M0']=counts['R3']-counts['M0']
    a,b=st.columns([1.2,1],gap='large')
    with a:
        st.markdown('#### Số vật thể theo lớp')
        st.dataframe(pd.DataFrame(counts),hide_index=True,width='stretch')
        st.caption('Số khung phát hiện có thể gồm cả báo sai. Cần đối chiếu từng vị trí để xác nhận.')
    with b:
        st.markdown('#### Ưu tiên rà soát nhãn')
        box=raw[1][0]
        c=box[:,4]
        unc=float((np.array(REF['weights'])[box[:,5].astype(int)]*4*c*(1-c)).sum()/np.sqrt(max(1,np.sum(c>=.30))))
        brightness=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).mean()
        z=(brightness-REF['br_mean'])/REF['br_std']
        u,v=st.columns(2)
        u.metric('Bất định E5',f'{unc:.2f}')
        v.metric('Độ sáng / 255',f'{brightness:.1f}')
        st.caption(f'E5 cao gợi ý nên kiểm tra nhãn. Điểm dùng hai ngưỡng cố định 0,10 và 0,30. Độ sáng lệch {z:+.2f} độ lệch chuẩn so với mẫu 200 ảnh huấn luyện.')
        if len(filtered[1]):
            h,w=rgb.shape[:2]
            st.download_button('Tải dự đoán R3 · CVAT XML',cvat([(name,w,h,filtered[1])]),'g053_r3_cvat.xml','application/xml',on_click='ignore')
    with st.expander('Tọa độ khung và độ tin cậy'):
        rows=[]
        for tag,boxes in zip(('M0','R3'),filtered):
            for x,y,x2,y2,conf,cls in boxes:
                rows.append([tag,LABELS[int(cls)],round(float(conf),4),*[round(float(v),1) for v in (x,y,x2,y2)]])
        st.dataframe(pd.DataFrame(rows,columns=['Mô hình','Lớp','Tin cậy','x₁','y₁','x₂','y₂']),hide_index=True,width='stretch')


def lab():
    src,slider,labels=st.columns([1.18,1,1.04],gap='medium')
    own=src.radio('Nguồn ảnh',['Ảnh mẫu','Tải ảnh của bạn'],horizontal=True)=='Tải ảnh của bạn'
    thr=slider.slider('Ngưỡng tin cậy',.1,.9,.30,.05)
    view=labels.selectbox('Hiển thị',['Khung và nhãn','Chỉ khung'] if own else ['Khung và nhãn','So với nhãn gốc','Chỉ khung'])
    if own:
        up=st.file_uploader('Ảnh đường phố · JPG, PNG hoặc WebP · tối đa 10 MB, 16 megapixel',type=['jpg','jpeg','png','webp'],max_upload_size=10)
        st.caption('Ảnh được xử lý trên máy chủ Streamlit. Dùng ảnh bạn có quyền chia sẻ và tránh thông tin cá nhân.')
        if up is None:
            st.session_state.pop('latest',None)
            return
        try:
            rgb=load_rgb(io.BytesIO(up.getvalue()))
        except (ValueError, OSError, Image.DecompressionBombError, SyntaxError):
            st.warning('Không đọc được ảnh. Hãy dùng ảnh JPG, PNG hoặc WebP còn nguyên vẹn, tối đa 16 megapixel.')
            return
        name=Path(up.name).name
        gt=[]
        key=hashlib.sha256(up.getvalue()).hexdigest()
        run=True
    else:
        col,btn=st.columns([3,1],vertical_alignment='bottom')
        i=col.selectbox('Tình huống từ BDD100K',range(len(SAMPLES)),format_func=lambda k:SAMPLES[k]['title'])
        item=SAMPLES[i]
        name,gt=item['name'],item['gt']
        rgb,raw=example(i)
        key='demo/'+name
        run=btn.button('Chạy lại hai mô hình',type='primary',width='stretch')
    if run and (not own or st.session_state.get('latest',(None,))[0]!=key):
        with st.spinner('Đang chạy M0 và R3 trên CPU…'):
            st.session_state.latest=(key,predict(rgb))
    if st.session_state.get('latest',(None,))[0]==key:
        raw=st.session_state.latest[1]
    label='Kết quả chạy trực tiếp · ONNX Runtime trên CPU' if raw[0][1] is not None else 'Dự đoán ONNX đã tính sẵn cho ảnh mẫu'
    analyze(rgb,name,gt,raw,label,thr,view=='So với nhãn gốc',view!='Chỉ khung')


def overview():
    st.subheader('Nếu chỉ có thêm 2.000 ảnh, nên chọn ảnh nào?')
    note('Khi dùng cùng ngân sách và lịch huấn luyện vòng 1, chọn ảnh khó đạt <b>72,79%</b> mAP@50. Chọn ngẫu nhiên đạt <b>72,17%</b>. Chênh lệch tính trên số liệu gốc là <b>+0,63 điểm phần trăm</b>.')
    a,b=st.columns(2)
    a.image(str(ASSETS/'loop_overview.jpg'),width='stretch')
    b.image(str(ASSETS/'loop_steps.jpg'),width='stretch')
    st.markdown('#### 41.972 ảnh, bốn tập dữ liệu')
    sp=table('splits')
    rows=[]
    for k,desc in zip(('base','pool','dev','test'),('Huấn luyện M0','Chọn thêm ảnh','Theo dõi mô hình','Đánh giá kết quả')):
        part=sp[sp.split==k]
        def pick(g,key=None):
            sub=part[part.group==g]
            return sub.value.iloc[0] if key is None else sub[sub.key==key].value.iloc[0]
        rows.append([f'D_{k}',desc,int(pick('n_images')),f"{100*pick('timeofday','night'):.1f}%",f"{100*pick('share','has_rare'):.1f}%"])
    st.dataframe(pd.DataFrame(rows,columns=['Tập','Vai trò','Số ảnh','Ban đêm','Có xe tải hoặc buýt']),hide_index=True,width='stretch')
    st.markdown('#### Độ chính xác theo điều kiện giao thông')
    col,metric=st.columns(2)
    key=MODELS[col.selectbox('Mô hình',list(MODELS),index=3,key='model_slices')]
    m=metric.radio('Chỉ số',['mAP50','mAP','recall'],horizontal=True,format_func=lambda s:{'mAP50':'mAP@50','mAP':'mAP@50:95','recall':'Recall'}[s])
    frame=table('timeofday_weather_matrix')
    pivot=frame.pivot(index='timeofday',columns='weather',values=f'{m}_{key}').reindex(['daytime','dawn/dusk','night'])
    pivot.index=['Ban ngày','Chạng vạng','Ban đêm']
    pivot=pivot.rename(columns={'clear':'Quang','partly cloudy':'Ít mây','overcast':'Nhiều mây','rainy':'Mưa','snowy':'Tuyết'})
    st.dataframe(pivot.round(2),width='stretch')
    st.caption('Số liệu tính theo %. Ô trống là nhóm thiếu dữ liệu để báo cáo.')
    with st.expander('Recall theo kích thước và mức độ che khuất'):
        d=table('condition_attribute_matrix')
        st.dataframe(d[['condition','attribute','n_boxes','recall_baseline','recall_'+key] if key!='baseline' else ['condition','attribute','n_boxes','recall_baseline']],hide_index=True,width='stretch')
    with st.expander('Tỉ lệ trong tập huấn luyện và khả năng phát hiện'):
        st.dataframe(table('recall_vs_train_share'),hide_index=True,width='stretch')


def experiments():
    st.subheader('Các vòng tinh chỉnh trên cùng 9.972 ảnh đánh giá')
    note('<b>R3 đạt điểm tổng thể cao nhất. R2 đạt cả ba tiêu chí kiểm định.</b> Trên 2.864 ảnh thông thường, R3 giảm 0,05014 điểm phần trăm so với R2, vượt giới hạn giảm 0,05 điểm. Khoảng tin cậy chứa 0 nên chưa thể kết luận mức giảm có ý nghĩa thống kê.')
    df=table('plasticity_stability_gate')
    cols=['label','primary_all','primary_test_hard','primary_test_normal','primary_night','delta_all','release_gate']
    report=df[cols].copy()
    report.columns=['Thí nghiệm','Tổng thể','Cảnh khó','Cảnh thường','Ban đêm','Δ so với M0','Kiểm định']
    st.dataframe(report,hide_index=True,width='stretch')
    st.caption('mAP@50 tính theo %. Δ theo điểm phần trăm. PASS yêu cầu cận dưới khoảng tin cậy tổng thể dương, cải thiện cảnh khó và giữ mức suy giảm cảnh thường trong giới hạn.')
    st.markdown('#### Khoảng tin cậy 95% · Bootstrap ghép cặp')
    conf=table('bootstrap')
    ca,cb=st.columns(2)
    subset=ca.selectbox('Nhóm ảnh',['all','test_hard','test_normal'],format_func=lambda s:{'all':'Toàn bộ','test_hard':'Cảnh khó','test_normal':'Cảnh thường'}[s])
    block=conf[conf.slice==subset]
    comp=cb.selectbox('Mô hình tham chiếu',list(dict.fromkeys(block.reference)),index=0)
    block=block[block.reference==comp].copy()
    block[['delta','ci_low','ci_high']]*=100
    block=block[['exp','n_images','delta','ci_low','ci_high','n_boot']].round(5)
    block.columns=['Mô hình','Ảnh','Δ mAP@50','Cận dưới','Cận trên','Lần lặp']
    st.dataframe(block,hide_index=True,width='stretch')
    st.caption('Chênh lệch và hai cận tính theo điểm phần trăm. Kết quả đo từ một lần khởi tạo. Cần đánh giá thêm trên dữ liệu mới trước khi ứng dụng ngoài nghiên cứu.')
    with st.expander('Đối chiếu trên tập D_dev, từng lớp và từng lát cắt'):
        st.dataframe(table('dev_validation_gate'),width='stretch',hide_index=True)
        st.dataframe(table('vru_metrics'),width='stretch',hide_index=True)
        res=table('results')
        tag=st.selectbox('Điều kiện',res.slice.unique())
        st.dataframe(res.loc[res.slice==tag],width='stretch',hide_index=True)
    with st.expander('Sơ đồ thí nghiệm và biểu đồ gốc'):
        valid=[x.name for x in ASSETS.glob('*.png')]
        fig=st.selectbox('Biểu đồ',['kich_ban_vong1_den_vong3.png']+sorted(x for x in valid if x[0].isdigit()))
        figure(fig)


def audit():
    err=table('error_breakdown_comparison')
    st.subheader('Giảm báo sai, tăng bỏ sót')
    a,b,c=st.columns(3)
    a.metric('Báo sai · R3', '13.639','−1.638 so với M0',delta_color='inverse')
    b.metric('Bỏ sót · R3','29.011','+548 so với M0',delta_color='inverse')
    c.metric('Người đi bộ bị bỏ sót thêm','57','244 mất − 187 tìm lại',delta_color='off')
    st.caption('Toàn bộ D_test ở ngưỡng tin cậy 0,30. Việc tăng mAP không đảm bảo giảm đồng thời từng loại lỗi.')
    st.markdown('#### Ma trận nhầm lẫn theo lớp')
    key=MODELS[st.selectbox('Mô hình',list(MODELS),index=3,key='model_err')]
    matrix=table('confusion_matrix_'+key)
    matrix.columns=['Nhãn gốc','Số vật',*LABELS,'Bỏ sót']
    matrix['Nhãn gốc']=LABELS
    st.dataframe(matrix,hide_index=True,width='stretch')
    st.caption('Mỗi hàng là một lớp thực tế. Các cột dự đoán và bỏ sót thể hiện tỉ lệ phần trăm.')
    with st.expander('Phân rã lỗi và phân tích TIDE trên M0'):
        st.dataframe(err,width='stretch',hide_index=True)
        st.dataframe(table('tide_oracle_baseline'),width='stretch',hide_index=True)
    st.markdown('#### Kiểm tra ảnh khó trong tập chọn mẫu')
    rev=table('review')
    idx=st.selectbox('Thứ hạng theo điểm khó',list(rev.index),format_func=lambda i:f"#{i+1:02d}  ·  {rev.loc[i,'name']}  ·  {rev.loc[i,'timeofday']}")
    item=rev.loc[idx]
    figure(f"{idx+1:04d}_{item['name']}",f"Điểm khó {item.hard_score:.2f}  ·  {item.n_fn} bỏ sót  ·  {item.n_fp} báo sai  ·  {item.n_boxes} nhãn gốc")
    st.caption('Xanh lá là dự đoán đúng, vàng là bỏ sót, đỏ là báo sai và cam là nhầm lớp. Đây là các ứng viên để rà soát thủ công.')
    st.markdown('#### Xuất ứng viên nghi thiếu nhãn sang CVAT')
    a,b=st.columns(2)
    minimum=a.slider('Độ tin cậy tối thiểu',.55,.95,.80,.01)
    top=b.slider('Số ảnh tối đa',5,100,20,5)
    hc=table('highconf_fp_candidates')
    sub=hc[hc.conf>=minimum]
    files=sub.groupby('name').size().sort_values(ascending=False).head(top).index
    st.caption(f'{len(sub):,} khung trên {sub.name.nunique():,} ảnh. File chỉ chứa dự đoán tự động cần kiểm tra trước khi dùng làm nhãn.')
    if len(files):
        group=sub[sub.name.isin(files)]
        st.dataframe(group[['name','class_name','conf','x1','y1','x2','y2']].head(25),hide_index=True,width='stretch')
        bundle=[(n,1280,720,g[['x1','y1','x2','y2','conf','cls']].values) for n,g in group.groupby('name')]
        st.download_button('Tải ứng viên · CVAT XML',cvat(bundle),'g053_qc.xml','application/xml',on_click='ignore')


def read_clip(up,limit):
    # Sample the first seconds of the clip, then clean up the temporary upload.
    with tempfile.TemporaryDirectory() as tmp:
        temp_path=Path(tmp)/'clip.mp4'
        temp_path.write_bytes(up.getbuffer())
        cap=cv2.VideoCapture(str(temp_path),cv2.CAP_FFMPEG)
        try:
            height,width=cap.get(cv2.CAP_PROP_FRAME_HEIGHT),cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            if not cap.isOpened() or min(height,width)<32 or height*width>4096*2160 or max(height,width)>12*min(height,width):
                raise ValueError('Video không hợp lệ hoặc vượt quá 4K.')
            fps=cap.get(cv2.CAP_PROP_FPS)
            fps=fps if math.isfinite(fps) and fps>0 else 25
            step=min(60,max(1,round(fps/2)))
            for idx in range(limit*step):
                if not cap.grab(): break
                if idx%step: continue
                ok,bgr=cap.retrieve()
                if not ok: break
                r=min(1,1280/max(bgr.shape[:2]))
                if r<1:
                    bgr=cv2.resize(bgr,None,fx=r,fy=r,interpolation=cv2.INTER_AREA)
                yield idx/fps,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        finally:
            cap.release()


def video():
    st.subheader('So sánh theo khung hình')
    own=st.radio('Nguồn phát',['Chuỗi ảnh mẫu','Tải video MP4'],horizontal=True)=='Tải video MP4'
    a,b=st.columns(2)
    confidence=a.slider('Ngưỡng tin cậy video',.1,.9,.30,.05)
    items=b.select_slider('Số khung tối đa',options=[2,4,6,8],value=4)
    if own:
        st.caption('Tối đa 20 MB, độ phân giải đến 4K. Ứng dụng lấy khoảng 2 khung/giây từ đầu video và chạy YOLO26m với cạnh dài 640 px trên CPU. Chỉ tải video bạn được phép chia sẻ.')
        uploaded=st.file_uploader('Chọn video MP4',type=['mp4'],max_upload_size=20)
        if uploaded is None:
            st.session_state.pop('frames',None)
            return
        key=(hashlib.sha256(uploaded.getvalue()).hexdigest(),items)
        if st.button('Phân tích video',type='primary'):
            bar=st.progress(0,text='Đang đọc video…')
            frames=[]
            try:
                for sec,rgb in read_clip(uploaded,items):
                    frames.append((f'{sec:.2f} s',rgb,predict(rgb,640)))
                    bar.progress(len(frames)/items,text=f'Đã so sánh {len(frames)} khung hình')
                if not frames: raise ValueError('Không đọc được khung hình.')
                st.session_state.frames=(key,frames)
            except (ValueError,cv2.error,OSError):
                st.warning('Không đọc được video. Hãy thử một đoạn MP4 khác, mã hóa H.264.')
                st.session_state.pop('frames',None)
            finally:
                bar.empty()
        if st.session_state.get('frames',(None,))[0]!=key: return
        frames=st.session_state.frames[1]
    else:
        st.caption('Các ảnh độc lập từ tập kiểm thử, dùng dự đoán đã tính trước. Chọn “Tải video MP4” để chạy hai mô hình trên video mới.')
        frames=[(f'Ảnh {i+1}',*example(i)) for i in range(items)]
    idx=st.slider('Khung hình',1,len(frames),1) if len(frames)>1 else 1
    sec,rgb,raw=frames[idx-1]
    cols=st.columns(2)
    for i,(boxes,ms) in enumerate(raw):
        selected=boxes[boxes[:,4]>confidence]
        cols[i].image(draw(rgb,selected),caption=f"{sec} · {('M0','R3')[i]} · {len(selected)} vật thể",width='stretch')
    stats=pd.DataFrame([{'Khung':label,'M0':int((pair[0][0][:,4]>confidence).sum()),'R3':int((pair[1][0][:,4]>confidence).sum())} for label,_,pair in frames])
    st.dataframe(stats,hide_index=True,width='stretch')
    st.download_button('Tải kết quả từng khung · CSV',stats.to_csv(index=False).encode('utf-8-sig'),'g053_video.csv','text/csv',on_click='ignore')
    with st.expander('Tốc độ đo trong thí nghiệm gốc'):
        st.caption('60,6 FPS là kết quả chạy trên GPU A100 tại phòng thí nghiệm. Bản trực tuyến dùng CPU và xử lý theo mẫu.')
        st.dataframe(table('benchmark'),hide_index=True,width='stretch')


titles=['So sánh ảnh','Phân tích video','Dữ liệu','Phân tích lỗi','Kết quả & kiểm định']
views=[lab,video,overview,audit,experiments]
# Load only the panel being used so plots and image buffers stay small.
tabs=st.tabs(titles,on_change='rerun',key='section')
for pane,render in zip(tabs,views):
    if pane.open:
        with pane:
            render()
st.divider()
st.caption('G053 · Novation Assist  /  BDD100K · YOLO26m  /  Bản thử nghiệm phục vụ nghiên cứu. Không sử dụng để điều khiển phương tiện.')

