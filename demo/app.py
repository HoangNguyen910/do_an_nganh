"""Demo phát hiện tàu trong ảnh SAR: C4 (mô hình đề xuất) và YOLOv5s (đối chứng) chạy cạnh nhau.
Chạy hoàn toàn trên CPU của laptop, không cần Internet:  python app.py"""
import os, time
from pathlib import Path
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODELS = {'C4': HERE / 'mo_hinh' / 'C4.onnx', 'YOLOv5s': HERE / 'mo_hinh' / 'YOLOv5s.onnx'}
SIZE, NMS_IOU = 640, 0.45
SESS = {k: ort.InferenceSession(str(p), providers=['CPUExecutionProvider']) for k, p in MODELS.items() if p.exists()}
XANH, DO, LAM = (0, 200, 0), (255, 60, 60), (60, 160, 255)      # RGB


def letterbox(img):
    """Bước 1: co ảnh giữ nguyên tỷ lệ rồi đệm xám cho đủ 640x640."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (SIZE - nw) / 2, (SIZE - nh) / 2
    top, left = round(dh - .1), round(dw - .1)
    out = np.full((SIZE, SIZE, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r, left, top


def detect(name, img, conf=0.25):
    """Ảnh RGB -> (khung [x1,y1,x2,y2,độ tin cậy] theo ảnh gốc, thời gian mạng chạy tính bằng ms)."""
    x, r, left, top = letterbox(img)
    x = (x.transpose(2, 0, 1)[None] / 255).astype(np.float32)
    t = time.perf_counter()
    y = SESS[name].run(None, {'images': x})[0][0]               # Bước 2: mạng nơ-ron, ra 25200 khung thô
    ms = (time.perf_counter() - t) * 1000
    y = y[y[:, 4] > conf]                                        # Bước 3: bỏ khung kém tin cậy
    if not len(y):
        return np.zeros((0, 5)), ms
    s = y[:, 4]                                                  # một lớp nên chỉ dùng điểm có vật (điểm phân lớp không được huấn luyện)
    xy, wh = y[:, :2] - y[:, 2:4] / 2, y[:, 2:4]
    keep = np.array(cv2.dnn.NMSBoxes(np.hstack([xy, wh]).tolist(), s.tolist(), conf, NMS_IOU)).reshape(-1).astype(int)  # Bước 4: NMS
    b = np.hstack([xy, xy + wh])[keep]
    b = (b - [left, top, left, top]) / r                         # Bước 5: đổi về toạ độ ảnh gốc
    h, w = img.shape[:2]
    b[:, 0::2], b[:, 1::2] = b[:, 0::2].clip(0, w), b[:, 1::2].clip(0, h)
    return np.hstack([b, s[keep, None]]), ms


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = (rb - lt).clip(0).prod(2)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(det, gt):
    """Ghép khung dự đoán với nhãn thật ở IoU >= 0,5. Trả về mảng đúng/sai cho từng khung và số tàu tìm được."""
    ok, used = np.zeros(len(det), bool), set()
    if len(det) and len(gt):
        m = iou(det, gt)
        for i in np.argsort(-det[:, 4]):
            for j in np.argsort(-m[i]):
                if m[i, j] >= .5 and j not in used:
                    ok[i] = True; used.add(j); break
    return ok, len(used)


def read_labels(path, shape):
    """Nhãn YOLO: lớp, tâm x, tâm y, rộng, cao (chuẩn hoá 0-1)."""
    if not Path(path).exists():
        return None
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    a = np.array(rows, float).reshape(-1, 5)[:, 1:]
    h, w = shape[:2]
    return np.hstack([a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2]) * [w, h, w, h]


def draw(img, det, gt=None):
    k = max(1, round(900 / max(img.shape[:2])))                   # phóng ảnh nhỏ cho dễ nhìn
    out = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    ok, _ = match(det, gt) if gt is not None else (np.ones(len(det), bool), 0)
    for g in (gt if gt is not None else []):
        p = (g[:4] * k).round().astype(int)
        cv2.rectangle(out, (int(p[0]) - 5, int(p[1]) - 5), (int(p[2]) + 5, int(p[3]) + 5), LAM, 1)
    for d, o in zip(det, ok):
        p, c = (d[:4] * k).round().astype(int), XANH if o else DO
        cv2.rectangle(out, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), c, 2)
        cv2.putText(out, f'{d[4]:.2f}', (int(p[0]), max(14, int(p[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, c, 2, cv2.LINE_AA)
    return out


def load_rgb(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)   # đọc được đường dẫn có dấu
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build():
    import gradio as gr
    folder = HERE / 'anh_test'

    def caption(p):                                              # chạy C4 trước để ghi chú ảnh nào đúng hết, ảnh nào còn lỗi
        img = load_rgb(p)
        gt = read_labels(folder / (p.stem + '.txt'), img.shape)
        if gt is None:
            return p.stem
        ok, tp = match(detect('C4', img)[0], gt)
        return f"{len(gt)} tàu, " + ('đúng hết' if ok.all() and tp == len(gt) else 'có lỗi')
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.png', '.jpeg', '.bmp', '.tif'))

    def run(path, conf):
        if not path:
            return None, None, 'Hãy chọn một ảnh bên dưới hoặc tải ảnh lên.'
        img = load_rgb(path)
        gt = read_labels(folder / (Path(path).stem + '.txt'), img.shape)
        pics, rows = [], ['| Mô hình | Số khung | Đúng | Báo nhầm | Bỏ sót | Thời gian trên CPU máy này |', '|---|---|---|---|---|---|']
        for n in ('C4', 'YOLOv5s'):
            det, ms = detect(n, img, conf)
            pics.append(draw(img, det, gt))
            if gt is None:
                rows.append(f'| {n} | {len(det)} | – | – | – | {ms:.0f} ms |')
            else:
                ok, tp = match(det, gt)
                rows.append(f'| {n} | {len(det)} | {tp} | {(~ok).sum()} | {len(gt) - tp} | {ms:.0f} ms |')
        head = f'**Ảnh có {len(gt)} tàu theo nhãn thật.** ' if gt is not None else '**Ảnh ngoài tập kiểm thử, không có nhãn thật để chấm.** '
        note = 'Khung xanh lá: phát hiện đúng (IoU ≥ 0,5). Khung đỏ: báo nhầm. Khung xanh lam mảnh: nhãn thật; chỉ có khung lam là bỏ sót.' if gt is not None else 'Số cạnh khung là độ tin cậy.'
        return pics[0], pics[1], head + note + '\n\n' + '\n'.join(rows)

    with gr.Blocks(title='Phát hiện tàu trong ảnh SAR') as ui:
        gr.Markdown('# Phát hiện tàu trong ảnh SAR\nConvNeXt V2-Atto + ASFF + head YOLOv5 (cấu hình C4), so với YOLOv5s. Sinh viên: Nguyễn Việt Hoàng, 23020815')
        with gr.Row():
            pic = []
            for ten in ('C4: mô hình đề xuất, 4,06 triệu tham số', 'YOLOv5s: đối chứng, 7,02 triệu tham số'):
                with gr.Column():
                    gr.Markdown(f'### {ten}')
                    pic.append(gr.Image(show_label=False, interactive=False, height=430, buttons=['fullscreen']))
            a, b = pic
        info = gr.Markdown('Chọn một ảnh bên dưới.')
        conf = gr.Slider(.05, .9, .25, step=.05, label='Ngưỡng tin cậy: kéo lên thì ít báo nhầm hơn nhưng dễ bỏ sót hơn')
        cur = gr.State(None)
        with gr.Row():
            gal = gr.Gallery([(str(p), caption(p)) for p in files], label='Ảnh tập test SSDD (mô hình chưa từng học)', columns=8, height=420, allow_preview=False, scale=4)
            up = gr.Image(type='filepath', label='Hoặc tải ảnh SAR khác', height=300, scale=1)

        def pick(c, evt: gr.SelectData):
            p = str(files[evt.index])
            return (p, *run(p, c))
        gal.select(pick, conf, [cur, a, b, info])
        up.upload(lambda p, c: (p, *run(p, c)), [up, conf], [cur, a, b, info])
        conf.release(run, [cur, conf], [a, b, info])
    return ui


if __name__ == '__main__':
    assert len(SESS) == 2, 'Thiếu file mo_hinh/C4.onnx hoặc mo_hinh/YOLOv5s.onnx'
    for n in SESS:                                                # chạy nháp để lần đo đầu không bị chậm
        detect(n, np.zeros((500, 500, 3), np.uint8))
    build().launch(inbrowser=True, server_name='127.0.0.1')
