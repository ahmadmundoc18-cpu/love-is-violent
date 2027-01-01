# Cuts people out. python cut.py <love> <model> <part> <parts> id...
import sys, json, cv2, numpy as np, onnxruntime as ort, time
O, M, part, parts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); ids = [int(i) for i in sys.argv[5:]][part::parts]
o = ort.SessionOptions(); o.intra_op_num_threads = 2; s = ort.InferenceSession(f'{O}/models/{M}.onnx', o, providers=['CPUExecutionProvider']); name = s.get_inputs()[0].name; n = s.get_inputs()[0].shape[2]
for i in ids:
    a = cv2.imread(f'{O}/pics/{i:03d}.jpg'); x = cv2.cvtColor(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    x = x / max(x.max(), 1e-6); x = (x - (.5 if M == 'isnet' else np.array([.485, .456, .406], np.float32))) / (1. if M == 'isnet' else np.array([.229, .224, .225], np.float32))
    m = s.run(None, {name: x.astype(np.float32).transpose(2, 0, 1)[None]})[0][0, 0]; m = (m - m.min()) / (m.max() - m.min() + 1e-6)
    m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC); cv2.imwrite(f'{O}/cut/{i:03d}-{M}.png', (np.clip(m, 0, 1) * 255).astype(np.uint8))
