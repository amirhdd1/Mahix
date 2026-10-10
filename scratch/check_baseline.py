import os
import hashlib
import json
import platform
import onnxruntime
import chess

def sha256(path):
    if not os.path.exists(path):
        return "NOT_FOUND"
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

print('Python:', platform.python_version())
print('OS:', platform.platform())
print('CPU:', platform.processor())
print('Machine:', platform.machine())
print('ORT:', onnxruntime.__version__)

t1_onnx = 'experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx'
pt_model = 'experiments/E002_dlr_and_evolutionary/dlr_model.pt'
book_file = 'data/master_book.bin'

print('dlr_t1.onnx hash:', sha256(t1_onnx))
print('dlr_model.pt hash:', sha256(pt_model))
print('master_book.bin hash:', sha256(book_file))

syzygy_dir = 'data/syzygy'
if os.path.exists(syzygy_dir):
    files = os.listdir(syzygy_dir)
    wdl_files = [f for f in files if f.endswith('.rtbw')]
    dtz_files = [f for f in files if f.endswith('.rtbz')]
    print(f'Syzygy files: {len(files)} total ({len(wdl_files)} WDL, {len(dtz_files)} DTZ)')
else:
    print('Syzygy dir not found')
