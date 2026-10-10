import hashlib
import os

files = [
    'experiments/E002_dlr_and_evolutionary/dlr_model.pt',
    'experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt',
    'experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx',
    'experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx',
    'experiments/E009_compiled_inference_benchmark/onnx_models/dlr_multi.onnx',
    'experiments/E009_compiled_inference_benchmark/onnx_models/baseline_value.onnx',
    'engine/search/alpha_beta.py',
    'engine/search/efficient_grounded_search.py',
    'engine/evaluation/onnx_dlr_evaluator.py',
    'engine/evaluation/onnx_neural_evaluator.py',
    'engine/uci/uci_engine.py',
    'mahix_uci.py',
]

print("=" * 80)
print("FROZEN MODEL ARTIFACT HASHEs (SHA256)")
print("=" * 80)
for f in files:
    if os.path.exists(f):
        data = open(f, 'rb').read()
        h = hashlib.sha256(data).hexdigest()
        size = len(data)
        print(f"{os.path.basename(f):25s} | {size:8d} bytes | SHA256: {h}")
    else:
        print(f"{os.path.basename(f):25s} | NOT FOUND")
