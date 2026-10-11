import zipfile
import os

files = [
    'native/mahix_core.dll',
    'native/mahix_core/search.h',
    'native/mahix_core/search.cpp',
    'native/mahix_core/transposition_table.h',
    'native/mahix_core/transposition_table.cpp',
    'models/fixed_t4_v2.onnx',
    'models/fixed_t4_v1.onnx',
    'experiments/E017_egs_ta_native_revival/run_revival_tournament.py',
    'experiments/E017_egs_ta_native_revival/run_fresh_openings_tournament.py',
    'data/failure_corpus.json',
    'tools/remote_worker.py',
    'engine/search/native_search.py',
    'engine/endgame/tablebase.py'
]

with zipfile.ZipFile('worker_update.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if os.path.exists(f):
            z.write(f, f)
            print(f'Added: {f}')
print('worker_update.zip successfully refreshed!')
