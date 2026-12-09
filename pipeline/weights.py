import shutil
from pathlib import Path

from paths import HERE


MODELS = {
    'bge': ('BAAI/bge-reranker-v2-m3', '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'),
    'jina': ('jinaai/jina-reranker-v3.5-mlx', '3dd4ac901ccdcac85abe3815df0a0aaaf44e4a21'),
    'nemotron': ('nvidia/llama-nemotron-rerank-1b-v2', '828765652b05bd439c9789d2a6d093db1caa1443'),
    'user2': ('deepvk/USER2-small', '23f65b34cf7632032061f5cc66c14714e6d4cee4'),
    'gte_exp/model': ('Alibaba-NLP/gte-multilingual-reranker-base', '9ba3cad4568fc0c9299265c963d1eb11df23840d'),
}


def download_weights():
    from huggingface_hub import snapshot_download

    patterns = ['config.json', 'model.safetensors*', 'tokenizer*', 'special_tokens_map.json',
                'sentencepiece.bpe.model', 'projector.safetensors', 'modeling.py',
                'rerank.py', 'llama_bidirectional_model.py']
    for folder, (model, revision) in MODELS.items():
        target = HERE / folder
        if not (target / 'model.safetensors').is_file():
            print(f'Веса {model}', flush=True)
            snapshot_download(model, revision=revision, local_dir=target, allow_patterns=patterns)
            if folder == 'gte_exp/model':
                shutil.copyfile(Path(__file__).with_name('gte_config.json'), target / 'config.json')
