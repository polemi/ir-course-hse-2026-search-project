#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


RANKER = dict(mode='query', iterations=750, learning_rate=.06, depth=6, seed=42, loss='YetiRank')


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False, compression='gzip' if path.suffix == '.gz' else None)
    temporary.replace(path)


def save_submission(objects_file, candidates, scores, path):
    objects = pd.read_csv(objects_file, usecols=['ObjectId'])
    values = candidates[['ObjectId']].assign(Score=scores)
    result = objects.merge(values, on='ObjectId', how='left', validate='one_to_one', sort=False)
    if len(result) != len(values) or not np.isfinite(result.Score).all():
        raise ValueError('Скоры должны покрывать все строки objects.csv')
    save_csv(result, path)


def main():
    parser = argparse.ArgumentParser(description='Ранжирование документов VK MARCO')
    parser.add_argument('data', type=Path, help='Папка с данными соревнования')
    parser.add_argument('--submission_file', '--submission-file', type=Path, default=Path('submission.csv'))
    parser.add_argument('--cache_dir', '--cache-dir', type=Path, default=Path('.cache'))
    args = parser.parse_args()
    data = args.data.resolve()
    required = ('objects.csv', 'vkmarco-doctrain-qrels.tsv', 'vkmarco-doctrain-queries.tsv',
                'vkmarco-doceval-queries.tsv', 'vkmarco-docs.tsv')
    missing = [name for name in required if not (data / name).is_file()]
    if missing:
        parser.error('В папке с данными не хватает файлов: ' + ', '.join(missing))
    os.environ['VK_RANK_DATA'] = str(data)
    os.environ['VK_RANK_CACHE'] = str(args.cache_dir.resolve())
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'pipeline'))
    from pipeline_run import rank

    pairs, scores = rank()
    save_submission(data / 'objects.csv', pairs, scores, args.submission_file)
    print(f'{args.submission_file}: {len(pairs):,} документов')


if __name__ == '__main__':
    sys.modules['solution'] = sys.modules[__name__]
    main()
