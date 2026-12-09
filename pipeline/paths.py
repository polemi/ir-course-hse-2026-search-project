import os
from pathlib import Path


DATA = Path(os.environ['VK_RANK_DATA'])
ROOT = WORK = Path(os.environ['VK_RANK_CACHE'])
HERE = WORK / 'target066'
