import os
import numpy as np
from sklearn.metrics import roc_curve
from scipy.interpolate import interp1d

import argparse

parser = argparse.ArgumentParser(description="FRR evaluation")

parser.add_argument("--trial_name", type=str, required=True,help="Name of the trial list")
parser.add_argument("--scores", type=str, required=True, help="Scores for the current trial list")
parser.add_argument("--out_name", type=str, required=True, help="Output file name")
parser.add_argument("--far_percent", type=float, default=0.1, help="FAR in percent")

args = parser.parse_args()

def load_sv_scores(filepath):
    tgt_scores = []
    imp_scores = []
    with open(filepath, 'r') as fid:
        for line in fid:
            _,_, score, label = line.strip().split()
            if label == 'target':
                tgt_scores.append(float(score))
            else:
                imp_scores.append(float(score))
    return tgt_scores, imp_scores

if not os.path.exists(args.scores):
    raise ValueError('Score file does not exist: {}'.format(args.scores))

tgt_scores, imp_scores = load_sv_scores(args.scores)
labels = ([1]*len(tgt_scores)) + ([0]*len(imp_scores))
scores = tgt_scores + imp_scores

far, tar, thresholds = roc_curve(labels, scores, pos_label=1)
tar_at_far = interp1d(far, tar)
frr_at_far = lambda x: 1.-tar_at_far(x)

result = frr_at_far(args.far_percent/100)
msg_text = f'  FRR at {args.far_percent}% FAR: {result*100:.2f}%'

os.makedirs(os.path.dirname(args.out_name), exist_ok=True)
with open(args.out_name, 'w') as fid:
    print(args.trial_name)
    print(msg_text)
    fid.write(args.trial_name + '\n')
    fid.write(msg_text + '\n')

