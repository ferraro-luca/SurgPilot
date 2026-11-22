"""Prepare the official SurgBlood training set for BlooDet fine-tuning (v6).

Input  (raw, as released):   <src>/[train/]videos-image|videos-mask|videos-point/<video>/frame_xxx.{jpg,txt}
Output (CholeBPTrain format): <dst>/{train,test}/videos-image|videos-mask|videos-point|videos-mask-edge/<video>/
                             (test/ = VALIDATION split, same convention as Hemo_Cholec_splitted;
                              the official SurgBlood test set is NOT touched)

- The train/val split is done by PATIENT (parsed from the video name, e.g.
  "2023-12-21patient12-clip2" -> "12"), so clips of the same patient never end up
  in both train and val.
- Images, masks, points (and shipped edges) are COPIED, so the output does not depend on 02_extracted; edges are generated with the
  same morphological gradient used for Hemo_Cholec (cholec_edges.py), unless the
  release already ships a 'videos-mask-edge' folder, in which case that one is used.
- Prints sanity checks: frame counts per modality, frames with a bleeding point,
  and patients shared with the SurgBlood test set.

Usage:
    python src/datasets/surgblood_prepare.py \
        --src /work/cvcs2026/blood_overflow/02_extracted/SurgBlood-Dataset \
        --dst /work/cvcs2026/blood_overflow/03_processed/SurgBlood_splitted
"""
import os
import re
import random
import argparse
import shutil
from collections import defaultdict

import cv2
import numpy as np

MODALITIES = ['videos-image', 'videos-mask', 'videos-point']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='/work/cvcs2026/blood_overflow/02_extracted/SurgBlood-Dataset')
    p.add_argument('--dst', default='/work/cvcs2026/blood_overflow/03_processed/SurgBlood_splitted')
    p.add_argument('--test_src', default='/work/cvcs2026/blood_overflow/02_extracted/SurgBlood-Dataset/test')
    p.add_argument('--val_frac', type=float, default=0.20, help='fraction of patients used for validation (20%%, as Hemo_Cholec)')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def find_split_root(src):
    """Return the folder that directly contains videos-image/ (src or src/train)."""
    for cand in (src, os.path.join(src, 'train')):
        if os.path.isdir(os.path.join(cand, 'videos-image')):
            return cand
    raise FileNotFoundError(f"'videos-image' non trovata in {src} né in {src}/train")


def patient_id(video_name):
    # e.g. '2024-05-13patient2clip2-clip2' -> 'patient2', '2024-08-13new2-clip2' -> 'new2',
    # otherwise (e.g. 'supple1') the whole video name is used as its own group
    m = re.search(r'(patient|new)(\d+)', video_name)
    return m.group(1) + m.group(2) if m else video_name


def frame_stems(folder, ext):
    if not os.path.isdir(folder):
        return set()
    return {os.path.splitext(f)[0] for f in os.listdir(folder) if f.endswith(ext)}


def has_point(txt_path):
    try:
        with open(txt_path) as f:
            x, y = map(float, f.readline().split())
        return not (x == 0 and y == 0)
    except Exception:
        return False


def make_edge(mask_path, edge_path, kernel):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return False
    # Binarize first: masks are JPEG, compression noise would otherwise create spurious edges
    mask = ((mask > 127) * 255).astype(np.uint8)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel)
    cv2.imwrite(edge_path, edge)
    return True


def main():
    args = parse_args()
    root = find_split_root(args.src)
    videos = sorted(os.listdir(os.path.join(root, 'videos-image')))
    print(f"Sorgente: {root}  |  video trovati: {len(videos)}")

    missing_mod = [m for m in MODALITIES if not os.path.isdir(os.path.join(root, m))]
    if missing_mod:
        print(f"ATTENZIONE: cartelle mancanti {missing_mod}")
    shipped_edges = os.path.isdir(os.path.join(root, 'videos-mask-edge'))
    print("Edge: " + ("uso 'videos-mask-edge' fornita col dataset" if shipped_edges else "li genero dalle maschere"))

    # ---- sanity checks per video ----
    by_patient = defaultdict(list)
    frames_of = {}
    tot_frames = tot_points = 0
    for v in videos:
        imgs = frame_stems(os.path.join(root, 'videos-image', v), '.jpg')
        msks = frame_stems(os.path.join(root, 'videos-mask', v), '.jpg')
        pts = frame_stems(os.path.join(root, 'videos-point', v), '.txt')
        if imgs != msks:
            print(f"  [{v}] immagini/maschere non allineate: {len(imgs)} vs {len(msks)}")
        if pts and imgs != pts:
            print(f"  [{v}] immagini/punti non allineati: {len(imgs)} vs {len(pts)}")
        n_pts = sum(has_point(os.path.join(root, 'videos-point', v, f'{s}.txt')) for s in pts)
        frames_of[v] = len(imgs)
        tot_frames += len(imgs)
        tot_points += n_pts
        by_patient[patient_id(v)].append(v)
    print(f"Frame totali: {tot_frames}  |  frame con punto di sanguinamento: {tot_points} "
          f"({100 * tot_points / max(tot_frames, 1):.1f}%)")
    print(f"Pazienti: {len(by_patient)}")

    # ---- overlap with the official test set ----
    test_img = os.path.join(args.test_src, 'videos-image')
    if os.path.isdir(test_img):
        test_patients = {patient_id(v) for v in os.listdir(test_img)}
        shared = sorted(set(by_patient) & test_patients, key=lambda s: (len(s), s))
        print(f"Pazienti in comune con SurgBlood test: {len(shared)} {shared if shared else ''}")

    # ---- patient-level split, targeting val_frac of the FRAMES ----
    # Patients have very different numbers of frames, so we add (shuffled) patients to the
    # validation split until it holds ~val_frac of all frames, skipping any patient that
    # would overshoot the target too much.
    patients = sorted(by_patient, key=lambda s: (len(s), s))
    rng = random.Random(args.seed)
    rng.shuffle(patients)
    pat_frames = {p: sum(frames_of[v] for v in by_patient[p]) for p in patients}
    target = args.val_frac * tot_frames
    val_patients, val_frames = set(), 0
    for p in patients:
        if val_frames >= target:
            break
        if val_frames + pat_frames[p] <= target * 1.25 or not val_patients:
            val_patients.add(p)
            val_frames += pat_frames[p]
    split_of = {v: ('test' if patient_id(v) in val_patients else 'train') for v in videos}
    for split in ('train', 'test'):
        vs = [v for v in videos if split_of[v] == split]
        n_fr = sum(frames_of[v] for v in vs)
        label = 'test (validation)' if split == 'test' else 'train'
        print(f"{label}: {len(vs)} video, {n_fr} frame ({100 * n_fr / max(tot_frames, 1):.1f}%), "
              f"pazienti {sorted({patient_id(v) for v in vs}, key=lambda s: (len(s), s))}")

    # ---- write output ----
    kernel = np.ones((3, 3), np.uint8)
    for v in videos:
        split = split_of[v]
        for m in MODALITIES + (['videos-mask-edge'] if shipped_edges else []):
            src_dir = os.path.join(root, m, v)
            if not os.path.isdir(src_dir):
                continue
            dst_dir = os.path.join(args.dst, split, m, v)
            os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
            if not os.path.exists(dst_dir):
                shutil.copytree(src_dir, dst_dir)
        if not shipped_edges:
            mask_dir = os.path.join(root, 'videos-mask', v)
            edge_dir = os.path.join(args.dst, split, 'videos-mask-edge', v)
            os.makedirs(edge_dir, exist_ok=True)
            for f in os.listdir(mask_dir):
                if f.endswith('.jpg'):
                    make_edge(os.path.join(mask_dir, f), os.path.join(edge_dir, f), kernel)

    print(f"\nFatto. Output in {args.dst}/{{train,test}}  (test = validation)")


if __name__ == '__main__':
    main()
