"""Drone3D CLI for a short continuous shot. No input from old rendered tours."""
from pathlib import Path
import argparse
from panorama import extract

def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--panorama', type=Path)
    group.add_argument('--images', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--fps', type=float, default=3)
    parser.add_argument('--yaw', type=float, default=0)
    parser.add_argument('--limit', type=int, default=24)
    parser.add_argument('--size', type=int, choices=(252,308,392,518), default=252)
    args=parser.parse_args()
    if not 3<=args.limit<=120:
        parser.error('Choose 3 to 120 frames from a single continuous shot.')
    if (args.out/'sequence.npz').exists():
        parser.error('Use a new output folder for each shot.')
    if args.panorama:
        paths=extract(args.panorama,args.out/'frames',args.start,args.fps,args.limit,args.yaw)
    else:
        paths=sorted(p for p in args.images.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})[:args.limit]
        if len(paths)<3:
            parser.error('Need at least three overlapping photos in capture order.')
    from ling import load,infer
    infer(load(),paths,args.out/'sequence.npz',args.size)

if __name__=='__main__':
    main()
