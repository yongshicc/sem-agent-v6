"""Reproduce an image-derived measurement without any network calls."""
import argparse
import json
import math
import numpy as np
from PIL import Image
from vision import measure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--bbox',nargs=4,type=int,required=True)
    parser.add_argument('--hfw',type=float,required=True,help='Horizontal field width in metres')
    parser.add_argument('--kind',choices=['particle_diameter','square_side'],required=True)
    parser.add_argument('--polarity',choices=['bright','dark'],required=True)
    args=parser.parse_args()
    if not math.isfinite(args.hfw) or args.hfw<=0:parser.error('HFW must be positive and finite')
    pixels=np.asarray(Image.open(args.image))
    if pixels.ndim!=2:parser.error('Use an original-dimension grayscale SEM image')
    if pixels.dtype!=np.uint8:
        pixels=np.clip(pixels.astype(float)/257,0,255).astype(np.uint8)
    result=measure(pixels,args.bbox,args.hfw/pixels.shape[1],args.kind,args.polarity,
                   allow_elliptical=args.kind=='particle_diameter' and args.polarity=='bright')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
