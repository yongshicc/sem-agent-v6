"""Conservative bright blob proposals for low-cost SEM survey.

These detections are prompts for visual verification, never answer coordinates.
"""
from collections import deque
import numpy as np
from PIL import Image, ImageFilter


def bright_blobs(frame, hfw, limit=8):
    if frame.ndim != 2 or not (hfw > 0):
        raise ValueError('Expected grayscale image and positive HFW')
    a=Image.fromarray(frame.astype('uint8'))
    sm=np.asarray(a.filter(ImageFilter.GaussianBlur(1.3)),dtype=np.float32)
    bg=np.asarray(a.filter(ImageFilter.GaussianBlur(12)),dtype=np.float32)
    residual=sm-bg
    # Require at least 3-pixel structure and local contrast above the noise.
    positive=residual[residual>0]
    threshold=max(13.0,float(np.percentile(positive,99.4)) if positive.size else 13.0)
    mask=residual>threshold
    h,w=mask.shape; seen=np.zeros((h,w),dtype=bool)
    points=np.argwhere(mask)
    found=[]
    for y0,x0 in points:
        if seen[y0,x0]:continue
        seen[y0,x0]=True;q=deque([(int(y0),int(x0))]);component=[];size=0
        while q:
            y,x=q.popleft();size+=1
            if size<=800:component.append((y,x))
            for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if 0<=yy<h and 0<=xx<w and mask[yy,xx] and not seen[yy,xx]:
                    seen[yy,xx]=True;q.append((yy,xx))
        if not 8<=size<=800:continue
        ys=np.array([v[0] for v in component]);xs=np.array([v[1] for v in component])
        l,r=int(xs.min()),int(xs.max()+1);t,b=int(ys.min()),int(ys.max()+1)
        width=r-l;height=b-t
        if min(width,height)<3 or max(width,height)>100 or max(width,height)/min(width,height)>2.0:continue
        if min(l,t,w-r,h-b)<12:continue
        contrast=float(np.percentile(residual[ys,xs],75))
        diameter=2*(len(component)/np.pi)**.5*hfw/w*1e6
        score=contrast*min(width,height)**.5
        found.append({'bbox':[max(0,l-7),max(0,t-7),min(w,r+7),min(h,b+7)],
                      'centre':[float(xs.mean()),float(ys.mean())],
                      'diameter_um_estimate':round(diameter,2),'score':round(score,2)})
    found.sort(key=lambda c:c['score'],reverse=True)
    return found[:limit]
