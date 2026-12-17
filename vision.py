"""Image measurements use ORIGINAL image pixels, never browser CSS pixels."""
import io
import math
from collections import deque
import numpy as np
from PIL import Image, ImageFilter


def box_pixels(box, shape):
    if len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        raise ValueError('bbox needs four finite numbers')
    left, top, right, bottom = map(int, box)
    h, w = shape[:2]
    if not (0 <= left < right <= w and 0 <= top < bottom <= h) or min(right-left, bottom-top) < 3:
        raise ValueError('bbox outside image or too small')
    return left, top, right, bottom


def sharpness(a):
    if min(a.shape) < 5:
        raise ValueError('ROI too small')
    b = np.asarray(Image.fromarray(a.astype('uint8')).filter(ImageFilter.GaussianBlur(1)), dtype=float)
    lap = -4*b[1:-1,1:-1]+b[:-2,1:-1]+b[2:,1:-1]+b[1:-1,:-2]+b[1:-1,2:]
    contrast = float(np.percentile(b,95)-np.percentile(b,5))
    return {'normalized_laplacian': float(lap.var()/max(contrast**2,1)),
            'contrast_p95_p05': contrast, 'saturated_fraction': float(((a==0)|(a==255)).mean())}


def particle_edge_strength(a, box):
    """Contrast of the circular boundary, after smoothing pixel noise.

    Meaningful only for approximately round, isolated candidates with a stable
    location. A large value is a focus aid, never independent identity proof.
    """
    l,t,r,b=box_pixels(box,a.shape)
    radius=(r-l+b-t)/4
    if radius<8: raise ValueError('Particle too small for edge focus metric')
    cx=(l+r)/2;cy=(t+b)/2
    sm=np.asarray(Image.fromarray(a.astype('uint8')).filter(ImageFilter.GaussianBlur(2)),dtype=float)
    yy,xx=np.ogrid[:a.shape[0],:a.shape[1]]
    distance=np.hypot(xx-cx,yy-cy)
    profile=[]
    for rad in range(max(2,int(radius*.6)),int(radius*1.5)):
        ring=sm[(distance>=rad)&(distance<rad+1)]
        if len(ring):profile.append(float(np.median(ring)))
    if len(profile)<3:raise ValueError('Insufficient boundary margin')
    return max(abs(v) for v in np.diff(profile))


def otsu(a):
    hist=np.bincount(a.ravel(),minlength=256).astype(float)
    if np.count_nonzero(hist) < 2: raise ValueError('No contrast in ROI')
    p=hist/hist.sum();w=np.cumsum(p);m=np.cumsum(p*np.arange(256));total=m[-1]
    score=(total*w-m)**2/np.maximum(w*(1-w),1e-12)
    return int(np.argmax(score))


def component(mask):
    ys,xs=np.where(mask)
    if not len(xs): raise ValueError('No foreground in ROI')
    h,w=mask.shape;nearest=np.argmin((xs-(w-1)/2)**2+(ys-(h-1)/2)**2)
    y,x=int(ys[nearest]),int(xs[nearest]);seen=np.zeros(mask.shape,dtype=bool);seen[y,x]=True
    q=deque([(y,x)]);points=[]
    while q:
        y,x=q.popleft();points.append((x,y))
        for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if 0<=yy<h and 0<=xx<w and mask[yy,xx] and not seen[yy,xx]:
                seen[yy,xx]=True;q.append((yy,xx))
    pts=np.asarray(points,dtype=float)
    if len(pts)<16:raise ValueError('Foreground component too small')
    if (pts[:,0].min()<=0 or pts[:,1].min()<=0 or pts[:,0].max()>=w-1 or pts[:,1].max()>=h-1):
        raise ValueError('Object touches ROI boundary; include background margin')
    return pts


def radial_particle_measurement(a, box, pixel_m):
    """Measure an isolated particle's outer edge, including a dark interior/rim.

    The user-supplied ROI must enclose the entire visible particle and background.
    Radial edge positions are sampled independently; the polygon is image-derived.
    """
    l,t,r,b=box_pixels(box,a.shape)
    roi=np.asarray(Image.fromarray(a[t:b,l:r]).filter(ImageFilter.GaussianBlur(2)),dtype=float)
    h,w=roi.shape
    cx,cy=(w-1)/2,(h-1)/2
    radius=min(cx,cy)
    if radius<15:raise ValueError('Particle ROI too small for radial edges')
    radii=np.arange(max(3,int(radius*.50)),int(radius*.98))
    angles=np.linspace(0,2*np.pi,72,endpoint=False)
    positions=[]; strengths=[]
    for angle in angles:
        xx=np.rint(cx+radii*np.cos(angle)).astype(int)
        yy=np.rint(cy+radii*np.sin(angle)).astype(int)
        samples=roi[yy,xx]
        gradient=samples[:-4]-samples[4:]
        i=int(np.argmax(gradient))
        positions.append(float(radii[i]+2));strengths.append(float(gradient[i]))
    positions=np.asarray(positions)
    strengths=np.asarray(strengths)
    if np.median(strengths)<3 or np.mean(strengths>=2)<.8:
        raise ValueError('Outer particle boundary is not resolved in enough directions')
    if np.mean((positions<=radii[0]+3)|(positions>=radii[-1]-3))>.2:
        raise ValueError('Radial edge lies on the sampling boundary; refine ROI with background margin')
    # Median smoothing suppresses isolated noise peaks but preserves elliptical outlines.
    smooth=np.median(np.stack([np.roll(positions,j) for j in (-2,-1,0,1,2)]),axis=0)
    if np.median(abs(positions-smooth))>radius*.12 or np.percentile(smooth,95)/max(np.percentile(smooth,5),1)>1.5:
        raise ValueError('Radial outline inconsistent; recenter or refine imaging')
    area=.5*float(np.sum(smooth*np.roll(smooth,-1)))*math.sin(2*math.pi/len(smooth))
    diameter=2*math.sqrt(area/math.pi)
    uncertainty=max(2.,float(np.percentile(abs(positions-smooth),75))*2.,float(np.percentile(smooth,90)-np.percentile(smooth,10)))
    return {'value':diameter*pixel_m,'unit':'m','uncertainty':uncertainty*pixel_m,
            'method':'radial_outer_edge_polygon','pixel_m':pixel_m,
            'edge_radii_pixels':smooth.tolist(),'median_edge_contrast':float(np.median(strengths)),
            'image_quality':sharpness(a[t:b,l:r])}


def line_anomalies(a, kind, limit=6):
    """Propose localized deviations from parallel lines, for visual verification."""
    if kind not in ('open_track','short_circuit'):
        return []
    horizontal=_horizontal_anomalies(a,kind)
    vertical=_horizontal_anomalies(a.T,kind)
    for proposal in vertical:
        l,t,r,b=proposal['bbox'];proposal['bbox']=[t,l,b,r]
    unique=[]
    for proposal in sorted(horizontal+vertical,key=lambda p:p['score'],reverse=True):
        l,t,r,b=proposal['bbox']
        if any(min(r,q['bbox'][2])>max(l,q['bbox'][0]) and min(b,q['bbox'][3])>max(t,q['bbox'][1]) for q in unique):continue
        unique.append(proposal)
        if len(unique)>=limit:break
    return unique


def _horizontal_anomalies(a,kind):
    sm=np.asarray(Image.fromarray(a.astype('uint8')).filter(ImageFilter.GaussianBlur(2)),dtype=float)
    h,w=sm.shape
    proposals=[]
    for left in range(0,max(w-160,1),128):
        right=min(w,left+256)
        block=sm[:,left:right]
        baseline=np.median(block,axis=1)
        span=np.percentile(baseline,90)-np.percentile(baseline,10)
        if span<12:continue
        residual=(baseline[:,None]-block) if kind=='open_track' else (block-baseline[:,None])
        threshold=max(13,span*.35)
        eligible=baseline>=np.percentile(baseline,65) if kind=='open_track' else baseline<=np.percentile(baseline,35)
        mask=(residual>threshold)&eligible[:,None]
        mask[:8]=False;mask[-8:]=False;mask[:,:12]=False;mask[:,-12:]=False
        seen=np.zeros(mask.shape,dtype=bool)
        for y,x in np.argwhere(mask):
            if seen[y,x]:continue
            q=deque([(int(y),int(x))]);seen[y,x]=True;pts=[]
            while q:
                yy,xx=q.popleft();pts.append((yy,xx))
                for ny,nx in ((yy-1,xx),(yy+1,xx),(yy,xx-1),(yy,xx+1)):
                    if 0<=ny<h and 0<=nx<block.shape[1] and mask[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True;q.append((ny,nx))
            if not 12<=len(pts)<=2500:continue
            p=np.asarray(pts);y0,x0=p.min(axis=0);y1,x1=p.max(axis=0)+1
            if min(y1-y0,x1-x0)<3 or max(y1-y0,x1-x0)>100:continue
            # A local interruption/bridge needs intact expected signal on both
            # sides along the track; an endpoint or window boundary fails this.
            flank=max(6,min(20,x1-x0))
            if x0<flank or x1+flank>block.shape[1]:continue
            left_residual=residual[y0:y1,x0-flank:x0]
            right_residual=residual[y0:y1,x1:x1+flank]
            if max(float(np.median(left_residual)),float(np.median(right_residual)))>threshold*.45:continue
            score=float(np.mean(residual[p[:,0],p[:,1]])*len(pts)**.5)
            proposals.append({'bbox':[int(left+x0),int(y0),int(left+x1),int(y1)],'score':round(score,1)})
    return proposals


def measure(a, box, pixel_m, kind, polarity='bright', allow_elliptical=False):
    l,t,r,b=box_pixels(box,a.shape);roi=a[t:b,l:r]
    threshold=otsu(roi)
    try:
        pts=component(roi>threshold if polarity=='bright' else roi<=threshold)
    except ValueError:
        if kind=='particle_diameter' and allow_elliptical and polarity=='bright':
            return radial_particle_measurement(a,box,pixel_m)
        raise
    widths=np.ptp(pts,axis=0)+1
    if kind=='square_side':
        if max(widths)/min(widths)>1.15:raise ValueError('Square is rotated/distorted or wrong ROI; align and reacquire')
        # Bounding edges are valid only for approximately axis-aligned squares.
        value=float(np.mean(widths)*pixel_m)
        uncertainty=max(2*pixel_m,abs(float(widths[0]-widths[1]))*pixel_m/2)
        method='axis_aligned_connected_component_edges'
    elif kind=='particle_diameter':
        fill_ratio=len(pts)/(math.pi*widths[0]*widths[1]/4)
        if fill_ratio<.75:
            if allow_elliptical and polarity=='bright':return radial_particle_measurement(a,box,pixel_m)
            raise ValueError('Particle foreground has gaps; outer boundary measurement required')
        value=float(2*math.sqrt(len(pts)/math.pi)*pixel_m)
        uncertainty=2*pixel_m
        method='equivalent_area_diameter'
    else:raise ValueError('Unsupported image measurement')
    covariance=np.cov(pts.T,bias=True)
    axes=4*np.sqrt(np.maximum(np.linalg.eigvalsh(covariance),0))*pixel_m
    # Ellipticity warns of astigmatism/projection or a non-circular particle; do not silently take a short axis.
    if kind=='particle_diameter' and axes[0] and axes[1]/axes[0]>1.15:
        if allow_elliptical and axes[1]/axes[0]>1.15 and polarity=='bright':
            return radial_particle_measurement(a,box,pixel_m)
        if not allow_elliptical or axes[1]/axes[0]>1.5:
            raise ValueError('Particle not circular: refine focus/stigmation or verify diameter definition')
        uncertainty=max(uncertainty,float(axes[1]-axes[0])/2)
    return {'value':value,'unit':'m','uncertainty':uncertainty,'method':method,
            'threshold_8bit':threshold,'pixel_m':pixel_m,'width_height_m':(widths*pixel_m).tolist(),
            'ellipse_axes_m':axes.tolist(),'foreground_pixels':len(pts),
            'centroid_pixels':(pts.mean(axis=0)+[l,t]).tolist(), 'image_quality':sharpness(roi)}


def phase_shift(before, after):
    if before.shape!=after.shape:raise ValueError('Calibration image sizes changed')
    if min(float(before.std()),float(after.std()))<1:raise ValueError('Calibration scene has no texture')
    h,w=before.shape;window=np.outer(np.hanning(h),np.hanning(w))
    fa=np.fft.fft2((before-before.mean())*window);fb=np.fft.fft2((after-after.mean())*window)
    cross=fb*np.conj(fa);corr=np.fft.ifft2(cross/np.maximum(np.abs(cross),1e-12)).real
    py,px=np.unravel_index(np.argmax(corr),corr.shape);peak=float(corr[py,px])
    excluded=corr.copy()
    for dy in range(-4,5):
        for dx in range(-4,5):excluded[(py+dy)%h,(px+dx)%w]=-np.inf
    ratio=peak/max(float(excluded.max()),1e-9)
    snr=(peak-float(corr.mean()))/max(float(corr.std()),1e-12)
    def sub(v0,v1,v2):
        d=v0-2*v1+v2
        return float(np.clip(.5*(v0-v2)/d,-.5,.5)) if abs(d)>1e-12 else 0.
    x=px+sub(corr[py,(px-1)%w],corr[py,px],corr[py,(px+1)%w])
    y=py+sub(corr[(py-1)%h,px],corr[py,px],corr[(py+1)%h,px])
    if x>w/2:x-=w
    if y>h/2:y-=h
    if ratio<1.2 or snr<8:raise ValueError('Ambiguous image registration: use a distinctive textured region')
    return np.array([x,y]),{'peak_ratio':ratio,'peak_snr':snr}


def taper(top_edge,base_edge,pixel_m,height_m):
    edges=[]
    for edge in (top_edge,base_edge):
        a=np.asarray(edge,dtype=float)
        if a.shape!=(2,2) or not np.isfinite(a).all():raise ValueError('Need two finite endpoint pairs')
        if abs(a[1,1]-a[0,1])>max(2,abs(a[1,0]-a[0,0])*.05):
            raise ValueError('Use horizontal cross-tilt-axis diameter segments')
        edges.append(float(np.linalg.norm(a[1]-a[0])*pixel_m))
    top,base=edges
    if not 0<top<base or height_m<=0:raise ValueError('Expected positive top diameter smaller than base')
    ratio=(base-top)/(2*height_m);angle=math.atan(ratio)
    uncertainty=2*pixel_m/(2*height_m*(1+ratio**2))
    return {'value':angle,'unit':'rad','uncertainty':uncertainty,'top_diameter_m':top,
            'base_diameter_m':base,'height_m':height_m,'method':'frustum_cross_tilt_axis_diameters',
            'assumptions':'Circular frustum, verified projection, horizontal diameter direction unaffected by tilt; boundary uncertainty is only a lower bound.'}
