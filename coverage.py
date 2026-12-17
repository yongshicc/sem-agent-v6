"""Image-derived, overlapping search regions in flat stage geometry."""
import math
from vision import box_pixels


def region_from_image(box, shape, state, label, feature='other'):
    left, top, right, bottom = box_pixels(box, shape)
    stage = state['readouts']['stage']
    controls = state['controls']
    if any(abs(float(v)) > 1e-6 for v in (stage.get('tilt', 0), stage.get('rot', 0), controls.get('srot', 0))):
        raise ValueError('Define the search region on a flat, zero-rotation overview')
    if any(abs(float(controls.get(key, 0))) > 1e-10 for key in ('bsX', 'bsY')):
        raise ValueError('Reset beam shift before mapping a search region')
    h, w = shape
    pixel = float(state['readouts']['hfw']) / w
    if not math.isfinite(pixel) or pixel <= 0:
        raise ValueError('Invalid image pixel scale')
    # This maps a landmark, not a defect answer. Use the documented flat stage mapping.
    limits_x = sorted(stage['x'] - (u - w/2)*pixel for u in (left, right))
    limits_y = sorted(stage['y'] - (v - h/2)*pixel for v in (top, bottom))
    return {'label': label, 'feature':feature, 'stage_bounds': [limits_x[0], limits_y[0], limits_x[1], limits_y[1]],
            'overview_bbox': [left, top, right, bottom]}


def inside_region(region, point):
    left,top,right,bottom=region['stage_bounds']
    x,y=point
    if region.get('feature')=='metalens':
        return ((x-(left+right)/2)/((right-left)/2))**2+((y-(top+bottom)/2)/((bottom-top)/2))**2<=1
    return left<=x<=right and top<=y<=bottom


def axis_centres(low, high, field):
    if high <= low or field <= 0:
        raise ValueError('Invalid survey region')
    if high - low <= field*.8:
        return [(low+high)/2]
    start, end = low+field*.4, high-field*.4
    steps = max(1, math.ceil((end-start)/(field*.45)))
    if steps > 100:
        raise ValueError('Search area too large at this magnification; split the region or survey at lower magnification')
    return [start+(end-start)*i/steps for i in range(steps+1)]


def grid(region, hfw, shape):
    h, w = shape
    lo_x, lo_y, hi_x, hi_y = region['stage_bounds']
    xs=axis_centres(lo_x,hi_x,hfw)
    ys=axis_centres(lo_y,hi_y,hfw*h/w)
    if len(xs)*len(ys)>1600:
        raise ValueError('Survey grid too large; split this region or decrease magnification')
    return [(x,y) for row,y in enumerate(ys)
            for x in (xs if row%2==0 else reversed(xs)) if inside_region(region,(x,y))]


def covered(point, observations, hfw, shape):
    h, w = shape
    for observation in observations:
        stage = observation.get('stage')
        scale = observation.get('hfw')
        if not stage or not scale or not .8*hfw <= scale <= 1.2*hfw:
            continue
        if observation.get('quality_ok') is False:
            continue
        if abs(point[0]-stage['x']) <= hfw*.20 and abs(point[1]-stage['y']) <= hfw*h/w*.20:
            return True
    return False


def next_region_step(region, here, observations, hfw, shape, bounds):
    points = grid(region,hfw,shape)
    feasible = [p for p in points if bounds[0] <= p[0] <= bounds[2] and bounds[1] <= p[1] <= bounds[3]]
    candidates = [p for p in feasible if not covered(p,observations,hfw,shape)]
    if not candidates:
        return None, {'covered': len(feasible), 'total': len(feasible), 'complete': True}
    target = min(candidates,key=lambda p:math.hypot(p[0]-here[0],p[1]-here[1]))
    dx,dy = target[0]-here[0],target[1]-here[1]
    distance=math.hypot(dx,dy)
    factor=min(1.,hfw*.5/max(distance,1e-30))
    point=(here[0]+dx*factor,here[1]+dy*factor)
    return {'stageX':point[0],'stageY':point[1]}, {'covered':len(feasible)-len(candidates),'total':len(feasible),'complete':False,'target':list(target)}
