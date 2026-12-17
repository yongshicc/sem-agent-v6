"""Claude + Virtual SEM baseline agent. Python 3.10+. All instrument values are SI."""
import argparse
import base64
import io
import json
import math
import os
import time
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
from PIL import Image, ImageDraw
from dotenv import load_dotenv
from budget import budget_snapshot, reserve_actions


class SEMError(RuntimeError):
    def __init__(self, status, code):
        super().__init__(f'SEM HTTP {status}: {code}')
        self.code = code
        self.status = status


class SEM:
    def __init__(self):
        key = os.getenv('SEM_API_KEY', '')
        if not key:
            raise ValueError('请先在 .env 填写 SEM_API_KEY')
        self.http = httpx.Client(base_url=os.getenv('SEM_BASE_URL', 'https://virtual-sem-hackathon.bracara-photonics.com').rstrip('/'),
                                 headers={'X-API-Key': key}, timeout=25, follow_redirects=False)

    def call(self, method, path, body=None, raw=False):
        # Never automatically retry writes: a lost response may have applied the action.
        for attempt in range(3):
            r = self.http.request(method, '/v1' + path, json=body)
            if method == 'GET' and r.status_code in (429, 503) and attempt < 2:
                try:delay=max(0,float(r.headers.get('Retry-After','2')))
                except ValueError:delay=25
                if delay<=8:
                    time.sleep(delay)
                    continue
            if not r.is_success:
                try:
                    code = r.json().get('code', 'unknown')
                except ValueError:
                    code = 'non_json_response'
                raise SEMError(r.status_code, code)
            return r.content if raw else (r.json() if r.content else {})
        raise RuntimeError('Read retry limit')


def validate(values, schema):
    controls = {c['key']: c for c in schema['controls']}
    if not values or len(values) > 64:
        raise ValueError('需要 1–64 个参数')
    for key, value in values.items():
        if key not in controls or key in ('seed', 'specimen', 'autoBrightness', 'autoCB', 'autoContrast', 'autoFocus', 'autoLens', 'autoSource', 'autoStig', 'autoStigCentre', 'clearHistory', 'load', 'misalign', 'unload'):
            raise ValueError(f'不允许参数: {key}')
        c = controls[key]
        kind = c['kind']
        if kind in ('number', 'int'):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{key}: 需要有限数值')
            if kind == 'int' and value != int(value):
                raise ValueError(f'{key}: 需要整数')
            if value < c.get('min', -math.inf) or value > c.get('max', math.inf):
                raise ValueError(f'{key}: 超出范围')
        elif kind == 'bool':
            if not isinstance(value, bool):
                raise ValueError(f'{key}: 需要 bool')
        elif kind == 'select':
            opts = [o.get('value') if isinstance(o, dict) else o for o in c['options']]
            if value not in opts:
                raise ValueError(f'{key}: 无效选项')
        else:
            raise ValueError(f'未知参数类型: {kind}')


def image_info(data):
    a = np.asarray(Image.open(io.BytesIO(data)))
    # Fixed 16-bit-to-8-bit conversion, never percentile-stretch saturation away.
    if a.ndim != 2: raise ValueError("Expected grayscale SEM image")
    if a.dtype != np.uint8:
        a = np.clip(a.astype(np.float64) / 257.0, 0, 255).astype(np.uint8)
    lap = (-4*a[1:-1, 1:-1].astype(float) + a[:-2, 1:-1] + a[2:, 1:-1]
           + a[1:-1, :-2] + a[1:-1, 2:])
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format='PNG')
    return buf.getvalue(), {'width': a.shape[1], 'height': a.shape[0],
                           'laplacian_variance': float(lap.var()),
                           'black_fraction': float((a == 0).mean()),
                           'white_fraction': float((a == 255).mean())}


class BaseRunner:
    def __init__(self, sem, sid, challenge, args, folder):
        self.sem, self.sid, self.challenge, self.args, self.folder = sem, sid, challenge, args, folder
        self.path = '/sessions/' + quote(sid, safe='')
        self.schema = sem.call('GET', self.path + '/schema')
        self.local_writes = 0
        self.frame = 0
        self.started = time.monotonic()
        self.state = {}
        self.metrics = {}
        self.done = False
        self.tokens = 0
        self.log('session', {'id': sid, 'challenge': challenge, 'schema': self.schema})

    def log(self, kind, value):
        with (self.folder / 'events.jsonl').open('a') as f:
            f.write(json.dumps({'at': time.time(), 'kind': kind, 'data': value}, ensure_ascii=False) + '\n')

    def budget(self, state):
        return budget_snapshot(self.challenge, state,
                               self.args.max_seconds - (time.monotonic() - self.started),
                               self.args.max_writes - self.local_writes)

    def check_budget(self, state, write=False, extra_time=0, submission=False):
        snapshot = self.budget(state)
        if snapshot['local_seconds_left'] <= extra_time:
            raise ValueError('本地运行时间上限')
        remaining = snapshot['server_seconds_left']
        if remaining is not None and remaining <= 5 + extra_time:
            raise ValueError('服务器预算不足: time')
        if write:
            reserve_actions(snapshot, 1, keep_submission=bool(self.challenge and self.args.allow_submit and not submission))
        if submission and snapshot['server_attempts_left'] == 0:
            raise ValueError('没有提交机会')

    def observe(self):
        state = self.sem.call('GET', self.path + '/state')
        self.check_budget(state)
        duration = max(.1, float(state['readouts'].get('frameTime', 1.3)) + .05)
        remaining = duration
        realtime = False
        initial_scan = state['readouts'].get('scan', {})
        start_frame = initial_scan.get('frame')
        while remaining > 0:
            dt = min(remaining, 60)
            self.check_budget(state, extra_time=dt)
            try:
                state = self.sem.call('POST', self.path + '/wait', {'seconds': dt})
            except SEMError as e:
                if e.code != 'realtime_clock':
                    raise
                realtime = True
                break
            if state.get('live'):
                # The documented live stream clock can make POST /wait a no-op.
                realtime = True
                break
            remaining -= dt
        if realtime:
            # Require enough newly scanned frames, not just a partly refreshed buffer.
            if start_frame is None:
                raise ValueError('实时扫描缺少帧计数，无法保证图像完整')
            deadline = time.monotonic() + max(30, duration * 4)
            while True:
                if time.monotonic() > deadline:
                    raise ValueError('实时扫描未生成完整新图像')
                time.sleep(.5)
                state = self.sem.call('GET', self.path + '/state')
                self.check_budget(state)
                if state['readouts'].get('scan', {}).get('frame', -1) >= start_frame + 2:
                    break
        raw = self.sem.call('GET', self.path + '/image', raw=True)
        png, self.metrics = image_info(raw)
        self.frame += 1
        (self.folder / f'{self.frame:04d}_raw.png').write_bytes(raw)
        (self.folder / f'{self.frame:04d}_view.png').write_bytes(png)
        self.state = state
        self.log('observation', {'frame': self.frame, 'state': state, 'metrics': self.metrics})
        return [{'type': 'text', 'text': json.dumps({'state': state, 'image_metrics': self.metrics, 'frame': self.frame})},
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(png).decode()}}]

    def confirm(self, text):
        print(text)
        return self.args.auto or input('执行？[y/N] ').strip().lower() == 'y'

