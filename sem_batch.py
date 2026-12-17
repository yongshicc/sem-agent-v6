"""Resume or start distinct formal challenges without restarting them."""
import argparse
import json
import subprocess
import sys
import time
import os
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from core import SEM, SEMError
from budget import budget_snapshot

ORDER = ['hunt-patch-etched', 'hunt-patch-unetched', 'hunt-particle-size',
         'hunt-pad-crack', 'hunt-cone-angle', 'hunt-track-crack',
         'hunt-track-short', 'hunt-gap-particle']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=float(os.getenv('SEM_BATCH_SECONDS','3450')))
    parser.add_argument('--slots',type=int,default=2)
    parser.add_argument('--challenges',nargs='+',choices=ORDER,default=ORDER)
    parser.add_argument('--resume',action='append',default=[],metavar='CHALLENGE=SESSION_ID',
                        help='Session ID obtained through the website Resume button')
    parser.add_argument('--runs',default='runs-formal')
    parser.add_argument('--dry-run',action='store_true',help='Read challenge states without starting sessions')
    args=parser.parse_args()
    if args.seconds<=0 or args.slots<1:parser.error('Positive time and slots required')
    manual_sessions={}
    for pair in args.resume:
        cid,sep,sid=pair.partition('=')
        if not sep or cid not in ORDER or not sid:parser.error('Use --resume CHALLENGE=SESSION_ID')
        manual_sessions[cid]=sid
    load_dotenv('.env')
    sem = SEM()
    if args.dry_run:
        for cid in args.challenges:
            detail=sem.call('GET','/challenges/'+quote(cid,safe=''))
            print(cid,detail.get('status'),detail.get('budget'),flush=True)
        return
    root = Path(args.runs)
    root.mkdir(exist_ok=True)
    report = root / 'formal_report.json'
    rows = json.loads(report.read_text()) if report.exists() else {}
    deadline = time.monotonic() + args.seconds
    def save():
        temp = report.with_suffix('.tmp')
        temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        temp.replace(report)
    # Each child controls a distinct session. Open them in the requested order.
    active = {}
    already_running = set(os.getenv('SEM_BATCH_SKIP_RUNNING', '').split(','))
    queue = [cid for cid in dict.fromkeys(args.challenges) if cid not in already_running]
    creation_blocked = False
    retry_counts={}
    while queue or active:
        for cid, (proc, sid, started, limit) in list(active.items()):
            if proc.poll() is None and time.monotonic() - started < limit + 15 and time.monotonic() < deadline:
                continue
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            row = rows[cid]
            row['exit_code'] = proc.returncode
            folder = root / sid
            verdict = folder / 'last_verdict.json'
            if verdict.exists():
                row['verdict'] = json.loads(verdict.read_text())
            book = folder / 'book.json'
            if book.exists():
                row['last_observed_run'] = json.loads(book.read_text()).get('latest_state', {}).get('run')
            events = folder / 'events.jsonl'
            if events.exists():
                for line in events.read_text().splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get('kind') == 'verdict':
                        row['answer'] = event['data'].get('answer')
            try:row['status'] = sem.call('GET', '/challenges/' + quote(cid, safe='')).get('status')
            except SEMError as exc:row['status_error']=str(exc)
            try:
                row.pop('final_run',None)
                row['final_run'] = sem.call('GET', '/sessions/' + quote(sid, safe='') + '/state').get('run', {})
            except SEMError as exc:
                row['state_error'] = str(exc)
            save()
            print(cid, json.dumps(row, ensure_ascii=False), flush=True)
            del active[cid]
            budget=budget_snapshot(row.get('challenge',{}),{'run':row.get('final_run',{})})
            if (proc.returncode and row.get('status') in ('available','open','in_progress')
                    and row.get('final_run') and budget['server_seconds_left'] is not None
                    and budget['server_seconds_left']>60 and budget['server_attempts_left']!=0
                    and budget['server_actions_left']!=0 and not (folder/'pending_submission.json').exists()
                    and retry_counts.get(cid,0)<1 and deadline-time.monotonic()>80):
                retry_counts[cid]=retry_counts.get(cid,0)+1
                queue.insert(0,cid)
                print(cid,'resume after recoverable child exit',flush=True)
        if not queue or len(active) >= args.slots:
            if active:
                time.sleep(2)
            continue
        if time.monotonic() >= deadline - 25:
            queue.clear()
            continue
        cid = queue.pop(0)
        path = '/challenges/' + quote(cid, safe='')
        detail = sem.call('GET', path)
        row = rows.setdefault(cid, {})
        row['challenge']={'id':cid,'budget':detail.get('budget',{})}
        row['status'] = detail.get('status')
        save()
        if row['status'] not in ('available', 'open', 'in_progress'):
            print(cid, 'skip:', row['status'], flush=True)
            continue
        sid=manual_sessions.get(cid)
        sessions = sem.call('GET', '/sessions').get('sessions', [])
        if not sid:sid = next((s['id'] for s in sessions if s.get('challenge') == cid), None)
        if not sid and isinstance(detail.get('session'), str):
            sid = detail['session']
        if not sid and row.get('session_id'):
            old_sid=row['session_id']
            try:
                sem.call('GET','/sessions/'+quote(old_sid,safe='')+'/state')
                sid=old_sid
            except SEMError as exc:
                if exc.status not in (404,410):raise
        if not sid:
            if creation_blocked:
                row['error']='session_limit: creation stopped; supply an existing Resume session ID'
                save();print(cid,row['error'],flush=True);continue
            try:
                sid = sem.call('POST', path + '/start')['id']
            except SEMError as exc:
                row['error'] = str(exc)
                save()
                print(cid, str(exc), flush=True)
                if exc.code == 'session_limit':
                    # Do not retry creation. Known Resume IDs can still run.
                    creation_blocked=True
                    continue
                continue
        row['session_id'] = sid
        route = '/sessions/' + quote(sid, safe='') + '/state'
        try:state = sem.call('GET', route)
        except SEMError as exc:
            row['state_error']=str(exc);save();print(cid,str(exc),flush=True);continue
        run = state.get('run', {})
        row['initial_run'] = run
        budget=budget_snapshot(detail,state)
        remaining=budget['server_seconds_left']
        row['initial_budget']=budget
        save()
        print(cid, sid, 'remaining', round(remaining), 'seconds', flush=True)
        # The local deadline includes network and model latency; the agent
        # independently enforces the actual server clock even for simulated time.
        max_seconds = min(remaining+180, deadline - time.monotonic() - 10)
        if remaining>10 and max_seconds>10 and budget['server_attempts_left']!=0 and budget['server_actions_left']!=0:
            if (root/sid/'pending_submission.json').exists():
                row['error']='Pending submission requires reconciliation';save();continue
            cmd = [sys.executable, '-u', 'agent.py', 'run', '--challenge', cid,
                   '--session', sid, '--auto', '--allow-submit', '--max-steps', '125',
                   '--max-writes', str(budget['server_actions_left'] if budget['server_actions_left'] is not None else 150), '--max-seconds', str(max_seconds),
                   '--max-tokens', '1500000', '--runs', str(root)]
            row['folder'] = str(root / sid)
            row['status'] = 'open'
            save()
            active[cid] = (subprocess.Popen(cmd), sid, time.monotonic(), max_seconds)
        else:
            row['disposition'] = 'budget exhausted or insufficient time'
            save()
    print('Formal report:', report.resolve(), flush=True)


if __name__ == '__main__':
    main()
