"""Bounded autonomous supervisor for the nine SEM Practice challenges.

Run from the VS Code integrated terminal; the editor itself does not need UI control.
The server is the sole source of truth for solved status.  No guessed answers.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote
from dotenv import load_dotenv
from core import SEM, SEMError
from tasks import PROFILES, profile


def entries(response):
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        for name in ('challenges', 'items', 'data'):
            if isinstance(response.get(name), list):
                return response[name]
    raise ValueError('Unrecognized /challenges response')


def discover(response):
    found = {}
    for item in entries(response):
        if not isinstance(item, dict) or not item.get('id') or not item.get('title','').lower().startswith('practice'):
            continue
        try:
            kind = profile(item)['kind']
        except (ValueError, KeyError):
            continue
        if kind in found:
            raise ValueError('Duplicate Practice profile: ' + kind)
        found[kind] = item['id']
    missing = {kind for kind, _, _ in PROFILES.values()} - set(found)
    if missing:
        raise ValueError('Missing Practice challenges: ' + ', '.join(sorted(missing)))
    return found


def latest_folder(root, challenge_id):
    candidates = []
    if root.exists():
        for folder in root.iterdir():
            meta = folder / 'session.json'
            if not meta.is_file():
                continue
            try:
                if json.loads(meta.read_text()).get('challenge', {}).get('id') == challenge_id:
                    candidates.append(folder)
            except (OSError, ValueError):
                pass
    return max(candidates, key=lambda p:p.stat().st_mtime, default=None)


def open_session(sem, challenge_id):
    response=sem.call('GET','/sessions')
    sessions=response.get('sessions',[]) if isinstance(response,dict) else response
    for item in reversed(sessions):
        challenge=item.get('challenge')
        if isinstance(challenge,dict):challenge=challenge.get('id')
        if challenge!=challenge_id or not item.get('id'):continue
        try:
            state=sem.call('GET','/sessions/'+quote(item['id'],safe='')+'/state')
        except SEMError:
            continue
        return item['id'],state
    return None,None


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description='Run nine Practice challenges with bounded retries')
    p.add_argument('--run', action='store_true')
    p.add_argument('--allow-restart',action='store_true',help='Permit explicitly restart-enabled Practice challenges only')
    p.add_argument('--model')
    p.add_argument('--max-tokens', type=int, default=900000,
                   help='Cumulative token ceiling per session, including resumes')
    p.add_argument('--max-seconds', type=int, default=1100,
                   help='Local wall time per agent invocation')
    p.add_argument('--max-steps', type=int, default=80)
    p.add_argument('--max-writes', type=int, default=150)
    p.add_argument('--attempts-per-task', type=int, default=3,
                   help='Maximum new Practice sessions per unsolved challenge')
    p.add_argument('--resume-passes', type=int, default=4,
                   help='Maximum invocations per open session')
    p.add_argument('--max-total-invocations', type=int, default=45)
    p.add_argument('--max-hours', type=float, default=8)
    p.add_argument('--runs', default='runs')
    args = p.parse_args()
    if min(args.max_tokens,args.max_seconds,args.max_steps,args.max_writes,
           args.attempts_per_task,args.resume_passes,args.max_total_invocations,args.max_hours)<=0:
        p.error('Limits must be positive')
    load_dotenv(dotenv_path='.env')
    sem = SEM()
    listed = entries(sem.call('GET', '/challenges'))
    details = [sem.call('GET', '/challenges/' + quote(item['id'], safe=''))
               if isinstance(item,dict) and item.get('id') and 'answer_format' not in item else item
               for item in listed]
    found = discover(details)
    print(json.dumps(found, ensure_ascii=False, indent=2), flush=True)
    if not args.run:
        print('Discovery only. Add --run for bounded autonomous attempts.')
        return
    root = Path(args.runs)
    root.mkdir(parents=True, exist_ok=True)
    ledger = root / 'practice_suite.json'
    results = {}
    started = time.monotonic()
    invocations = 0
    for kind, challenge_id in found.items():
        row = {'challenge_id':challenge_id, 'runs':[], 'status':'pending'}
        results[kind] = row
        atomic_json(ledger, results)
        new_sessions = 0
        while new_sessions < args.attempts_per_task:
            if invocations >= args.max_total_invocations or time.monotonic()-started >= args.max_hours*3600:
                row['status'] = 'supervisor_limit'
                break
            detail = sem.call('GET', '/challenges/' + quote(challenge_id, safe=''))
            if detail.get('status') == 'solved':
                row['status'] = 'solved'
                break
            # Resume the active server session first.  Starting/restarting while
            # the account has five open sessions causes HTTP 429 session_limit.
            in_progress=detail.get('status') in ('open','in_progress')
            sid,state=(open_session(sem,challenge_id) if in_progress else (None,None))
            if in_progress and not sid and isinstance(detail.get('session'),str):
                sid=detail['session']
                state=sem.call('GET','/sessions/'+quote(sid,safe='')+'/state')
            if sid:
                budget=detail.get('budget',{})
                remaining=float(budget.get('time',1200))-float(state.get('run',{}).get('time_used',0))
                if remaining < 15:
                    row['status']='blocked_existing_session_time'
                    row['session_id']=sid
                    row['time_left_seconds']=remaining
                    break
            # /sessions may omit older sessions.  The normal /start endpoint
            # returns the existing open session for an in-progress challenge;
            # never use /restart merely because list membership is absent.
            restarting = detail.get('status') not in ('available','open','in_progress') and not sid
            if restarting and (not args.allow_restart or detail.get('restart') is not True or detail.get('attempts_left',0)<=0):
                row['status']='restart_unavailable'
                break
            folder_before = latest_folder(root, challenge_id)
            for resume_index in range(args.resume_passes):
                if invocations >= args.max_total_invocations or time.monotonic()-started >= args.max_hours*3600:
                    row['status']='supervisor_limit'
                    break
                cmd = [sys.executable, str(Path(__file__).with_name('agent.py')), 'run',
                       '--challenge', challenge_id, '--auto', '--allow-submit',
                       '--max-steps', str(args.max_steps), '--max-writes', str(args.max_writes),
                       '--max-seconds', str(args.max_seconds), '--max-tokens', str(args.max_tokens),
                       '--runs', args.runs]
                if args.model:cmd += ['--model',args.model]
                if resume_index == 0:
                    if sid:cmd += ['--session',sid]
                    elif restarting:cmd.append('--restart')
                    new_sessions += 1
                else:
                    if not folder or not (folder/'session.json').exists():break
                    sid=json.loads((folder/'session.json').read_text())['id']
                    cmd += ['--session',sid]
                print(f'[{kind}] attempt {new_sessions}/{args.attempts_per_task}, pass {resume_index+1}/{args.resume_passes}',flush=True)
                invocations += 1
                try:
                    # Keep normal progress visible while capturing the short error
                    # channel to recognize a server-wide account limit.
                    process=subprocess.run(cmd, check=False, timeout=args.max_seconds+180,
                                           stderr=subprocess.PIPE, text=True)
                    exit_code=process.returncode
                    error=process.stderr or ''
                    if error:print(error, file=sys.stderr, end='', flush=True)
                except subprocess.TimeoutExpired:
                    print('Agent invocation exceeded its local timeout; inspecting server state.',flush=True)
                    exit_code='timeout'
                    error='timeout'
                folder=latest_folder(root,challenge_id)
                # A failed *new* start must not resume a stale local folder.
                if resume_index == 0 and not sid and not in_progress and folder == folder_before:
                    folder = None
                detail=sem.call('GET','/challenges/'+quote(challenge_id,safe=''))
                record={'attempt':new_sessions,'pass':resume_index+1,'exit':exit_code,
                        'status':detail.get('status'),'folder':str(folder) if folder else None,
                        'error':error[-500:]}
                row['runs'].append(record)
                atomic_json(ledger, results)
                if 'SEM HTTP 429: session_limit' in error:
                    row['status']='blocked_session_limit'
                    try:
                        sessions=sem.call('GET','/sessions')
                        items=sessions.get('sessions',sessions) if isinstance(sessions,dict) else sessions
                        if isinstance(items,list):
                            row['session_statuses']={}
                            for item in items:
                                status=str(item.get('status','unknown'))
                                row['session_statuses'][status]=row['session_statuses'].get(status,0)+1
                    except (SEMError,ValueError):pass
                    atomic_json(ledger,results)
                    print('SEM server rejected new sessions (429 session_limit). Pausing the entire suite; check account/session policy.',flush=True)
                    print(f'Details: {ledger}',flush=True)
                    return
                if detail.get('status') == 'solved':
                    row['status']='solved'
                    break
                if not folder or not (folder/'book.json').exists():break
                if exit_code not in (0,'timeout'):
                    row['status']='agent_error'
                    break
                book=json.loads((folder/'book.json').read_text())
                sid=json.loads((folder/'session.json').read_text())['id']
                if (folder/'pending_submission.json').exists():
                    row['status']='pending_submission_needs_reconcile'
                    break
                try:
                    state=sem.call('GET','/sessions/'+quote(sid,safe='')+'/state')
                except SEMError:
                    break
                run=state.get('run',{})
                budget=detail.get('budget',{})
                remaining=float(budget.get('time',1200))-float(run.get('time_used',0))
                if (remaining < 15 or book.get('tokens',0)+15000 >= args.max_tokens
                    or run.get('attempts_used',0)>=budget.get('attempts',3)):
                    if remaining < 15 and detail.get('status') in ('open','in_progress'):
                        row['status']='blocked_existing_session_time'
                        row['session_id']=sid
                        row['time_left_seconds']=remaining
                    break
                print(f'[{kind}] resuming {sid}; server time left ~{remaining:.0f}s',flush=True)
            if row['status'] in ('solved','supervisor_limit','pending_submission_needs_reconcile','agent_error','blocked_existing_session_time','blocked_session_not_listed'):
                break
            row['status']='unsolved'
        atomic_json(ledger, results)
        print(f'[{kind}] {row["status"]}',flush=True)
    solved=sum(row['status']=='solved' for row in results.values())
    print(f'Solved: {solved}/9; details: {ledger}',flush=True)


if __name__=='__main__':
    main()
