"""Summarize official own-run scores and the local auditable evidence."""
import json
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from core import SEM, SEMError
from sem_batch import ORDER


def main():
    load_dotenv('.env')
    sem = SEM()
    root = Path('runs-formal')
    report_path = root / 'formal_report.json'
    rows = json.loads(report_path.read_text()) if report_path.exists() else {}
    terminal_path=root/'terminal_run_observations.json'
    terminal=json.loads(terminal_path.read_text()) if terminal_path.exists() else {}
    scores = sem.call('GET', '/scores/me').get('runs', [])
    by_challenge = {row['challenge']: row for row in scores if row.get('challenge')}
    for cid in ORDER:
        row = rows.setdefault(cid, {})
        info = sem.call('GET', '/challenges/'+quote(cid, safe=''))
        row['status'] = info.get('status')
        score = by_challenge.get(cid)
        if score:
            row['server_score'] = score.get('score')
            row['server_attempts'] = score.get('attempts')
        if cid in terminal:
            row['terminal_observed_run']=terminal[cid]
        sid = row.get('session_id')
        if not sid:
            continue
        folder = root / sid
        row['folder'] = str(folder)
        events = folder / 'events.jsonl'
        if events.exists():
            for line in events.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                data = event.get('data', {})
                if event.get('kind') == 'observation':
                    row['last_observed_run'] = data.get('state', {}).get('run')
                    frame = data.get('frame')
                    if frame:
                        row['last_image'] = str(folder / f'{frame:04d}_view.png')
                if event.get('kind') == 'verdict':
                    row['answer'] = data.get('answer')
                    row['verdict'] = data.get('verdict')
        verdict_path = folder / 'last_verdict.json'
        if verdict_path.exists():
            row['verdict'] = json.loads(verdict_path.read_text())
        try:
            row['final_run'] = sem.call('GET','/sessions/'+quote(sid,safe='')+'/state').get('run',{})
        except SEMError:
            pass
    temp = report_path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    temp.replace(report_path)
    lines=['# SEM Defect Hunt — 正式比赛成绩报告', '',
           f"正式目标已通过 {sum(rows[c]['status']=='solved' for c in ORDER)}/8 项。", '',
           f"官方得分合计 {sum(float(rows[c].get('server_score') or 0) for c in ORDER):.2f}。", '',
           '| Challenge | Session | 服务器状态 | Verdict / reason | 得分 | 最近读数：用时 / 操作 |',
           '|---|---|---|---|---:|---|']
    for cid in ORDER:
        row=rows[cid];v=row.get('verdict') or {};run=max((row.get(k) or {} for k in ('final_run','last_observed_run','terminal_observed_run')),key=lambda r:r.get('time_used',-1))
        used=run.get('time_used');actions=run.get('actions_used')
        budget=f'{used:.1f} s / {actions}' if isinstance(used,(int,float)) else '—'
        lines.append(f"| {cid} | {row.get('session_id','—')} | {row.get('status','—')} | {v.get('correct','—')} / {v.get('reason','—')} | {row.get('server_score',0) or 0} | {budget} |")
    lines += ['', '关闭的 Session 无法再读取 state，表中用时和操作次数可能是最后一次观测时的记录。提交参数、完整 Verdict 与图像文件路径见 formal_report.json；每个 Session 的原图和事件日志保存在对应目录。', '']
    (root/'formal_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
