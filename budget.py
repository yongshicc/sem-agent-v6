"""Server-first budget arithmetic. The local deadline is an independent ceiling."""
import math


def budget_snapshot(challenge, state, local_seconds_left=math.inf, local_writes_left=math.inf):
    limits = challenge.get('budget', {})
    run = state.get('run', {})

    def remaining(limit, counter):
        value = limits.get(limit)
        return None if value is None else max(0, value - run.get(counter, 0))

    seconds = remaining('time', 'time_used')
    actions = remaining('actions', 'actions_used')
    attempts = remaining('attempts', 'attempts_used')
    effective_seconds = min(seconds if seconds is not None else math.inf, local_seconds_left)
    effective_actions = min(actions if actions is not None else math.inf, local_writes_left)
    # Leave enough time for a network round trip, rather than trying at the last tick.
    if effective_seconds <= 45 or effective_actions <= 2:
        phase = 'submit'
    elif effective_seconds <= 60 or effective_actions <= 5:
        phase = 'finalize'
    elif effective_seconds <= (250 if limits.get('time')==600 else 120) or effective_actions <= 15:
        phase = 'verify'
    else:
        phase = 'survey'
    finite = lambda value: max(0, value) if math.isfinite(value) else None
    return {'server_seconds_left': seconds, 'server_actions_left': actions,
            'server_attempts_left': attempts, 'local_seconds_left': finite(local_seconds_left),
            'effective_seconds_left': finite(effective_seconds),
            'effective_actions_left': finite(effective_actions), 'phase': phase}


def reserve_actions(snapshot, count, *, keep_submission=True):
    """Count == 1 for a submission; an instrument write keeps one answer slot."""
    actions = snapshot['effective_actions_left']
    if actions is not None and count + int(keep_submission) > actions:
        raise ValueError('Not enough actions; preserve the final submission action')


def model_timeout(snapshot, maximum=45, reserve=8):
    seconds = snapshot['effective_seconds_left']
    if seconds is None:
        return maximum
    # Do not let a survey/verification request swallow the final decision window.
    if snapshot['phase']!='submit':reserve=max(reserve,30)
    return max(0, min(maximum, seconds - reserve))
