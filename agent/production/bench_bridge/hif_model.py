"""Local policy batching for HIF, matching matto49/hiro-gakumas-hero df0d2ae9
bench_bridge/hif_model.py (AGPL-3.0-or-later) and GKMSUINet v2 encoding.
"""


def ensure_model(*, download=False, pinned=False, limit=None):
    """Resolve only the explicitly installed, verified weights."""
    from agent.live_decision.high_score.exam_models import require_shuki

    return require_shuki()


def batch_logits(policy, obs):
    import numpy as np

    if not obs:
        return []
    features = [policy.encode(view, policy.f) for view in obs]
    feed = {}
    for name in policy.inputs:
        values = [feature[name][0] for feature in features]
        extent = tuple(map(max, zip(*(item.shape for item in values), strict=True)))
        # -2 marks an action without a card. Zero would alias card zero.
        batch = np.full((len(values), *extent), -2 if name == 'a_tok' else 0, dtype=values[0].dtype)
        for i, value in enumerate(values):
            batch[i, *(slice(n) for n in value.shape)] = value
        feed[name] = batch
    logits, = policy.sess.run(['logit'], feed)
    return [list(map(float, row[:len(view['legal'])])) for row, view in zip(logits, obs, strict=True)]
