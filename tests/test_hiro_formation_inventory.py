"""Verify that Hiro's inventory database is scoped to the live Maa account."""

from types import SimpleNamespace

import pytest

from agent.route import cultivation_formation
from agent.route.inventory_account import formation_account


def test_inventory_store_keeps_accounts_separate_across_opens(monkeypatch, tmp_path):
    monkeypatch.setattr(cultivation_formation, '_inventory_root', lambda: tmp_path)
    with cultivation_formation._inventory_store(None) as unknown:
        assert unknown is None
    assert not (tmp_path / 'hiro.db').exists()

    older = {'cards': [{'support_card_id': 's_card-3-0001', 'level': 10}]}
    refreshed = {'cards': [{'support_card_id': 's_card-3-0001', 'level': 40}]}
    with cultivation_formation._inventory_store('AAA00001') as first:
        first.save_snapshot('supports', older['cards'], 'maa', raw=older)
        with cultivation_formation._inventory_store('BBB00002') as second:
            assert second.latest_raw('supports') is None
            assert first.latest_raw('supports') == older
            first.save_snapshot('supports', refreshed['cards'], 'maa', raw=refreshed)
            assert second.latest_raw('supports') is None
    with cultivation_formation._inventory_store('AAA00001') as reopened:
        assert reopened.latest_raw('supports') == refreshed


@pytest.mark.parametrize('account', [None, 'QWER5678'])
def test_inventory_account_uses_the_current_profile(monkeypatch, account):
    from agent.production.runtime import nav

    calls = []
    monkeypatch.setattr(nav, 'goto_home', lambda _: calls.append('home'))
    menu = [('プロフィール', 1., (70, 210, 230, 240)), ('名刺', 1., (500, 210, 540, 240))]
    profile = [('P-Id', 1., (40, 540, 75, 560))]
    if account is not None:
        profile.append((account, 1., (85, 540, 235, 560)))

    def wait(check, *_args, **_kwargs):
        assert not check(SimpleNamespace(boxes=menu))
        return check(SimpleNamespace(boxes=profile))

    rt = SimpleNamespace(device=SimpleNamespace(tap=lambda x, y: calls.append((x, y))),
                         sleep=lambda _: None, wait_until=wait)
    assert formation_account(rt) == account
    assert calls == ['home', (652, 1212), (150, 225), 'home']


def test_deferred_memory_refresh_does_not_use_a_different_account(monkeypatch):
    monkeypatch.setattr(cultivation_formation, 'formation_account', lambda _: 'BBB00002')
    monkeypatch.setattr(cultivation_formation, '_inventory_store', lambda _: pytest.fail('opened another account'))
    keys = ['sense:hif']
    outcome = cultivation_formation.finish_deferred_memories(
        object(), account='AAA00001', style='sense', memory_slot=('hif', 19), keys=keys)
    assert outcome['pending'] == keys and not outcome['complete']
