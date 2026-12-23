"""Audit the December 22 HIF11 data release without installing or launching it.

Use an existing local Python with torch and -I -B. No game or GKH runtime needed.
"""
import io
import re
import csv
import html
import json
import zipfile
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict

ARCHIVE = '153b063e080bd2c54950fd38907c46f40ffa260c713eee2ad3271839536a6b15'
FORMAT = 'sora11.hif77.selection-new.main-pilot_focus7'
PREFIX = '空约千奈-HIF11-整局模型/'


def check(condition, label):
    if not condition:
        raise ValueError(f'HIF11 核对失败 {label}')


def contents(path):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == ARCHIVE, '原始整局模型包版本')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = {name.removeprefix(PREFIX): z.read(name) for name in z.namelist()}
    lines = files['文件校验.sha256'].decode('utf-8-sig').splitlines()
    covered = set()
    for line in lines:
        digest, name = line.split('  ', 1)
        check(name not in covered and sha256(files[name]).hexdigest() == digest, name)
        covered.add(name)
    check(files.keys() - covered == {'文件校验.sha256', '我的编成.json'}, '清单覆盖')
    check(files['我的编成.json'] == files['合成配置示例.json'], '初始示例')
    return files


def weights(files, summary):
    import torch

    model = files['模型/latest.pt']
    digest = sha256(model).hexdigest()
    check(summary['checkpoints']['latest.pt'] == digest, '模型文件')
    payload = torch.load(io.BytesIO(model), map_location='cpu', weights_only=True)
    meta, layers = payload['hif11'], payload['hif11_layers']
    contract = meta['contract']
    check(meta['idol'] == 'i_card-kcna-3-014' and meta['format'] == summary['format'] == contract['name'] == FORMAT,
          '角色或版本')
    check(payload['source'] == summary['source'] and payload['digest'] == summary['model_sha'], '主干版本')
    check(json.loads(files['模型/通用参考.json']) == dict(reference=meta['rule']['reference'], selected=meta['rank_rule'],
                                                    margin=meta['rank11']['margin'], sha=digest), '通用能力参考')
    check(contract['qualifier'] == summary['selection'] and contract['main'] == summary['dll']
          and contract['selection_ms'] == summary['selection_ms'] and contract['finals'] == summary['solver'], '考试版本')
    check(layers.keys() == summary['dimensions'].keys(), '模型层')
    for name, layer in layers.items():
        keys, tensor = layer['keys'], layer['tensor']
        shape = (len(keys), 6) if name.startswith('rank.') else (len(keys),)
        check(len(keys) == len(set(keys)) == summary['dimensions'][name] and tensor.shape == shape
              and torch.isfinite(tensor).all(), name)
        if name.startswith('rank.'):
            check(keys == meta['rank11']['units'][name.split('.')[1]]['cols'], name)
        if name.startswith('action.'):
            check(dict(zip(keys, tensor.tolist(), strict=True)) == meta['arms'][name.split('.')[1]], name)
    check(all(torch.isfinite(t).all() for t in payload['weights'].values()), '主干权重')
    return dict(sha256=digest, trunk=len(payload['weights']), layers=len(layers), recommendation=meta['rank_rule'],
                runtime=contract['runtime']['sources'], policy=contract['quantities'], shop=contract['shop'],
                selection=contract['qualifier'], main=contract['main'])


def score(row, version):
    def read(key):
        return int(row[version + '_' + key])

    passed = row[version + '_passed']
    check(passed in ('True', 'False'), '过选标记')
    points = read('total') * 2 + read('star') * 15 // 2 + read('r1') + read('r2') - 2000
    check(read('rating') == (points if passed == 'True' else 0), (row['family'], version))
    return read('rating')


def pairs(rows, ref, stats):
    new, old, groups = [], [], defaultdict(list)
    for row in rows:
        new.append(score(row, 'HIF11'))
        old.append(score(row, ref))
        difference = new[-1] - old[-1]
        check(int(row['new_minus_' + ref]) == difference, '配对差值')
        groups[row['family']].append(difference)
    for version, values, key in [('HIF11', new, 'first'), (ref, old, 'other')]:
        passed = sum(r[version + '_passed'] == 'True' for r in rows)
        check(len(rows) == stats[key]['n'] and passed == stats[key]['passed'] and mean(values) == stats[key]['score'],
              version)
    grouped = [mean(items) for items in groups.values()]
    diff = stats['score']['score']
    check(len(groups) == diff['families'] and mean(grouped) == diff['mean']
          and sum(x > 0 for x in grouped) == diff['improved'] and sum(x < 0 for x in grouped) == diff['worse'],
          '编成分组')
    return dict(n=len(new), passed=stats['first']['passed'], mean=mean(new), reference_mean=mean(old),
                delta=mean(grouped), author_ci=diff['ci'])


def _consult_drinks(menu):
    # Rows are sorted by score, not by original physical slot. Two held
    # bottles can have the same name and different discard scores.
    slots = {}
    for op in menu['actions']:
        if match := re.fullmatch(r'丢掉第 (\d+) 瓶 (.+)', op):
            index = int(match[1])
            check(index not in slots, '重复咨询瓶位')
            slots[index] = match[2]
    check(sorted(slots) == list(range(1, len(slots) + 1)), '咨询瓶位不连续')
    return [slots[i] for i in sorted(slots)]


def _check_discard(before, buy, after):
    check(before['page'] == buy['page'] == after['page'] and before['page'][2] == '咨询', '丢瓶跨页面')
    discard = re.fullmatch(r'丢掉第 (\d+) 瓶 (.+)', before['choice'])
    purchase = re.fullmatch(r'买 (.+)（(\d+)P）', buy['choice'])
    check(discard and purchase, '先丢瓶再购买')
    index = int(discard[1])
    held = _consult_drinks(before)
    check(1 <= index <= len(held) and held.pop(index - 1) == discard[2], '原瓶位与名称冲突')
    check(held == _consult_drinks(buy) and before['pp'] == buy['pp'], '丢瓶后的持有及点数')
    check([*held, purchase[1]] == _consult_drinks(after) and buy['pp'] - int(purchase[2]) == after['pp'],
          '购买后的持有及点数')
    return dict(step=before['step'], slot_one_based=index, price=int(purchase[2]))


def replay(data):
    """Audit the two sealed, static pages. Never execute their scripts or infer a raw solver slot."""
    page = data.decode('utf-8-sig')
    total = re.search(r'共 (\d+) 个选择，显式事件修正改变了 (\d+) 次首选', page)
    pattern = (r'<details><summary>第 (\d+) 手　(选拔|本战|轮间) (\d+) · ([^<　]+)　<strong>([^<]+)</strong>'
               r'(?:　<span class="pill">事件改选</span>)?</summary><p>[^<]+现有 (\d+) P，[^<]+</p>'
               r'(?:<p>同一菜单关闭显式事件修正时首选「([^<]+)」。</p>)?'
               r'<div class="table"><table><thead>.*?</thead><tbody>(.*?)</tbody>')
    menus, flips, ties = [], [], []
    for step, stage, day, task, choice, points, alternate, body in re.findall(pattern, page, re.S):
        n = int(step)
        check(n == len(menus) + 1, '菜单序号')
        rows = [re.findall(r'<td>([^<]*)</td>', tr) for tr in re.findall(r'<tr>(.*?)</tr>', body, re.S)]
        check(rows and all(len(r) == 6 for r in rows) and [r[1] for r in rows if r[0] == '已选'] == [choice],
              (n, '已选标签'))
        on, off = [], []
        for _, _, trunk, correction, event, score_text in rows:
            # Each displayed component has been rounded separately to two decimals.
            a, b, e, score_value = (round(float(s) * 100) for s in (trunk, correction, event, score_text))
            check(abs(a + b - score_value) <= 1, (n, '操作分'))
            on.append(score_value)
            off.append(score_value - e)
        selected = next(i for i, row in enumerate(rows) if row[0] == '已选')
        check(on[selected] == max(on), (n, '已选操作分'))
        if on.count(on[selected]) > 1:
            ties.append(n)
        if alternate:
            check(alternate in [row[1] for row, score in zip(rows, off, strict=True) if score == max(off)],
                  (n, '事件关闭首选'))
            flips.append(n)
        else:
            check(max(off) - off[selected] <= 1, (n, '未标明的事件改选'))
        menus.append(dict(step=n, page=(stage, int(day), task), choice=html.unescape(choice), pp=int(points),
                          actions=[html.unescape(row[1]) for row in rows]))
    check(total and (len(menus), len(flips)) == tuple(map(int, total.groups())), '逐手复盘总数')
    discards = []
    for i, menu in enumerate(menus):
        if menu['choice'].startswith('丢掉第'):
            check(i + 2 < len(menus), '缺少丢瓶或购买后态')
            discards.append(_check_discard(*menus[i:i + 3]))
    return dict(menus=len(menus), candidates=sum(len(m['actions']) for m in menus),
                stages=Counter(m['page'][0] for m in menus), event_changes=flips, displayed_ties=ties,
                consult_discards=discards)


def selection_records(all_exams, early):
    exams, full = {}, set()
    for row in all_exams:
        key = row['roster'], row['hif'], row['exam']
        axes = json.loads(row['allocation'])
        check(key not in exams and len(axes) == 3 and sum(axes) == int(row['end_score']), (key, '选拔分色'))
        exams[key] = row
        if row['earlier_full'] == '1':
            full.add(key)
    groups = Counter(k[:2] for k in exams)
    check(len(groups) == 128 and all(v == 3 for v in groups.values())
          and {k[2] for k in exams} == {'mid1', 'mid2', 'final'}, '训练场次覆盖')
    for row in early:
        key = row['case'], row['condition'], row['exam']
        check(key in full, (key, '可空过记录'))
        full.remove(key)
        ref = exams[key]
        # Capping the allocation pool does not make the two rounded axis sums equal.
        check(ref['end_score'] == row['final'] and ref['enough'] == row['skip']
              and row['star_gain'] == row['star_if_stop']
              and sum(json.loads(row['current_gain'])) == int(row['attribute'])
              and sum(json.loads(row['skip_gain'])) == int(row['attribute_if_stop']),
              (key, '空过收益'))
        if row['skip'] == '1':
            check(row['current_gain'] == row['skip_gain'] and row['score'] == row['final']
                  and int(ref['tail_skip']) == int(row['turns_remaining']) and int(row['playable']) > 0,
                  (key, '实际空过尾段'))
    check(not full, '可空过记录缺失')
    focus = [float(r['priority_difference']) for r in early if r['focus'] == '1']
    return dict(exams=len(exams), sources=Counter(r['source'] for r in all_exams),
                tail_skips=sum(int(r['tail_skip']) > 0 for r in all_exams),
                already_full=len(early), skipped_when_full=sum(int(r['skip']) for r in early),
                focus_if_stop=dict(better=sum(x > 0 for x in focus), same=focus.count(0), worse=sum(x < 0 for x in focus)))


def reports(files, digest):
    def table(name):
        return list(csv.DictReader(io.StringIO(files['验证数据/' + name + '.csv'].decode('utf-8-sig'))))

    summary = json.loads(files['验证数据/回放核对.json'])
    stats = json.loads(files['验证数据/分项统计.json'])
    check(summary['model'] == stats['model'] == digest, '独测模型')
    batches = table('批次清单')
    for group, amounts in summary['summary'].items():
        for key, value in amounts.items():
            check(sum(int(r[key]) for r in batches if r['group'] == group) == value, (group, key))
    scores, tested, reused = {}, {}, set()
    for name, section, pool in [('主对照', 'main', '常规'), ('特殊槽位', 'special', '特殊'), ('事件开关', 'events', '常规')]:
        rows = table(name)
        rosters = json.loads(files[f'验证数据/{pool}独测编成.json'])
        for row in rows:
            key = row['family'], row['actual'], row['opening']
            abilities = rosters[key[0]]['choices'][key[1]]
            check(row['hif'] == ' / '.join(dict.fromkeys(x for x in abilities if x)), key)
            current = {k: v for k, v in row.items() if k.startswith('HIF11_') and not k.startswith('HIF11_off_')}
            if section == 'events':
                check(key not in reused and tested[key] == current, '复用开局')
                reused.add(key)
            else:
                check(key not in tested, '重复开局')
                tested[key] = current
        if section == 'events':
            scores[section] = pairs(rows, 'HIF11_off', stats[section])
        else:
            scores[section] = {v: pairs(rows, v, stats[section][k]) for v, k in [('HIF9', 'nine'), ('HIF10', 'ten')]}
    ranks = table('能力组合')
    for row in ranks:
        for policy in ('common', 'personal'):
            for field in ('rating', 'pass', 'choice'):
                check(row[policy + '_' + field] == row[row[policy] + '_' + field], '能力建议')
        check(row['deployed'] == row['reference_rating'], '启用方案')
    total = 3 * (len(tested) + len(ranks)) + len(reused)
    check(total == summary['summary']['holdout']['episodes'], '独测总数')
    return dict(holdout=total, paired_scores=scores, reused=len(reused), recommendations=len(ranks),
                examples={name: replay(files[f'示例复盘/{name}.html']) for name in ('实带两条', '无词条')},
                selection_training=selection_records(table('选拔全部场次'), table('选拔可空过场次')))


def verify(path):
    files = contents(path)
    model = weights(files, json.loads(files['模型/summary.json']))
    return dict(model=model, **reports(files, model['sha256']), inference_run=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(verify(parser.parse_args().archive), ensure_ascii=False, indent=2))
