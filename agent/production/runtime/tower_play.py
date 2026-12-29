"""Maa 普通塔和重放使用的单帧判页。导航动作和结算由当前任务持有。

塔内判页条件对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/tower_play.py
（AGPL-3.0-or-later）。通用判页不接受只靠左侧名次列推断的塔排名。
"""

from agent.production.runtime.frame import screen_texts


def contest_page(texts) -> bool:
    """主卡片和左侧偶像之路入口必须在同一帧。底栏也有同名标签。"""
    card = road = False
    for row in texts:
        y = row.rect.center.y
        label = row.text
        if 840 <= y <= 950 and 'コンテスト' in label:
            card = True
        if y < 1000 and ('への道' in label or 'ヘの道' in label or label.strip() == 'アイドル'):
            road = True
        if card and road:
            return True
    return False


def _next_button(img) -> bool:
    from agent.production.vision.ui_templates import tpl

    try:
        return bool(tpl('Common.ButtonNext').exists(img))
    except Exception:
        # 坏帧或模板不可用不能构成名次页的补充证据。
        return False


def _tower_page(img):
    from agent.production.vision.pages import _texts
    from agent.production.vision.tower import tower_page

    return tower_page(img, _texts(img), in_tower=True)


def tower_classify(img):
    """只在塔入口纠正通用判页的三种失配，不据此确认按键或分数。"""
    from agent.production.vision.classify import PageHit, classify

    hit = classify(img)
    if hit.name == 'unknown' and _next_button(img):
        # 过关徽章过亮时「位」可能缺失，排名行和「次へ」仍可见。
        page = _tower_page(img)
        if page and page[0] == 'TOWER_RANKING':
            return PageHit(page[0], 'page_ocr', fields=page[1])
    if hit.name in ('commu', 'unknown') and contest_page(screen_texts(img)):
        return PageHit('TOWER_CONTEST', 'ocr')
    if hit.name == 'DIALOG':
        fields = hit.fields or {}
        title = (fields.get('title') or '').replace('ヘの道', 'への道')
        if fields.get('kind') == 'produce_resume' and 'への道' in title:
            for row in screen_texts(img):
                if row.rect.y1 > 1000 and row.text.strip() == '再開する':
                    return PageHit('TOWER_RESUME', 'ocr', fields={'resume': tuple(row.rect.center)})
    return hit


def exam_over(img) -> bool:
    """失败名次页不含「次へ」。仍有回合标记时不把底图当作结算。"""
    from agent.production.vision.hif import _match
    from agent.production.vision.tower import TURNS_MIN

    if _match(img, 'hif_exam_remaining_turns', (0, 0, 160, 45))[0] >= TURNS_MIN:
        return False
    page = _tower_page(img)
    return page is not None and page[0] in ('TOWER_RANKING', 'TOWER_RESULT')
