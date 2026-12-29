"""识别已给出的像素，服务和执行时限由当前 Maa 任务持有。

日文字表、缩放和坐标约定来自 matto49/hiro-gakumas-hero df0d2ae9
vision/{ocr,simd_ocr}.py (AGPL-3.0-or-later)。只复用 GKH 既有识别器。
"""

import re
import unicodedata
from typing import NamedTuple
from contextlib import contextmanager
from contextvars import ContextVar

import cv2
import numpy as np

SCREEN_SCALE = 1.5
_SIMPLIFIED = str.maketrans(
    "强换查选择认识确战试验费结气动习课讲获领张级时间开关闭门问题说话读买卖价钱饮剧场进还对应实际现发处务员东车运转轮输边过达连补态优胜败负记录设计让训练绩续继绝经给线红约纪细终组织编缘网罗义书页顶项顺须预频颜风飞饰马驱鱼鸟乐兴举产亲亿传伤众华单卫历压变叶听启园围图圣坏块报备头夺奋宽导层岁岛带广库废异弹归忆怀总恶惊惯戏户扩扫护损据挥摄敌无显晓暂术机杂权极构标样树桥检欢测济满灵烧热爱猎环电疗盘盖监码础种积稳竞笔简类紧纯纸绘统维综绿缓缩罚职联脑艺节范药营虑见观规视览觉议许论访证评诉词译诗该详语误请诸谁调谈谢谱贝贡财责贤货质贩贯贵贴贸资赏赖赞赠跃践轻载较辅辈迁远违适递遗邮邻释钟钢银锁锐错键镜长闪闻阳阶阵陆险隐难额馆骑鲜鸣",
    "強換査選択認識確戦試験費結気動習課講獲領張級時間開関閉門問題説話読買売価銭飲劇場進還対応実際現発処務員東車運転輪輸辺過達連補態優勝敗負記録設計譲訓練績続継絶経給線紅約紀細終組織編縁網羅義書頁頂項順須預頻顔風飛飾馬駆魚鳥楽興挙産親億伝傷衆華単衛歴圧変葉聴啓園囲図聖壊塊報備頭奪奮寛導層歳島帯広庫廃異弾帰憶懐総悪驚慣戯戸拡掃護損拠揮摂敵無顕暁暫術機雑権極構標様樹橋検歓測済満霊焼熱愛猟環電療盤蓋監碼礎種積穏競筆簡類緊純紙絵統維総緑緩縮罰職聯脳芸節範薬営慮見観規視覧覚議許論訪証評訴詞訳詩該詳語誤請諸誰調談謝譜貝貢財責賢貨質販貫貴貼貿資賞頼賛贈躍践軽載較輔輩遷遠違適逓遺郵隣釈鐘鋼銀鎖鋭錯鍵鏡長閃聞陽階陣陸険隠難額館騎鮮鳴",
)
_reader = ContextVar('production_ocr')


class Point(NamedTuple):
    x: int
    y: int


class Box(NamedTuple):
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self):
        return Point((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def top_left(self):
        return Point(self.x1, self.y1)

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    @property
    def xywh(self):
        return self.x1, self.y1, self.w, self.h


class Text(NamedTuple):
    text: str
    rect: Box
    conf: float = 1.0


@contextmanager
def bind_ocr(read_ocr, *, read_line=None):
    """任务嵌套时各自使用自己的 Maa 读框回调。单行优先复用已有 SIMD 服务。"""
    if read_line is None:
        from agent.live_decision.simd_ocr import read_optional_simd_ocr

        read_line = read_optional_simd_ocr
    token = _reader.set((read_ocr, read_line))
    try:
        yield
    finally:
        _reader.reset(token)


def engine():
    """单行及页面布局使用 SIMD 约定，识别服务的选择仍在 Maa 侧。"""
    return 'simd'


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _pixels(image, scale):
    gray = _gray(image)
    scale = min(scale, 2000 / max(gray.shape))
    if scale != 1:
        size = tuple(max(1, round(n * scale)) for n in reversed(gray.shape))
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, size, interpolation=method)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _project(value, source, target):
    return min(target, max(0, round(float(value) * target / source)))


def _read(image, scale, *, single=False):
    if not getattr(image, 'size', 0):
        return []
    read_boxes, read_line = _reader.get()
    pixels = _pixels(image, scale)
    rows = read_line(pixels, {'only_rec': True}) if single else ()
    ph, pw = pixels.shape[:2]
    h, w = image.shape[:2]
    output = []
    for row in rows or read_boxes(pixels):
        value = row.text.translate(_SIMPLIFIED).strip()
        if not value:
            continue
        x, y, width, height = row.box
        left, right = _project(x, pw, w), _project(x + width, pw, w)
        top, bottom = _project(y, ph, h), _project(y + height, ph, h)
        if left < right and top < bottom:
            output.append((value, float(row.score), (left, top, right, bottom)))
    return sorted(output, key=lambda row: (row[2][1], row[2][0]))


def ocr_boxes(img, *, scale=3.0, languages=('ja-JP', 'en-US')):
    return _read(img, scale)


def ocr_line(img, *, scale=3.0, languages=('ja-JP', 'en-US')):
    return ''.join(value for value, _, _ in _read(img, scale, single=True))


def ocr(img, *, scale=3.0, languages=('ja-JP', 'en-US')):
    return [(value, score) for value, score, _ in ocr_boxes(img, scale=scale, languages=languages)]


def sanitize(text):
    return unicodedata.normalize('NFKC', text).replace('ó', '6').replace('ą', 'a')


def screen_texts(img, rect=None, *, scale=SCREEN_SCALE):
    """将局部读数还原到整帧。同行按框中心所在的 12 像素带分组。"""
    if img is None:
        return []
    x = y = 0
    if rect is not None:
        x, y, w, h = map(int, getattr(rect, 'xywh', rect))
        img = img[y:y + h, x:x + w]
    labels = [
        Text(sanitize(value), Box(x + left, y + top, x + right, y + bottom), confidence)
        for value, confidence, (left, top, right, bottom) in ocr_boxes(img, scale=scale)
    ]
    return sorted(labels, key=lambda label: (label.rect.center.y // 12, label.rect.center.x))


def find_text(img, match, rect=None):
    predicate = (lambda value: match in value) if isinstance(match, str) else match
    return next((label for label in screen_texts(img, rect) if predicate(label.text)), None)


def ocr_health():
    """仅供选行动重读后仍无选项的旧分支区分读空与识别故障。"""
    probe = np.full((60, 200, 3), 255, np.uint8)
    cv2.putText(probe, '123', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    try:
        text = ''.join(value for value, _, _ in ocr_boxes(probe, scale=1, languages=('en-US',)))
    except Exception as error:
        return f'{type(error).__name__}: {error}'
    return None if '123' in text.replace(' ', '') else f'自检图读成 {text!r}'


def ocr_batch(crops, *, scale=3.0, languages=('ja-JP', 'en-US')):
    return [''.join(t for t, _ in ocr(crop, scale=scale, languages=languages)) for crop in crops]


def ocr_text(img, **kw):
    return ' '.join(t for t, _ in ocr(img, **kw))


def digits_image(img, *, white_min=200):
    _, mask = cv2.threshold(_gray(img), white_min, 255, cv2.THRESH_BINARY_INV)
    return cv2.copyMakeBorder(mask, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _first_number(value, table):
    match = re.search(r'\d+', value.translate(table))
    return int(match[0]) if match else None


def ocr_int(img, **kw):
    return _first_number(ocr_text(img, **kw), str.maketrans('Oo', '00', ','))


def ocr_digits(img, *, white_min=200, scale=3.0):
    image = digits_image(img, white_min=white_min)
    value = ocr_text(image, scale=scale, languages=('en-US',))
    return _first_number(value, str.maketrans('OolI', '0011', ','))
