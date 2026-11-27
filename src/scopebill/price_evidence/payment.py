"""增项付款单签发与保函余额对账。

金额单位统一为整数元。流程：
1. 缺见证（缺测 photos/works 或 photos<works）的单据保持暂停，不出付款单。
2. 见证齐的单据按作业区匹配共用保函；保函过期或无保函转人工。
3. 用成熟追偿实绩训练损失率、用独立校准段取单侧上界；保函历史实绩不足转人工。
4. 拟付款按损失上界占用保函额度，尽量足额；余额不足时按上界反推可付金额。
5. 重跑时沿用已签发的付款单，不重复签发。
"""

from dataclasses import replace
from hashlib import blake2s
from math import ceil, floor, sqrt
from statistics import mean

from ..approval_dates.contracts import WindowRule
from .contracts import (Guarantee, GuaranteeLedger, LossModel, MAX_LOSS_RATE, MIN_GUARANTEE_LABELS,
                        MIN_MODEL_LABELS, MIN_LOSS_RATE, LOSS_UPPER_Z, PaymentOrder, PaymentPlan,
                        Recovery)


PAYMENT_YUAN_PER_WORK = 1000


def emit_bytes(value):
    from json import dumps
    return dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def claim_amount(measurements):
    extra_pct = measurements['extra_pct']
    works = measurements['works']
    if extra_pct is None or works is None:
        return None
    return int(round(extra_pct / 100 * works * PAYMENT_YUAN_PER_WORK))


def witness_complete(measurements, missing):
    """见证齐：按增项附件核对单每个作业项至少两张照片，即 photos >= 2*works。"""
    if {'photos', 'works'} & set(missing):
        return False
    photos = measurements['photos']
    works = measurements['works']
    if photos is None or works is None:
        return False
    return photos >= 2 * works


def _shrink_rate(loss, paid, prior_paid, floor):
    return max(floor, min(MAX_LOSS_RATE, (loss + prior_paid * floor) / (paid + prior_paid)))


def _upper_from_calibration(calibration, prior_rate):
    if not calibration:
        return prior_rate
    paid = sum(item.paid for item in calibration)
    loss = sum(item.loss for item in calibration)
    observed = loss / paid if paid else prior_rate
    rates = [item.loss_rate for item in calibration]
    spread = sqrt(sum((rate - mean(rates)) ** 2 for rate in rates) / max(1, len(rates) - 1))
    standard_error = spread / sqrt(len(rates))
    upper = max(prior_rate, observed + LOSS_UPPER_Z * standard_error, max(rates))
    return min(MAX_LOSS_RATE, max(MIN_LOSS_RATE, upper))


def train_loss_model(recoveries, rule=None):
    """用成熟追偿实绩训练损失上界。

    付款日落在拟合/校准窗口、且到账早于该窗口终点的实绩才可作标签；
    晚于封窗到账的实绩单独登记为 LATE_ARRIVAL，绝不进入标签，防止未来信息泄漏。
    损失率按保函分别训练、单独校准，并以全模型先验收缩。
    """
    active = rule or WindowRule.standard(allow_censor=False)
    spans = dict(active.folds())
    buckets = {'train': [], 'calibration': []}
    excluded = []
    for recovery in sorted(recoveries, key=lambda item: (item.day, item.key)):
        placed = None
        for name in ('train', 'calibration'):
            span = spans[name]
            if recovery.day in span:
                if recovery.arrival_day >= span.end:
                    excluded.append((recovery.key, 'LATE_ARRIVAL'))
                elif recovery.arrival_day < recovery.day:
                    excluded.append((recovery.key, 'REVERSED_ARRIVAL'))
                else:
                    placed = name
                break
        if placed is None:
            if not any(recovery.day in span for span in spans.values()):
                excluded.append((recovery.key, 'UNSCHEDULED'))
            continue
        buckets[placed].append(recovery)

    train = buckets['train']
    calibration = buckets['calibration']
    by_guarantee = {}
    for recovery in train:
        by_guarantee[recovery.guarantee] = by_guarantee.get(recovery.guarantee, 0) + 1
    labels_by_guarantee = tuple(sorted(by_guarantee.items()))

    train_paid = sum(item.paid for item in train)
    train_loss = sum(item.loss for item in train)
    calibration_paid = sum(item.paid for item in calibration)
    calibration_loss = sum(item.loss for item in calibration)
    prior_paid = mean(item.paid for item in train) if train else 1.0

    available = len(train) >= MIN_MODEL_LABELS and len(calibration) >= 1
    if not available:
        return LossModel('sparse-loss', MIN_LOSS_RATE, MIN_LOSS_RATE, len(train), len(calibration),
                         train_paid, train_loss, calibration_paid, calibration_loss,
                         labels_by_guarantee, (), tuple(excluded), False)

    # 全模型先验：拟合期按付款额加权的损失率，向下以保底平滑。
    global_floor = MIN_LOSS_RATE
    global_rate = _shrink_rate(train_loss, train_paid, prior_paid, global_floor)
    global_upper = _upper_from_calibration(calibration, global_rate)

    # 单保函：在全局先验与自身校准之间取上界。
    # 只有自身拟合与校准都达到门槛才允许收紧到自身上界，否则退回全局上界。
    guarantees = sorted({item.guarantee for item in train + calibration})
    per_guarantee = {}
    for guarantee in guarantees:
        own_train = [item for item in train if item.guarantee == guarantee]
        own_cal = [item for item in calibration if item.guarantee == guarantee]
        own_paid = sum(item.paid for item in own_train)
        own_loss = sum(item.loss for item in own_train)
        own_prior = mean(item.paid for item in own_train) if own_train else prior_paid
        own_rate = _shrink_rate(own_loss, own_paid, own_prior, global_rate)
        if len(own_train) >= MIN_GUARANTEE_LABELS and len(own_cal) >= 1:
            # 自身样本成熟时用自身上界；不向全局上界收口，避免低估高风险保函。
            per_guarantee[guarantee] = _upper_from_calibration(own_cal, own_rate)
        else:
            per_guarantee[guarantee] = global_upper
    rates = tuple(sorted(per_guarantee.items()))
    upper_rate = max(rates_value for _, rates_value in rates) if rates else global_upper

    return LossModel('loss-upper-bound', upper_rate, global_rate, len(train), len(calibration),
                     train_paid, train_loss, calibration_paid, calibration_loss,
                     labels_by_guarantee, rates, tuple(excluded), True)


def match_guarantee(guarantees, cohort, as_of, model):
    """为作业区挑一张可用的共用保函。

    返回 (guarantee, state, reason)：可用时 state 为 None；否则给出转人工的原因。
    """
    covering = [unit for unit in guarantees if unit.covers(cohort)]
    if not covering:
        return None, '人工判读', 'NO_GUARANTEE'
    covering.sort(key=lambda unit: (unit.cohort is None, unit.key))
    active = [unit for unit in covering if unit.active_on(as_of)]
    if not active:
        return None, '人工判读', 'GUARANTEE_EXPIRED'
    if not model.available:
        return None, '人工判读', 'UNCALIBRATED_MODEL'
    mature = [unit for unit in active if model.mature_for(unit.key)]
    if not mature:
        return None, '人工判读', 'IMMATURE_HISTORY'
    return mature[0], None, None


def loss_bound(amount, rate):
    if amount <= 0:
        return 0
    return min(amount, ceil(amount * rate))


def order_id_for(key, guarantee, claim):
    digest = blake2s(emit_bytes((key, guarantee, claim, PAYMENT_YUAN_PER_WORK)), digest_size=6).hexdigest()
    return f'PO-{digest}'


def sign_payments(rows, guarantees, recoveries, as_of, *, prior=(), rule=None):
    """根据当班单据签发付款单并对账保函余额。"""
    model = train_loss_model(recoveries, rule)
    guarantees = tuple(sorted(guarantees, key=lambda unit: unit.key))
    guarantee_keys = {unit.key for unit in guarantees}
    live_keys = {row['key'] for row in rows}
    # 只沿用仍在当班的已签发付款单；上一班已结清或撤下的单不再占额度。
    carried_prior = [order for order in prior if order.key in live_keys]
    if len({order.key for order in carried_prior}) != len(carried_prior):
        raise ArithmeticError('付款单预载记录重复')

    # 每张保函先记入已付未结及其损失上界，再按单据排序签发。
    state = {unit.key: {'outstanding_bound': loss_bound(unit.outstanding, model.rate_for(unit.key)),
                        'used': 0, 'bound': 0, 'count': 0, 'balance': unit.balance,
                        'outstanding': unit.outstanding} for unit in guarantees}
    for ledger in state.values():
        if ledger['outstanding_bound'] > ledger['balance']:
            raise ArithmeticError('已付未结损失上界已超过保函有效余额')
    orders = []
    handled = set()

    def headroom(guarantee_key):
        ledger = state[guarantee_key]
        return ledger['balance'] - ledger['outstanding_bound'] - ledger['bound']

    def reserve(guarantee_key, amount):
        room = headroom(guarantee_key)
        bound_rate = model.rate_for(guarantee_key)
        if room <= 0 or amount <= 0:
            return 0, 0
        full_bound = loss_bound(amount, bound_rate)
        if full_bound <= room:
            return amount, full_bound
        if bound_rate <= 0:
            return amount, 0
        affordable = min(amount, floor(room / bound_rate))
        bound = loss_bound(affordable, bound_rate)
        while bound > room and affordable > 0:
            affordable -= 1
            bound = loss_bound(affordable, bound_rate)
        return affordable, bound

    def emit(order, reserve_it=True):
        orders.append(order)
        handled.add(order.key)
        if reserve_it and order.state in ('已签发', '部分付款') and order.guarantee in state:
            ledger = state[order.guarantee]
            ledger['bound'] += order.loss_bound
            ledger['used'] += order.amount
            ledger['count'] += 1

    # 先重放上一班已签发的付款单，锁定其占用并避免重复签发。
    for order in sorted(carried_prior, key=lambda item: item.key):
        if order.guarantee and order.guarantee not in guarantee_keys:
            raise ValueError('沿用付款单引用了未知保函')
        emit(replace(order, carried=True), reserve_it=True)

    # 按规则分类：缺见证暂停、缺申领依据或保函不可用转人工，其余进入付款候选。
    candidates = []
    for row in sorted(rows, key=lambda item: item['key']):
        if row['key'] in handled:
            continue
        measurements = row['measurements']
        missing = tuple(row.get('unmeasured') or ())
        claim = claim_amount(measurements)
        if not witness_complete(measurements, missing):
            emit(PaymentOrder('', row['key'], '', claim or 0, 0, 0, '暂停', 'NO_WITNESS'))
            continue
        if claim is None:
            emit(PaymentOrder('', row['key'], '', 0, 0, 0, '人工判读', 'MISSING_CLAIM_BASIS'))
            continue
        guarantee, blocked_state, reason = match_guarantee(guarantees, row['zone'], as_of, model)
        if guarantee is None:
            emit(PaymentOrder('', row['key'], '', claim, 0, 0, blocked_state, reason))
            continue
        candidates.append((guarantee, claim, row))

    # 见证齐的款尽量足额：金额小的先占损上界，能在额度内付清就先付清。
    candidates.sort(key=lambda item: (item[0].key, item[1], item[2]['key']))
    for guarantee, claim, row in candidates:
        amount, bound = reserve(guarantee.key, claim)
        if amount <= 0:
            emit(PaymentOrder('', row['key'], guarantee.key, claim, 0, 0, '候补', 'GUARANTEE_HEADROOM_LOW'))
            continue
        paid_state = '已签发' if amount >= claim else '部分付款'
        emit(PaymentOrder(order_id_for(row['key'], guarantee.key, claim), row['key'], guarantee.key,
                          claim, amount, bound, paid_state,
                          'WITNESS_COMPLETE' if amount >= claim else 'HEADROOM_PARTIAL'))

    ledger = tuple(
        GuaranteeLedger(unit.key, unit.balance, state[unit.key]['outstanding'],
                        state[unit.key]['outstanding_bound'], state[unit.key]['used'],
                        state[unit.key]['bound'], headroom(unit.key), state[unit.key]['count'])
        for unit in guarantees)

    total_claim = sum(order.claim for order in orders)
    total_paid = sum(order.amount for order in orders)
    total_bound = sum(order.loss_bound for order in orders)
    newly = sum(1 for order in orders if not order.carried and order.state in ('已签发', '部分付款'))
    stamp = blake2s(emit_bytes((
        model.method, model.upper_rate, model.rates, model.train, model.calibration,
        [(unit.key, unit.balance, unit.outstanding, unit.expiry_day) for unit in guarantees],
        # 凭证指纹只记生效结果，不含「沿用」标记，重跑沿用不改变已签发凭证。
        [(order.order_id, order.key, order.guarantee, order.claim, order.amount, order.loss_bound, order.state)
         for order in sorted(orders, key=lambda item: (item.key, item.order_id))],
        as_of,
    )), digest_size=8).hexdigest()
    return PaymentPlan(tuple(orders), ledger, model, total_claim, total_paid, total_bound, newly, stamp)


def payment_evidence(plan):
    """付款单与保函对账的展示行，供价证登记环节导出。"""
    rows = []
    for order in sorted(plan.orders, key=lambda item: item.key):
        rows.append({'付款单': order.order_id or '—', '关联单据': order.key, '保函': order.guarantee or '—',
                     '申领额': order.claim, '付款额': order.amount, '损失上界': order.loss_bound,
                     '付款处置': order.state, '付款原因': order.reason,
                     '重跑沿用': '是' if order.carried else '否'})
    return rows


def reconciliation_evidence(plan):
    rows = [{'核对项': '损失模型', '数量': plan.model.method},
            {'核对项': '拟合实绩', '数量': plan.model.train},
            {'核对项': '校准实绩', '数量': plan.model.calibration},
            {'核对项': '本次签发', '数量': plan.newly_issued},
            {'核对项': '申领合计', '数量': plan.total_claim},
            {'核对项': '付款合计', '数量': plan.total_paid},
            {'核对项': '损失上界合计', '数量': plan.total_loss_bound}]
    rows.extend({'核对项': '保函 ' + ledger.key, '数量': ledger.balance} for ledger in plan.ledger)
    return rows


def ledger_evidence(plan):
    return [{'保函': unit.key, '有效余额': unit.balance, '已付未结': unit.outstanding,
             '已付未结上界': unit.outstanding_bound, '本期付款': unit.new_paid,
             '本期占损上界': unit.new_bound, '可用结余': unit.closing,
             '签发单量': unit.signed_orders}
            for unit in plan.ledger]


ORDER_FIELDS = ('order_id', 'key', 'guarantee', 'claim', 'amount', 'loss_bound', 'state', 'reason')


def encode_orders(plan):
    """把当前生效的已签发付款单（含重跑沿用）序列化为可回传的凭证行。"""
    return [{name: getattr(order, name) for name in ORDER_FIELDS}
            for order in sorted(plan.orders, key=lambda item: item.key)
            if order.state in ('已签发', '部分付款')]


def decode_orders(rows):
    """从上一班凭证回读已签发付款单，重跑时沿用而非重复签发。"""
    orders = []
    for row in rows:
        try:
            orders.append(PaymentOrder(row['order_id'], row['key'], row['guarantee'], int(row['claim']),
                                       int(row['amount']), int(row['loss_bound']), row['state'], row['reason'],
                                       carried=True))
        except (KeyError, TypeError, ValueError) as rejected:
            raise ValueError('付款单凭证字段不完整') from rejected
    return tuple(orders)


def _integer(value, field):
    if value is None or isinstance(value, bool) or not isinstance(value, (int, str, float)):
        raise ValueError(f'{field} 应为整数')
    try:
        measured = int(str(value).strip())
    except (TypeError, ValueError) as rejected:
        raise ValueError(f'{field} 应为整数') from rejected
    if measured != float(str(value).strip()):
        raise ValueError(f'{field} 应为整数')
    return measured


def decode_guarantees(rows):
    guarantees = []
    for row in rows:
        try:
            key = str(row['key'])
            cohort = row.get('cohort')
            guarantees.append(Guarantee(key, None if cohort in (None, '', '*') else str(cohort),
                                        _integer(row['balance'], 'balance'),
                                        _integer(row.get('outstanding', 0), 'outstanding'),
                                        _integer(row['expiry_day'], 'expiry_day')))
        except (KeyError, TypeError, ValueError) as rejected:
            raise ValueError('保函字段不完整或不是整数') from rejected
    if len({unit.key for unit in guarantees}) != len(guarantees):
        raise ValueError('保函编号不能重复')
    return tuple(guarantees)


def decode_recoveries(rows):
    recoveries = []
    for row in rows:
        try:
            recoveries.append(Recovery(str(row['key']), str(row['guarantee']),
                                       _integer(row['day'], 'day'), _integer(row['arrival_day'], 'arrival_day'),
                                       _integer(row['paid'], 'paid'), _integer(row['recovered'], 'recovered')))
        except (KeyError, TypeError, ValueError) as rejected:
            raise ValueError('追偿实绩字段不完整或不是整数') from rejected
    if len({item.key for item in recoveries}) != len(recoveries):
        raise ValueError('追偿实绩编号不能重复')
    return tuple(recoveries)


# 样例保函额度（元）。按作业区共用一个号码，另有一张跨区共用保函。
SAMPLE_GUARANTEES = {
    '公寓区': (40000, 8000, 240),
    '停车库': (25000, 6000, 240),
    '商业楼': (30000, 9000, 240),
}
SAMPLE_GENERAL_GUARANTEE = ('保函-共用', 12000, 0, 95)  # 到期日 95，当班 96 已过期


def sample_guarantees():
    """按作业区生成样例共用保函。未登记作业区回落跨区保函。"""
    units = [Guarantee(f'保函-{cohort}', cohort, balance, outstanding, expiry)
             for cohort, (balance, outstanding, expiry) in sorted(SAMPLE_GUARANTEES.items())]
    name, balance, outstanding, expiry = SAMPLE_GENERAL_GUARANTEE
    units.append(Guarantee(name, None, balance, outstanding, expiry))
    return tuple(units)


def sample_recoveries(history):
    """由历史成熟实绩折算样例追偿实绩。

    标签 0（已核实正常）视为全额回收，标签 1（需复核）按 40% 回收，
    到账日取该单的结果日，用于复算训练与校准。未登记作业区归入跨区保函。
    """
    units = sample_guarantees()
    known = {unit.cohort for unit in units if unit.cohort is not None}
    general = next(unit.key for unit in units if unit.cohort is None)
    recoveries = []
    for record in sorted(history, key=lambda item: (item.day, item.key)):
        if record.result_day is None or record.outcome not in (0, 1):
            continue
        paid = claim_amount({'extra_pct': record.extra_pct, 'works': record.works})
        if not paid:
            continue
        recovered = paid if record.outcome == 0 else int(round(paid * .4))
        guarantee = f'保函-{record.cohort}' if record.cohort in known else general
        recoveries.append(Recovery(record.key, guarantee, record.day, record.result_day, paid, recovered))
    return tuple(recoveries)
