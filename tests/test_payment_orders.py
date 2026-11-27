from dataclasses import replace
import pytest

from scopebill.approval_dates.contracts import WindowRule
from scopebill.price_evidence.contracts import (Guarantee, GuaranteeLedger, PaymentOrder,
                                                Recovery)
from scopebill.price_evidence.payment import (claim_amount, decode_guarantees, decode_orders,
                                              decode_recoveries, encode_orders,
                                              ledger_evidence, loss_bound, match_guarantee,
                                              sign_payments, train_loss_model, witness_complete)
from scopebill.pipeline import execute, open_fixture, preview


def measures(extra_pct=40, photos=10, works=10, revisions=4, quote_age=30, vendor_lag=20):
    return {'extra_pct': extra_pct, 'revisions': revisions, 'photos': photos,
            'quote_age': quote_age, 'works': works, 'vendor_lag': vendor_lag}


def ticket(key, *, zone='甲区', state='观察', extra_pct=40, photos=20, works=10, missing=()):
    return {'key': key, 'zone': zone, 'state': state, 'estimate': .6, 'hits': [],
            'unmeasured': list(missing), 'measurements': measures(extra_pct=extra_pct, photos=photos, works=works)}


def recovery(key, guarantee, day, arrival, paid=1000, recovered=500):
    return Recovery(key, guarantee, day, arrival, paid, recovered)


def history(labels_per_guarantee=('保函-甲区',), spread=(.5, .6, .7)):
    """构造拟合期、校准期各若干条成熟追偿实绩。"""
    rows = []
    index = 0
    for guarantee in labels_per_guarantee:
        for day, rate in zip((5, 10, 15, 20, 25, 30, 35, 38), spread * 3):
            index += 1
            paid = 1000
            rows.append(recovery(f'{guarantee}-T{index}', guarantee, day, day + 1, paid, int(paid * (1 - rate))))
            rows.append(recovery(f'{guarantee}-C{index}', guarantee, day + 44, day + 45, paid, int(paid * (1 - rate))))
    return rows


def test_claim_uses_percent_of_works_and_rejects_missing_basis():
    assert claim_amount(measures(extra_pct=40, works=10)) == 4000
    assert claim_amount({'extra_pct': None, 'works': 10}) is None


def test_witness_rule_requires_two_photos_per_work():
    assert witness_complete(measures(photos=20, works=10), ()) is True
    assert witness_complete(measures(photos=19, works=10), ()) is False
    assert witness_complete(measures(photos=20, works=10), ('photos',)) is False


def test_late_arrival_after_window_close_is_never_a_label():
    # TRAP-42/损失预测：到账日晚于封窗终点的实绩进入隔离，不参与训练。
    rule = WindowRule.standard()
    on_time = recovery('ok', '保函-甲区', 10, 11, 1000, 400)
    late = recovery('late', '保函-甲区', 10, 40, 1000, 400)  # 到账日 40 = 拟合窗口终点
    model = train_loss_model([on_time, late], rule)
    assert ('late', 'LATE_ARRIVAL') in model.excluded
    assert model.train == 1
    assert dict(model.labels_by_guarantee) == {'保函-甲区': 1}


def test_out_of_window_recovery_is_ignored_entirely():
    model = train_loss_model([recovery('stray', '保函-甲区', 63, 64)], WindowRule.standard())
    assert model.train == 0 and ('stray', 'UNSCHEDULED') in model.excluded


def test_loss_upper_bound_grows_with_calibration_error():
    stable = train_loss_model(history(spread=(.5, .5, .5)), WindowRule.standard())
    noisy = train_loss_model(history(spread=(.1, .5, .9)), WindowRule.standard())
    assert noisy.upper_rate >= stable.upper_rate
    assert noisy.upper_rate <= 1.0 and stable.floor_rate >= .05


def test_sparse_model_forces_manual_review():
    thin = train_loss_model([recovery('a', '保函-甲区', 10, 11)], WindowRule.standard())
    assert not thin.available
    guarantee = Guarantee('保函-甲区', '甲区', 10000, 0, 240)
    matched, state, reason = match_guarantee((guarantee,), '甲区', 96, thin)
    assert matched is None and state == '人工判读' and reason == 'UNCALIBRATED_MODEL'


def test_expired_guarantee_and_unknown_region_go_manual():
    model = train_loss_model(history(), WindowRule.standard())
    expired = Guarantee('保函-甲区', '甲区', 10000, 0, 90)
    assert match_guarantee((expired,), '甲区', 96, model) == (None, '人工判读', 'GUARANTEE_EXPIRED')
    assert match_guarantee((), '乙区', 96, model) == (None, '人工判读', 'NO_GUARANTEE')


def test_guarantee_without_mature_labels_goes_manual():
    model = train_loss_model(history(('保函-甲区',)), WindowRule.standard())
    fresh = Guarantee('保函-乙区', '乙区', 10000, 0, 240)
    assert match_guarantee((fresh,), '乙区', 96, model) == (None, '人工判读', 'IMMATURE_HISTORY')


def test_witness_complete_claims_are_paid_in_full_when_guarantee_allows():
    model_rows = history()
    guarantee = Guarantee('保函-甲区', '甲区', 100000, 0, 240)
    plan = sign_payments([ticket('T1'), ticket('T2', extra_pct=30)], (guarantee,), model_rows, 96)
    paid = [order for order in plan.orders if order.state in ('已签发', '部分付款')]
    assert len(paid) == 2
    assert all(order.amount == order.claim for order in paid)
    assert plan.newly_issued == 2


def test_shared_guarantee_counts_outstanding_and_new_payments_below_balance():
    # 共用保函：已付未结上界 + 本次损失上界 ≤ 有效余额。
    guarantee = Guarantee('保函-共用', None, 5000, 2000, 240)
    plan = sign_payments([ticket(f'T{i}') for i in range(5)], (guarantee,), history(), 96)
    ledger = plan.ledger[0]
    assert ledger.outstanding_bound + ledger.new_bound + ledger.closing == ledger.balance
    assert ledger.closing >= 0
    assert ledger.outstanding_bound == loss_bound(guarantee.outstanding, plan.model.upper_rate)
    for order in plan.orders:
        assert order.loss_bound <= order.claim


def test_missing_witness_still_pauses_and_is_not_paid():
    guarantee = Guarantee('保函-甲区', '甲区', 100000, 0, 240)
    plan = sign_payments([ticket('NOWIT', photos=2, works=10)], (guarantee,), history(), 96)
    order = plan.orders[0]
    assert order.state == '暂停' and order.reason == 'NO_WITNESS' and order.amount == 0


def test_partial_payment_when_headroom_is_short_but_loss_bound_capped():
    guarantee = Guarantee('保函-甲区', '甲区', 3000, 0, 240)
    plan = sign_payments([ticket('BIG', extra_pct=80, photos=40, works=20)], (guarantee,), history(), 96)
    order = plan.orders[0]
    assert order.state in ('已签发', '部分付款')
    assert plan.ledger[0].closing >= 0
    assert plan.ledger[0].new_bound <= 3000


def test_rerun_does_not_double_issue_with_prior_receipt():
    dataset = open_fixture()
    first = execute(dataset['records'])
    prior = decode_orders(first['payments']['orders'])
    second = execute(dataset['records'], prior_payments=prior)
    # 重跑沿用已签发付款单：不再新增，保函占用与首次一致。
    assert second['payments']['newly_issued'] == 0
    assert second['payments']['orders'] == first['payments']['orders']
    assert second['payments']['guarantees'] == first['payments']['guarantees']
    assert second['payments']['total_paid'] == first['payments']['total_paid']
    assert second['payments']['total_loss_bound'] == first['payments']['total_loss_bound']


def test_payment_ledger_ties_to_balance_and_claims():
    report = preview()
    payments = report['payments']
    assert payments['total_paid'] == sum(order['amount'] for order in payments['orders'])
    assert payments['total_loss_bound'] == sum(order['loss_bound'] for order in payments['orders'])
    assert all(row['可用结余'] >= 0 for row in payments['guarantees'])
    assert all(row['已付未结上界'] + row['本期占损上界'] + row['可用结余'] == row['有效余额']
               for row in payments['guarantees'])


def test_unbalanced_guarantee_ledger_cannot_be_signed():
    with pytest.raises(ArithmeticError, match='保函'):
        GuaranteeLedger('保函-甲区', 1000, 0, 300, 500, 200, 400, 1)


def test_payment_order_never_exceeds_claim():
    with pytest.raises(ValueError, match='付款金额'):
        PaymentOrder('PO-1', 'T1', '保函-甲区', 1000, 1200, 500, '已签发', 'WITNESS_COMPLETE')


def test_guarantee_contract_rejects_negative_and_overdrawn_outstanding():
    with pytest.raises(ValueError, match='有效余额'):
        Guarantee('保函-甲区', '甲区', -1, 0, 240)
    with pytest.raises(ValueError, match='已付未结'):
        Guarantee('保函-甲区', '甲区', 100, 200, 240)


def test_recovery_contract_rejects_reversed_arrival_and_over_recovery():
    with pytest.raises(ValueError, match='到账日'):
        Recovery('R1', '保函-甲区', day=10, arrival_day=9, paid=100, recovered=100)
    with pytest.raises(ValueError, match='回收'):
        Recovery('R1', '保函-甲区', day=10, arrival_day=11, paid=100, recovered=-5)


def test_per_guarantee_loss_rate_uses_own_calibration():
    rows = []
    for guarantee, rate in (('保函-甲区', .2), ('保函-乙区', .8)):
        for index, day in enumerate((5, 10, 15, 20)):
            rows.append(recovery(f'{guarantee}-T{index}', guarantee, day, day + 1, 1000, int(1000 * (1 - rate))))
        rows.append(recovery(f'{guarantee}-C', guarantee, 50, 51, 1000, int(1000 * (1 - rate))))
    model = train_loss_model(rows, WindowRule.standard())
    assert model.available
    assert model.rate_for('保函-乙区') > model.rate_for('保函-甲区')
    assert model.rate_for('保函-乙区') <= 1


def test_partial_payment_keeps_claim_reason_and_ids_stable():
    guarantee = Guarantee('保函-商业楼', '商业楼', 9000, 0, 240)
    rows = [ticket('SC-A', zone='商业楼', extra_pct=30, photos=20, works=10),
            ticket('SC-B', zone='商业楼', extra_pct=80, photos=38, works=19)]
    plan = sign_payments(rows, (guarantee,), history(('保函-商业楼',)), 96)
    by_key = {order.key: order for order in plan.orders}
    assert by_key['SC-A'].state == '已签发'
    assert by_key['SC-B'].state == '部分付款'
    assert by_key['SC-B'].reason == 'HEADROOM_PARTIAL'
    assert by_key['SC-B'].amount < by_key['SC-B'].claim
    assert plan.ledger[0].closing >= 0


def test_api_accepts_self_supplied_guarantees_and_recoveries():
    from scopebill.entry import app
    from scopebill.variation_forms.service import load_samples
    from scopebill.approval_dates.service import build_windows

    fixture = open_fixture()
    history_rows = load_samples(fixture['records'], fixture['as_of']).entries
    windows = build_windows(history_rows)
    from scopebill.price_evidence.payment import sample_recoveries
    recovered = sample_recoveries(windows.train + windows.calibration + windows.replay)
    payload = {
        'records': fixture['records'],
        'guarantees': [{'key': '保函-公寓区', 'cohort': '公寓区', 'balance': 50000,
                        'outstanding': 0, 'expiry_day': 240}],
        'recoveries': [{'key': item.key, 'guarantee': item.guarantee, 'day': item.day,
                        'arrival_day': item.arrival_day, 'paid': item.paid, 'recovered': item.recovered}
                       for item in recovered],
    }
    result = app.test_client().post('/api/scopebill/run', json=payload)
    assert result.status_code == 200
    payments = result.get_json()['payments']
    assert [row['保函'] for row in payments['guarantees']] == ['保函-公寓区']



def test_decode_helpers_reject_malformed_receipts():
    with pytest.raises(ValueError, match='保函编号'):
        decode_guarantees([{'key': 'G', 'balance': 100, 'expiry_day': 1},
                           {'key': 'G', 'balance': 100, 'expiry_day': 1}])
    with pytest.raises(ValueError, match='整数'):
        decode_guarantees([{'key': 'G', 'balance': 1.5, 'expiry_day': 1}])
    with pytest.raises(ValueError, match='追偿实绩编号'):
        decode_recoveries([
            {'key': 'R', 'guarantee': 'G', 'day': 1, 'arrival_day': 2, 'paid': 10, 'recovered': 5},
            {'key': 'R', 'guarantee': 'G', 'day': 1, 'arrival_day': 2, 'paid': 10, 'recovered': 5}])


def test_wildcard_guarantee_covers_unregistered_region():
    model = train_loss_model(history(('保函-共用',)), WindowRule.standard())
    shared = Guarantee('保函-共用', None, 10000, 0, 240)
    matched, state, _ = match_guarantee((shared,), '临时接管区', 96, model)
    assert state is None and matched.key == '保函-共用'
