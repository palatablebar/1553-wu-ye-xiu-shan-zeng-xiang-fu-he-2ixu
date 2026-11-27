from dataclasses import dataclass

POLICY_VERSION = 'scopebill.20261125.v1'

# 付款单损失预测的保守口径。上界损失率不跌破保底，也不超过全额。
MIN_LOSS_RATE = 0.05
MAX_LOSS_RATE = 1.0
LOSS_UPPER_Z = 1.645      # 单侧 95% 上界
MIN_MODEL_LABELS = 4      # 全模型至少需要的成熟训练实绩
MIN_GUARANTEE_LABELS = 2  # 单张保函自成成熟实绩所需条数


@dataclass(frozen=True, slots=True)
class Guarantee:
    """一张共用保函。余额与已付未结均以分为单位。"""

    key: str
    cohort: str | None
    balance: int
    outstanding: int
    expiry_day: int

    def __post_init__(self):
        if not self.key:
            raise ValueError('保函编号不能为空')
        if self.balance < 0:
            raise ValueError('保函有效余额不能为负')
        if not 0 <= self.outstanding <= self.balance:
            raise ValueError('保函已付未结应落在有效余额之内')
        if type(self.expiry_day) is not int or self.expiry_day < 0:
            raise ValueError('保函到期日应为整数工日')

    def active_on(self, as_of):
        return as_of < self.expiry_day

    def headroom(self):
        return self.balance - self.outstanding

    def covers(self, cohort):
        return self.cohort is None or self.cohort == cohort


@dataclass(frozen=True, slots=True)
class Recovery:
    """历史追偿实绩：一笔早年付款的实际到账。day 为付款日，arrival_day 为到账日。"""

    key: str
    guarantee: str
    day: int
    arrival_day: int
    paid: int
    recovered: int

    def __post_init__(self):
        if not self.key:
            raise ValueError('追偿实绩编号不能为空')
        if self.paid <= 0:
            raise ValueError('追偿实绩的付款金额应为正')
        if self.recovered < 0:
            raise ValueError('追偿实绩的回收金额不能为负')
        if self.arrival_day < self.day:
            raise ValueError('追偿到账日不能早于付款日')

    @property
    def loss(self):
        return max(0, self.paid - self.recovered)

    @property
    def loss_rate(self):
        return self.loss / self.paid


@dataclass(frozen=True, slots=True)
class LossModel:
    """损失上界模型：历史成熟实绩训练，独立校准段定上界。

    ``rates`` 记录每张保函校准后的上界率；``guarantee_rates`` 供签发时按保函取值。
    """

    method: str
    upper_rate: float
    floor_rate: float
    train: int
    calibration: int
    train_paid: int
    train_loss: int
    calibration_paid: int
    calibration_loss: int
    labels_by_guarantee: tuple[tuple[str, int], ...]
    rates: tuple[tuple[str, float], ...]
    excluded: tuple[tuple[str, str], ...]
    available: bool

    def __post_init__(self):
        if not 0 <= self.floor_rate <= self.upper_rate <= 1:
            raise ValueError('损失上界率应落在保底与全额之间')
        if self.train < 0 or self.calibration < 0:
            raise ValueError('损失校准样本数不能为负')
        if any(not 0 <= rate <= 1 for _, rate in self.rates):
            raise ValueError('单保函损失上界率应落在 0 与 1 之间')

    def mature_for(self, guarantee_key):
        if not self.available:
            return False
        return dict(self.labels_by_guarantee).get(guarantee_key, 0) >= MIN_GUARANTEE_LABELS

    def rate_for(self, guarantee_key):
        return dict(self.rates).get(guarantee_key, self.upper_rate)


@dataclass(frozen=True, slots=True)
class PaymentOrder:
    order_id: str
    key: str
    guarantee: str
    claim: int
    amount: int
    loss_bound: int
    state: str
    reason: str
    carried: bool = False

    def __post_init__(self):
        if not (0 <= self.amount <= self.claim):
            raise ValueError('付款金额不应超过申领金额')
        if not (0 <= self.loss_bound <= self.claim):
            raise ValueError('损失上界不应超过申领金额')
        if self.amount and not self.order_id:
            raise ValueError('签发付款单必须有单号')


@dataclass(frozen=True, slots=True)
class GuaranteeLedger:
    """保函对账行。

    已付未结的损失上界 + 本次拟付款的损失上界 + 可用结余 = 有效余额，
    保证共用保函的合计损失上界不超过有效余额。
    """

    key: str
    balance: int
    outstanding: int
    outstanding_bound: int
    new_paid: int
    new_bound: int
    closing: int
    signed_orders: int

    def __post_init__(self):
        if self.balance != self.outstanding_bound + self.new_bound + self.closing:
            raise ArithmeticError('不能出具保函余额不平的凭证')
        if self.closing < 0:
            raise ArithmeticError('拟付款损失上界超过保函有效余额')
        if self.outstanding_bound > self.balance:
            raise ArithmeticError('已付未结损失上界已超过保函有效余额')


@dataclass(frozen=True, slots=True)
class PaymentPlan:
    orders: tuple[PaymentOrder, ...]
    ledger: tuple[GuaranteeLedger, ...]
    model: LossModel
    total_claim: int
    total_paid: int
    total_loss_bound: int
    newly_issued: int
    stamp: str

    def __post_init__(self):
        if self.newly_issued != sum(1 for order in self.orders
                                    if not order.carried and order.state in ('已签发', '部分付款')):
            raise ArithmeticError('付款单签发计数不平')
        keys = [order.key for order in self.orders if order.state in ('已签发', '部分付款')]
        if len(keys) != len(set(keys)):
            raise ArithmeticError('同一单据不得重复签发付款单')
        if sum(order.amount for order in self.orders) != self.total_paid:
            raise ArithmeticError('付款单金额合计不平')
        if sum(order.loss_bound for order in self.orders) != self.total_loss_bound:
            raise ArithmeticError('付款单损失上界合计不平')


@dataclass(frozen=True, slots=True)
class LedgerCheck:
    raw: int
    isolated: int
    mature_excluded: int
    scored: int
    capacity: int
    resource_used: int
    balance: int
    states: tuple[tuple[str, int], ...]

    def __post_init__(self):
        if self.capacity != self.resource_used + self.balance:
            raise ArithmeticError('不能出具额度不平的凭证')
        if self.scored != sum(number for _, number in self.states):
            raise ArithmeticError('不能出具单据数量不平的凭证')


@dataclass(frozen=True, slots=True)
class BatchReceipt:
    stamp: str
    batch_hash: str
    policy_hash: str
    totals: LedgerCheck
    decisions: tuple[tuple[str, str, int, str, float], ...]
