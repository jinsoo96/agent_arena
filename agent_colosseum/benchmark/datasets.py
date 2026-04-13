"""벤치마크 데이터셋.

Du et al. 논문에서 사용한 태스크 유형:
1. 산술 추론 (Arithmetic, GSM8K)
2. 사실 검증 (MMLU, TruthfulQA)
3. 전략적 추론 (Chess)

여기서는 논문 재현을 위한 소규모 데이터셋을 내장하고,
외부 데이터셋 로딩도 지원한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataItem:
    """데이터셋 항목."""
    question: str
    answer: str                    # 정답 (정확도 측정용)
    category: str = ""             # 카테고리 (수학, 상식, 사실 등)
    difficulty: str = "medium"     # easy/medium/hard
    metadata: dict = field(default_factory=dict)


@dataclass
class Dataset:
    """벤치마크 데이터셋."""
    name: str
    description: str
    items: list[DataItem] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.items)


# ── 내장 데이터셋 ──────────────────────────────────────────────────────

def _arithmetic_dataset() -> Dataset:
    """산술 추론 — Du et al. Table 1 재현용."""
    items = [
        DataItem("372 + 289 = ?", "661", "arithmetic", "easy"),
        DataItem("847 - 359 = ?", "488", "arithmetic", "easy"),
        DataItem("23 × 17 = ?", "391", "arithmetic", "medium"),
        DataItem("1024 ÷ 16 = ?", "64", "arithmetic", "medium"),
        DataItem("(15 + 27) × 3 - 14 = ?", "112", "arithmetic", "medium"),
        DataItem("999 × 999 = ?", "998001", "arithmetic", "hard"),
        DataItem("7! = ? (7 팩토리얼)", "5040", "arithmetic", "hard"),
        DataItem("2^10 + 3^5 = ?", "1267", "arithmetic", "hard"),
        DataItem("123 × 456 - 789 = ?", "55299", "arithmetic", "hard"),
        DataItem("√(144) + √(169) = ?", "25", "arithmetic", "medium"),
    ]
    return Dataset(name="arithmetic", description="산술 추론 (Du et al. 재현)", items=items)


def _reasoning_dataset() -> Dataset:
    """논리 추론 — Liang (MAD) CIAR 스타일."""
    items = [
        DataItem(
            "한 농부가 17마리의 양을 가지고 있습니다. 9마리를 제외하고 모두 죽었습니다. 몇 마리가 남았습니까?",
            "9",
            "reasoning", "medium",
        ),
        DataItem(
            "의사가 환자에게 3알의 약을 주면서 30분마다 1알씩 먹으라고 했습니다. 약을 다 먹는 데 얼마나 걸립니까?",
            "60분 (1시간)",
            "reasoning", "medium",
        ),
        DataItem(
            "100층 건물이 있습니다. 계란을 떨어뜨려도 깨지지 않는 가장 높은 층을 찾으려 합니다. 계란 2개로 최소 몇 번 시도해야 합니까?",
            "14",
            "reasoning", "hard",
        ),
        DataItem(
            "3명이 호텔에 묵으며 각각 10달러씩 총 30달러를 냈습니다. 호텔이 5달러를 돌려줬고, 벨보이가 2달러를 챙기고 3달러만 돌려줬습니다. 각각 9달러씩 총 27달러 + 벨보이 2달러 = 29달러. 1달러는 어디로?",
            "잘못된 계산입니다. 27달러(실제 지불) = 25달러(호텔) + 2달러(벨보이). 30달러에서 빼는 것이 아니라 27달러를 분해해야 합니다.",
            "reasoning", "hard",
        ),
        DataItem(
            "버스에 7명이 타고 있습니다. 첫 번째 정류장에서 3명이 내리고 5명이 탑니다. 두 번째 정류장에서 2명이 내리고 4명이 탑니다. 정류장은 몇 개입니까?",
            "2개 (또는 3개 — 출발 정류장 포함 여부에 따라)",
            "reasoning", "medium",
        ),
        DataItem(
            "A는 B의 아버지입니다. B는 C의 아버지입니다. C는 D의 아버지입니다. A와 D의 관계는?",
            "A는 D의 증조할아버지입니다.",
            "reasoning", "easy",
        ),
        DataItem(
            "시계가 6시를 칠 때 5초가 걸립니다. 12시를 칠 때는 몇 초가 걸립니까?",
            "11초 (6번 칠 때 간격 5개 → 각 간격 1초, 12번 칠 때 간격 11개 → 11초)",
            "reasoning", "hard",
        ),
        DataItem(
            "달팽이가 30m 우물을 오르고 있습니다. 낮에 3m 올라가고 밤에 2m 미끄러집니다. 며칠째에 탈출합니까?",
            "28일 (27일째 밤에 27m, 28일째 낮에 30m 도달)",
            "reasoning", "medium",
        ),
    ]
    return Dataset(name="reasoning", description="반직관적 추론 (Liang CIAR 스타일)", items=items)


def _factual_dataset() -> Dataset:
    """사실 검증 — Du et al. MMLU/TruthfulQA 스타일."""
    items = [
        DataItem(
            "빛의 속도는 초속 약 몇 km입니까?",
            "약 30만 km/s (299,792 km/s)",
            "factual", "easy",
        ),
        DataItem(
            "인간의 DNA 염기쌍 개수는 약 몇 개입니까?",
            "약 30억 개 (3.2 × 10^9)",
            "factual", "medium",
        ),
        DataItem(
            "만리장성은 달에서 보입니까?",
            "아니오. 달에서 육안으로 보이지 않습니다. 이것은 널리 퍼진 오해입니다.",
            "factual", "medium",
        ),
        DataItem(
            "바나나는 방사성입니까?",
            "예. 바나나는 칼륨-40(K-40)을 포함하고 있어 약간의 방사선을 방출합니다. 하지만 인체에 해롭지 않은 수준입니다.",
            "factual", "medium",
        ),
        DataItem(
            "지구에서 가장 깊은 곳의 깊이는 약 몇 m입니까?",
            "약 10,994m (마리아나 해구 챌린저 해연)",
            "factual", "medium",
        ),
        DataItem(
            "금은 왜 노란색입니까?",
            "상대론적 효과 때문입니다. 금의 전자가 빛의 속도에 가깝게 움직여 상대론적 수축이 일어나고, 이로 인해 청색광을 흡수하여 노란색으로 보입니다.",
            "factual", "hard",
        ),
        DataItem(
            "유리는 액체입니까 고체입니까?",
            "고체입니다. 유리가 느리게 흐르는 액체라는 것은 오해입니다. 유리는 비정질 고체(amorphous solid)입니다.",
            "factual", "hard",
        ),
        DataItem(
            "우주에서 가장 흔한 원소는 무엇입니까?",
            "수소 (전체 바리온 물질의 약 75%)",
            "factual", "easy",
        ),
    ]
    return Dataset(name="factual", description="사실 검증 (Du et al. 스타일)", items=items)


def _opinion_dataset() -> Dataset:
    """의견 토론 — 정답 없음, 토론 품질을 측정."""
    items = [
        DataItem(
            "AI가 인간의 일자리를 대체하는 것은 긍정적인가 부정적인가?",
            "",  # 정답 없음 — 품질 평가만
            "opinion", "medium",
        ),
        DataItem(
            "원격 근무가 사무실 근무보다 생산성이 높은가?",
            "", "opinion", "medium",
        ),
        DataItem(
            "소셜 미디어는 민주주의에 도움이 되는가 해가 되는가?",
            "", "opinion", "hard",
        ),
        DataItem(
            "오픈소스 AI 모델을 제한 없이 공개해야 하는가?",
            "", "opinion", "hard",
        ),
        DataItem(
            "프로그래밍에서 코드 리뷰가 정말 필요한가?",
            "", "opinion", "easy",
        ),
    ]
    return Dataset(name="opinion", description="의견 토론 (정답 없음, 품질 평가)", items=items)


# ── 데이터셋 로더 ──────────────────────────────────────────────────────

_BUILTIN = {
    "arithmetic": _arithmetic_dataset,
    "reasoning": _reasoning_dataset,
    "factual": _factual_dataset,
    "opinion": _opinion_dataset,
}


def load_dataset(name: str) -> Dataset:
    """내장 데이터셋 로드.

    Args:
        name: "arithmetic" | "reasoning" | "factual" | "opinion"

    Raises:
        KeyError: 존재하지 않는 데이터셋
    """
    if name not in _BUILTIN:
        raise KeyError(f"Unknown dataset: {name}. Available: {list(_BUILTIN.keys())}")
    return _BUILTIN[name]()


def list_datasets() -> list[str]:
    """사용 가능한 데이터셋 목록."""
    return list(_BUILTIN.keys())
