import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from functools import reduce

# -------------------------------
# 1. CSV 파일 불러오기
# -------------------------------
df_diagnosis = pd.read_csv("data/2023_진단경험률.csv")
df_household = pd.read_csv("data/2023_가구.csv")
df_smoking = pd.read_csv("data/2023_흡연.csv")
df_control = pd.read_csv("data/2023_체중조절.csv")
df_alcohol = pd.read_csv("data/2023_음주.csv")
df_diet = pd.read_csv("data/2023_식생활.csv")
df_hyg = pd.read_csv("data/2023_손씻기.csv")
df_econ = pd.read_csv("data/2023_경제수준.csv")

# -------------------------------
# 2. 가구 데이터 전처리
# -------------------------------

# 첫 행 제거 (중복 컬럼명 행 제거)
df_household = df_household[1:].copy()

# 천 단위 쉼표 제거 후 숫자형 변환
df_household["총가구수"] = df_household["총가구수"].str.replace(",", "").astype(int)
df_household["1인가구수"] = df_household["1인가구수"].str.replace(",", "").astype(int)

# 1인가구 비율 계산
df_household["1인가구비율"] = (
    df_household["1인가구수"] / df_household["총가구수"] * 100
).round(2)

# 필요한 열만 추출
df_ratio = df_household[
    ["시도", "시군구", "총가구수", "1인가구수", "1인가구비율", "독거노인가구비율"]
]

print(df_ratio.head())

# -------------------------------
# 3. 진단 경험률 데이터 전처리
# -------------------------------
df_filtered = df_diagnosis[df_diagnosis["시도"] == df_diagnosis["시군구"]].copy()

diagnosisDf = df_filtered[
    [
        "시도",
        "고혈압 진단 경험률_표준화율",
        "당뇨병 진단 경험률_표준화율"
    ]
].copy()

diagnosisDf.columns = [
    "지역",
    "고혈압진단율_표준화율",
    "당뇨병진단율_표준화율"
]

print("진단 데이터 크기:", diagnosisDf.shape)

# -------------------------------
# 4. 다른 데이터 전처리
# -------------------------------
df_가구_filtered = df_ratio[df_ratio["시도"] == df_ratio["시군구"]].copy()
df_흡연_filtered = df_smoking[df_smoking["시도"] == df_smoking["시군구"]].copy()
df_경제수준_filtered = df_econ[df_econ["시도"] == df_econ["시군구"]].copy()
df_위생_filtered = df_hyg[df_hyg["시도"] == df_hyg["시군구"]].copy()
df_식생활_filtered = df_diet[df_diet["시도"] == df_diet["시군구"]].copy()
df_음주_filtered = df_alcohol[df_alcohol["시도"] == df_alcohol["시군구"]].copy()
df_체중조절_filtered = df_control[df_control["시도"] == df_control["시군구"]].copy()

# 가구 데이터
householdDf = df_가구_filtered[
    ["시도", "1인가구비율", "독거노인가구비율"]
].copy()
householdDf.columns = ["지역", "1인가구비율", "독거노인가구비율"]

# 흡연 데이터
smokingDf = df_흡연_filtered[
    ["시도", "현재 흡연율_표준화율", "평생흡연율_표준화율"]
].copy()
smokingDf.columns = ["지역", "현재 흡연율_표준화율", "평생흡연율_표준화율"]

# 경제 수준 데이터
econDf = df_경제수준_filtered[
    ["시도", "국민기초생활보장수급자수율", "주택소유율"]
].copy()
econDf.columns = ["지역", "국민기초생활보장수급자수율", "주택소유율"]

# 위생 데이터
hygDf = df_위생_filtered[
    [
        "시도",
        "외출 후 손 씻기 실천율_표준화율",
        "식사 전 손 씻기 실천율_표준화율"
    ]
].copy()
hygDf.columns = [
    "지역",
    "외출 후 손 씻기 실천율_표준화율",
    "식사 전 손 씻기 실천율_표준화율"
]

# 체중조절 데이터
controlDf = df_체중조절_filtered[
    ["시도", "체중조절 시도율_표준화율", "주관적 비만인지율_표준화율"]
].copy()
controlDf.columns = ["지역", "체중조절 시도율_표준화율", "주관적 비만인지율_표준화율"]

# 음주 데이터
alcoholDf = df_음주_filtered[
    ["시도", "평생 음주율_표준화율", "고위험음주율_표준화율"]
].copy()
alcoholDf.columns = ["지역", "평생 음주율_표준화율", "고위험음주율_표준화율"]

# 식생활 데이터
dietDf = df_식생활_filtered[
    ["시도", "아침결식 예방인구율_표준화율", "영양표시 활용률_표준화율"]
].copy()
dietDf.columns = ["지역", "아침결식 예방인구율_표준화율", "영양표시 활용률_표준화율"]

# 데이터 크기 확인
print("가구 구조:", householdDf.shape)
print("흡연:", smokingDf.shape)
print("경제 수준:", econDf.shape)
print("위생 습관:", hygDf.shape)
print("체중 조절:", controlDf.shape)
print("음주 습관:", alcoholDf.shape)
print("식생활 습관:", dietDf.shape)

# -------------------------------
# 5. 데이터 병합
# -------------------------------
dfs = [
    diagnosisDf,
    householdDf,
    smokingDf,
    econDf,
    hygDf,
    controlDf,
    alcoholDf,
    dietDf
]

merged_df = reduce(
    lambda left, right: pd.merge(left, right, on="지역", how="inner"),
    dfs
)

# 숫자형 변환
merged_df[merged_df.columns.drop("지역")] = merged_df[
    merged_df.columns.drop("지역")
].apply(pd.to_numeric, errors="coerce")

print("병합 데이터 크기:", merged_df.shape)
print(merged_df.head())

# -------------------------------
# 6. 상관관계 분석 및 시각화
# -------------------------------
plt.rc("font", family="Malgun Gothic")
plt.rcParams["axes.unicode_minus"] = False

corr_matrix = merged_df.drop(columns=["지역"]).corr()

plt.figure(figsize=(14, 12))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    cbar=True
)

plt.title("전체 변수 간 상관관계 Heatmap")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()