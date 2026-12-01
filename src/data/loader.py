"""
================================================================================
src/data/loader.py — 데이터셋 다운로드, 전처리, Train/Test 분할 모듈
--------------------------------------------------------------------------------
지원하는 데이터셋:
1. ml-100k      : MovieLens-100K (자동 다운로드 지원, 943명 / 1,682개 / 10만 평점)
2. amazon-music : Amazon Musical Instruments 5-core (논문 공식 데이터셋 #1)
3. ml-25m       : MovieLens-25M (논문 공식 데이터셋 #2; ML-20M도 동일 포맷)

주요 처리 흐름:
  원본 파일 읽기 → (옵션) 최소 상호작용 수 필터링 → ID를 0부터 시작하는 연속 정수로 변환
  → 유저별 Train/Test 분할 → SVD++ / AttResRec / 평가 지표가 바로 쓸 수 있는 구조체 반환
================================================================================
"""

from __future__ import annotations

import array
import gzip
import io
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# GroupLens 공식 다운로드 URL 목록
# MovieLens는 버전마다 파일 형식과 구분자가 조금씩 다릅니다:
# - ml-100k       : u.data      (탭 '\t' 구분, 헤더 없음)
# - ml-1m / 10m   : ratings.dat ('::' 구분, 헤더 없음, ml-1m.zip 내부에 포함)
# - ml-20m / 25m  : ratings.csv (쉼표 ',' 구분, 헤더 있음, ml-25m.zip 내부에 포함)
MOVIELENS_URLS = {
    "ml-100k": "https://files.grouplens.org/datasets/movielens/ml-100k/u.data",
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "ml-10m": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
    "ml-20m": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
    "ml-25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}


@dataclass
class RatingDataset:
    """
    전처리 및 분할이 끝난 정상(Clean) 추천 데이터셋을 담는 컨테이너 클래스입니다.

    [학부생 참고 - @dataclass]
    파이썬의 @dataclass 데코레이터를 붙이면 __init__ 메서드를 일일이 쓰지 않아도
    아래 필드들을 속성으로 갖는 깔끔한 데이터 저장용 클래스를 자동으로 만들어 줍니다.
    """

    name: str
    num_users: int
    num_items: int
    max_rating: float
    min_rating: float

    # 학습용 평점 데이터 (1차원 NumPy 배열; 길이는 모두 동일하게 train 평점 개수)
    ## 각 인덱스마다 유저가 평가한 아이템, 아이템을 평가한 유저들이 들어간다...?
    ## Rating은...점수별로 아이템을 분류? 한 것 같다.
    ## user, item, rating 열을 각각 행렬로 옮겨준것이다.
    train_users: np.ndarray     # int64, 값 범위 [0, num_users - 1]
    train_items: np.ndarray     # int64, 값 범위 [0, num_items - 1]
    train_ratings: np.ndarray   # float32, 값 범위 [min_rating, max_rating]

    # 테스트용 평점 데이터 (NDCG@5 계산 등에 사용)
    ## 그냥 여기엔 테스트용(점수 내는 용도)의 아이템, 유저, raring을 모았다.
    test_users: np.ndarray      # int64
    test_items: np.ndarray      # int64
    test_ratings: np.ndarray    # float32

    # 각 유저가 학습 데이터에서 평가한 아이템 리스트: I_train(u)
    # SVD++의 암묵적 피드백 항(sum_{j in I(u)} y_j)과 패턴 마이닝에 사용됩니다.
    ## 각 행이 유저가 상호작용한 0~item-1까지의 아이템 ID가 들어간다
    user_train_items: List[np.ndarray]

    # 각 유저가 전체(학습+테스트)에서 평가한 아이템 집합: I(u)
    # 논문 Section V-B: 타겟 아이템 i^T와 상호작용 기록이 없는 유저만 평가 유저로 사용
    ## 0번 유저부터 마지막 유저까지 어떤 아이템과 상호작용하였는지 들어있는 행렬
    user_all_items: List[Set[int]]

    # 테스트 유저별 {아이템ID: 실제평점} 딕셔너리 (NDCG@5 계산 속도 향상용)
    ## Dict[User ID, {Item ID: Item Rate}] 인 것 같다
    user_test_ratings: Dict[int, Dict[int, float]]

    ## total   : 전체 데이터 크기
    ## density : 전체 유저*아이템 행렬에서 채워진 부분의 비율...?
    def summary(self) -> str:
        """데이터셋 크기와 희소성(밀도)을 한눈에 볼 수 있는 요약 문자열을 반환합니다."""
        total = len(self.train_ratings) + len(self.test_ratings)
        density = total / (self.num_users * self.num_items) * 100.0
        return (
            f"[{self.name}] Users={self.num_users:,}, Items={self.num_items:,}, "
            f"Total={total:,} (Train={len(self.train_ratings):,}, Test={len(self.test_ratings):,}), "
            f"Density={density:.4f}%"
        )


## 이 부분은 그냥 있으면 좋은 것 ML-100K가 있으면 작동을 안한다.
def _extract_file_from_zip(zip_path: Path, target_filename: str, dest_path: Path) -> Path:
    """
    .zip 압축 파일 내부에서 원하는 파일(예: 'ratings.csv' 또는 'u.data')만 찾아
    dest_path 위치로 압축을 풉니다.

    [학부생 참고 - 왜 전체 압축을 풀지 않고 파일 1개만 꺼내나요?]
    1. 파이썬 기본 내장 라이브러리 `zipfile`을 쓰면 별도 설치 없이 .zip을 다룰 수 있습니다.
    2. ML-25M의 ml-25m.zip 안에는 ratings.csv 외에도 tags.csv, genome-scores.csv(약 400MB) 등
       우리가 안 쓰는 큰 파일들이 들어 있습니다.
    3. 따라서 필요한 ratings.csv 1개만 스트리밍(`shutil.copyfileobj`)으로 꺼내면
       디스크 용량과 시간을 크게 절약할 수 있습니다.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ## 'r'은 읽기 전용으로 열기
    with zipfile.ZipFile(zip_path, "r") as zf:
        # zip 내부 경로 예시: 'ml-25m/ratings.csv' 또는 'ratings.csv'
        # macOS가 자동으로 넣는 '__MACOSX/' 숨김 폴더는 제외합니다.
        matched_member = None
        ## zf.namelist는 zip 파일 안쪽의 모든 dir, file들의 이름을 리스트로 가져온다.
        for member in zf.namelist():
            ## Mac용 MACOSX는 제외
            if "__MACOSX" in member or member.endswith("/"):
                continue
            ## 원하는 파일을 찾았다면 저장 후 for문 종료
            ## Path(member).name은 경로가 A/B/C.csv 여도 그냥 C.csv로 저장시키는 그런 함수인거 같다
            if Path(member).name == target_filename:
                matched_member = member
                break

        ## 만약 다 찾았는데 없다면 오류를 띄운다.
        if matched_member is None:
            raise FileNotFoundError(
                f"압축 파일({zip_path}) 안에서 '{target_filename}'을 찾지 못했습니다.\n"
                f"포함된 파일 목록: {zf.namelist()[:10]}"
            )

        ## 찾은 후 해당 부분만 .open()으로 열어주고, dest_path("wb") == Path 위치에 ("wb" << w: 쓰기, b: 바이너리)로 원하는 위치에 write 모드를 연다 
        ## 이후 shutil.copyfileobj()를 이용해서 파일을 복사시킨다.
        print(f"[압축 해제] {zip_path.name} → '{matched_member}' 추출 중...")
        with zf.open(matched_member) as src, dest_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"[완료] 추출 완료: {dest_path}")
    return dest_path

## 원하는 데이터셋이 있나 확인하는 함수
def _find_or_prepare_file(
    data_dir: Path,
    target_filename: str,
    dataset_name: str,
    auto_download: bool,
) -> Path:
    """
    데이터셋 파일(u.data 또는 ratings.csv)을 아래 우선순위로 찾거나 자동 준비합니다:
      1) data_dir / target_filename (이미 압축이 풀려 있는 경우)
      2) data_dir / dataset_name / target_filename (사용자가 zip을 통째로 풀어 하위 폴더가 생긴 경우)
      3) data_dir 안의 .zip 파일 (사용자가 .zip 그대로 둔 경우 → 필요한 파일만 자동 추출)
      4) 위 셋 다 없고 auto_download=True면 GroupLens에서 자동 다운로드 후 필요 시 압축 해제
    """
    # 1) 바로 경로에 있는 경우
    ## 원하는 위치에 데이터 파일이 바로 있는 경우
    direct_path = data_dir / target_filename
    if direct_path.exists():
        return direct_path

    # 2) 수동으로 zip을 풀어서 하위 폴더(예: datasets/ml-25m/ml-25m/ratings.csv)에 있는 경우
    ## 위치 아래에 zip을 풀어서 폴더 안에 데이터 파일이 있는 경우
    nested_path = data_dir / dataset_name / target_filename
    if nested_path.exists():
        return nested_path

    # 3) 폴더 안에 .zip 파일이 이미 놓여 있는 경우 (예: ml-25m.zip, ml-20m.zip, ml-100k.zip)
    ## 폴더 안에 zip만 있는 경우
    zip_candidates = [data_dir / f"{dataset_name}.zip"] + sorted(data_dir.glob("*.zip"))
    existing_zip = next((z for z in zip_candidates if z.exists()), None)
    if existing_zip is not None:
        return _extract_file_from_zip(existing_zip, target_filename, direct_path)

    # 4) 파일이 전혀 없고 auto_download=True인 경우 공식 URL에서 자동 다운로드
    ## 파일은 없지만 auto_download를 켜놓았으면 아래 if문을 작동
    url = MOVIELENS_URLS.get(dataset_name)
    if auto_download and url is not None:
        data_dir.mkdir(parents=True, exist_ok=True)
        if url.endswith(".zip"):
            zip_path = data_dir / f"{dataset_name}.zip"
            print(f"[다운로드] {dataset_name} 압축 파일을 내려받는 중: {url}")
            urllib.request.urlretrieve(url, zip_path)
            print(f"[완료] 다운로드 완료: {zip_path}")
            return _extract_file_from_zip(zip_path, target_filename, direct_path)
        else:
            print(f"[다운로드] {dataset_name} 데이터를 내려받는 중: {url}")
            urllib.request.urlretrieve(url, direct_path)
            print(f"[완료] 저장 위치: {direct_path}")
            return direct_path

    ## 만약 원하는 데이터 파일 or .zip이 없다면 오류를 내뱉는다.
    raise FileNotFoundError(
        f"{dataset_name}의 '{target_filename}' 또는 '.zip' 파일을 찾을 수 없습니다 ({data_dir}).\n"
        f"파일을 배치하거나 config에서 auto_download: true 로 설정해 주세요."
    )


def _find_amazon_file(data_dir: Path) -> Path:
    """
    Amazon 리뷰 데이터 파일(.json.gz / .json / .csv)을 찾습니다.
    - data_dir이 파일 경로 자체라면 그대로 사용합니다.
    - 디렉터리라면 알려진 파일명 → 임의의 *.json.gz → *.json 순으로 탐색합니다.
    """
    if data_dir.is_file():
        return data_dir

    if data_dir.is_dir():
        candidates = [
            data_dir / "Musical_Instruments_5.json.gz",
            data_dir / "Small_Musical_Instruments_5.json.gz",
            data_dir / "Musical_Instruments_5.json",
            data_dir / "All_Amazon_Review_5.json.gz",
            data_dir / "All_Amazon_Review_5.json",
            data_dir / "ratings.csv",
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is not None:
            return found

        json_gz_files = sorted(p for p in data_dir.glob("*.json.gz") if p.is_file())
        if json_gz_files:
            return json_gz_files[0]

        json_files = sorted(p for p in data_dir.glob("*.json") if p.is_file())
        if json_files:
            return json_files[0]

    raise FileNotFoundError(
        f"Amazon 리뷰 데이터 파일(.json.gz / .json / ratings.csv)을 찾을 수 없습니다 ({data_dir}).\n"
        "All_Amazon_Review_5.json.gz 또는 Musical_Instruments_5.json.gz 등의 파일을 배치하거나 "
        "data_dir / DATA_DIR 경로를 확인해 주세요."
    )


def _read_amazon_json_lines(
    file_path: Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Amazon JSON Lines(.json.gz 또는 .json) 파일을 스트리밍 방식으로 메모리 효율적으로 읽습니다.
    - 문자열 ID(reviewerID/user_id, asin/parent_asin)를 읽으면서 즉시 정수 ID로 매핑하여
      대용량 파일(예: 24GB All_Amazon_Review_5.json.gz)에서도 메모리 사용량을 크게 줄입니다.
    - Amazon 2014/2018 포맷(reviewerID, asin, overall)과
      Amazon 2023 포맷(user_id, parent_asin/asin, rating)을 모두 지원합니다.
    """
    is_gzip = file_path.suffix.lower() == ".gz"
    user_map: Dict[str, int] = {}
    item_map: Dict[str, int] = {}
    user_arr = array.array("i")
    item_arr = array.array("i")
    rating_arr = array.array("f")
    skipped = 0
    log_interval = 5_000_000

    print(f"[로더] Amazon JSON 파일 읽는 중: {file_path}" + (f" (max_rows={max_rows:,})" if max_rows else ""))

    raw_stream = gzip.open(file_path, "rb") if is_gzip else file_path.open("rb")
    try:
        with io.BufferedReader(raw_stream, buffer_size=1024 * 1024) as f:
            for line in f:
                if not line or line.isspace():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                user_key = rec.get("reviewerID")
                if user_key is None:
                    user_key = rec.get("user_id") if "user_id" in rec else rec.get("user")

                item_key = rec.get("asin")
                if item_key is None:
                    item_key = rec.get("parent_asin") if "parent_asin" in rec else rec.get("item")

                rating_val = rec.get("overall")
                if rating_val is None:
                    rating_val = rec.get("rating")

                if user_key is None or item_key is None or rating_val is None:
                    skipped += 1
                    continue

                uid = user_map.get(user_key)
                if uid is None:
                    uid = len(user_map)
                    user_map[user_key] = uid

                iid = item_map.get(item_key)
                if iid is None:
                    iid = len(item_map)
                    item_map[item_key] = iid

                user_arr.append(uid)
                item_arr.append(iid)
                rating_arr.append(float(rating_val))

                n_loaded = len(user_arr)
                if n_loaded % log_interval == 0:
                    print(
                        f"  ... {n_loaded:,}개 리뷰 로드 완료 "
                        f"(유저 {len(user_map):,}명, 아이템 {len(item_map):,}개)"
                    )
                if max_rows is not None and n_loaded >= max_rows:
                    break
    finally:
        raw_stream.close()

    if len(user_arr) == 0:
        raise ValueError(
            f"'{file_path}'에서 유효한 (reviewerID/user_id, asin/parent_asin, overall/rating) 레코드를 찾지 못했습니다."
        )

    if skipped > 0:
        print(f"[로더 경고] 파싱 불가 또는 필수 필드 누락 레코드 {skipped:,}건을 건너뛰었습니다.")
    print(
        f"[로더] {file_path.name} 로드 완료: {len(user_arr):,}개 리뷰 "
        f"(유저 {len(user_map):,}명, 아이템 {len(item_map):,}개)"
    )

    return pd.DataFrame(
        {
            "user": np.frombuffer(user_arr, dtype=np.int32),
            "item": np.frombuffer(item_arr, dtype=np.int32),
            "rating": np.frombuffer(rating_arr, dtype=np.float32),
        }
    )


## ML-100k부터 ML-25M, amazon-music까지 데이터셋을 전처리 하는 과정
def _read_raw_dataframe(
    dataset_name: str,
    data_dir: Path,
    auto_download: bool = True,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    데이터셋 이름에 따라 원본 파일을 읽어 표준 컬럼 ['user', 'item', 'rating'] DataFrame으로 반환합니다.
    """
    name = dataset_name.lower()

    if name == "ml-100k":
        udata_path = _find_or_prepare_file(
            data_dir=data_dir,
            target_filename="u.data",
            dataset_name="ml-100k",
            auto_download=auto_download,
        )
        # u.data는 헤더 없이 탭(\t)으로 구분된 4개 열(user, item, rating, timestamp)로 구성됨
        df = pd.read_csv(
            udata_path,
            sep="\t",
            names=["user", "item", "rating", "timestamp"],
            usecols=["user", "item", "rating"],
        )
        return df

    elif name in ("ml-1m", "ml-10m"):
        # ML-1M / ML-10M은 users.dat, movies.dat, ratings.dat, README 로 구성되어 있으며,
        # SVD++와 AttResRec은 오직 (유저ID, 아이템ID, 평점)만 쓰므로 ratings.dat 1개만 읽습니다!
        # 주의: 구분자가 2글자('::')이므로 pandas에서 engine="python"을 지정해야 합니다.
        dat_path = _find_or_prepare_file(
            data_dir=data_dir,
            target_filename="ratings.dat",
            dataset_name=name,
            auto_download=auto_download,
        )
        df = pd.read_csv(
            dat_path,
            sep="::",
            engine="python",
            names=["user", "item", "rating", "timestamp"],
            usecols=["user", "item", "rating"],
        )
        return df

    elif name in ("ml-25m", "ml-20m"):
        # ratings.csv가 이미 있거나, ml-25m.zip / ml-20m.zip이 있으면 자동으로 꺼내서 읽습니다.
        csv_path = _find_or_prepare_file(
            data_dir=data_dir,
            target_filename="ratings.csv",
            dataset_name=name,
            auto_download=auto_download,
        )
        # ratings.csv 컬럼: userId,movieId,rating,timestamp
        df = pd.read_csv(
            csv_path,
            usecols=["userId", "movieId", "rating"],
        ).rename(columns={"userId": "user", "movieId": "item"})
        return df

    elif name in ("amazon-music", "amazon", "amazon-all", "amazon-review"):
        # UCSD Amazon 리뷰 데이터셋(.json.gz / .json / .csv)을 자동 탐색해 스트리밍 로드합니다.
        found = _find_amazon_file(data_dir)

        if found.suffix.lower() == ".csv":
            df = pd.read_csv(found, nrows=max_rows)
            col_map = {}
            for c in df.columns:
                cl = c.lower()
                if cl in ("userid", "reviewerid", "user_id", "user"):
                    col_map[c] = "user"
                elif cl in ("itemid", "asin", "parent_asin", "item"):
                    col_map[c] = "item"
                elif cl in ("rating", "overall"):
                    col_map[c] = "rating"
            return df.rename(columns=col_map)[["user", "item", "rating"]]

        # .json.gz 또는 .json (JSON Lines: 1줄에 리뷰 JSON 1개) 스트리밍 읽기
        return _read_amazon_json_lines(found, max_rows=max_rows)

    else:
        raise ValueError(f"지원하지 않는 데이터셋 이름입니다: {dataset_name}")


## 이 부분은 논문에 나오지 않은거라 일단 주석처리
# def _filter_k_core(
#     df: pd.DataFrame,
#     min_user_ratings: int,
#     min_item_ratings: int,
# ) -> pd.DataFrame:
#     """
#     평점 수가 너무 적은 유저/아이템을 반복 제거(k-core 필터링)합니다.
#     유저를 지우면 어떤 아이템의 평점 수가 줄어들 수 있으므로, 더 이상 변하지 않을 때까지 반복합니다.
#     """
#     if min_user_ratings <= 1 and min_item_ratings <= 1:
#         return df
#
#     prev_len = -1
#     cur = df
#     while len(cur) != prev_len:
#         prev_len = len(cur)
#         if min_user_ratings > 1:
#             u_counts = cur["user"].value_counts()
#             valid_u = u_counts[u_counts >= min_user_ratings].index
#             cur = cur[cur["user"].isin(valid_u)]
#         if min_item_ratings > 1:
#             i_counts = cur["item"].value_counts()
#             valid_i = i_counts[i_counts >= min_item_ratings].index
#             cur = cur[cur["item"].isin(valid_i)]
#     return cur


def load_dataset(
    cfg: dict,
    data_dir_override: Optional[str] = None,
) -> RatingDataset:
    """
    설정 파일(configs/*.yaml)을 바탕으로 데이터셋을 불러오고 전처리·분할을 완료합니다.
    """
    ## cfg["경로"]로 *.yaml 파일 안쪽의 데이터를 가져온다
    ## ds_cfg("key", 기본 값)으로 yaml 값을 안전하게 가져온다.
    ds_cfg = cfg["dataset"]
    name = ds_cfg["name"]
    ## override 값이 있으면 덮어쓰고, 아니면 기존 yaml에서 위치 가져오기
    data_dir = Path(data_dir_override if data_dir_override else ds_cfg["data_dir"])
    auto_download = ds_cfg.get("auto_download", True)
    test_ratio = float(ds_cfg.get("test_ratio", 0.2))
    ## 가장 적은 유저의 평가 수(유저가 준 평가 수) : 5, 가장 적은 아이템의 평가 수(아이템에 있는 평가 수) : 1
    min_user_ratings = int(ds_cfg.get("min_user_ratings", 5))
    min_item_ratings = int(ds_cfg.get("min_item_ratings", 1))
    max_rating = float(ds_cfg.get("max_rating", 5.0))
    min_rating = float(ds_cfg.get("min_rating", 1.0))
    ## 소수점 평점 int로 바꿀지 여부
    round_to_int = bool(ds_cfg.get("round_ratings_to_int", False))
    max_rows_cfg = ds_cfg.get("max_rows", None)
    max_rows = int(max_rows_cfg) if max_rows_cfg is not None else None
    seed = int(cfg.get("seed", 42))

    # 1. 원본 데이터 읽기
    ## 위에 있는 함수이다.
    ## 이걸 이용해서 ML-?? or Amazon 데이터를 data_dir에 가져온다.
    df = _read_raw_dataframe(name, data_dir, auto_download=auto_download, max_rows=max_rows)

    # 같은 (user, item) 쌍이 중복 기록된 경우 마지막 평점만 남김
    ## 그 중 중복인 것은 drop_duplicates()로 지워준다.(pandas 행렬이다)
    df = df.drop_duplicates(subset=["user", "item"], keep="last")

    # 논문 Section V-A는 1~5 정수 평점을 가정하므로, ML-25M의 0.5 단위 평점을 옵션으로 반올림 가능
    ## 만약 반올림 변수가 True이면 
    ## "rating" 부분의 모든 부분을 .astype(float)으로 실수로 변경 후
    ## rint()로 가까운 정수로 반올림 해준다. 그리고
    ## clip으로 최소 min_rating, 최대 max_rating으로 맞춰준다.
    if round_to_int:
        df["rating"] = np.clip(np.rint(df["rating"].astype(float)), min_rating, max_rating)

    # 2. 최소 상호작용 수 필터링
    ## 아래 이 부분 주석처리해서 사용하지 않음
    # df = _filter_k_core(df, min_user_ratings=min_user_ratings, min_item_ratings=min_item_ratings)

    # 3. ID 재매핑 (예: 문자열 'A2B3C' 또는 띄엄띄엄 있는 숫자 → 0, 1, 2, ..., N-1)
    # PyTorch nn.Embedding(num_users, d)는 0부터 시작하는 연속된 정수 인덱스를 요구합니다!
    ## factorize()를 이용해서 user 부분을 정수로 변환 후 정렬
    ## ex) ID = [10, 30, 12] 이라면 10=0, 12=1, 30=2 으로 바꾼 후 ID = [0, 2, 1]로 바꿔준다.
    ## 이후 item 순서로도 정렬한다.
    ## 전체 유저수와 아이템수는 마지막 인덱스+1 이 된다.
    user_codes, _ = pd.factorize(df["user"], sort=True)
    item_codes, _ = pd.factorize(df["item"], sort=True)
    num_users = int(user_codes.max()) + 1
    num_items = int(item_codes.max()) + 1

    ## 모든 유저와 아이템의 인덱스들을 int 타입으로 변환한다.
    ## 점수 같은 경우는 그냥 to_numpy()로 인덱스는 다 빼고 점수만 남긴다.
    users = user_codes.astype(np.int64)
    items = item_codes.astype(np.int64)
    ratings = df["rating"].to_numpy(dtype=np.float32)

    # 4. 유저별 층화 분할 (Stratified Train/Test Split)
    # 모든 유저가 학습 데이터에 최소 1개 이상 남도록 유저마다 test_ratio만큼 떼어냅니다.
    ## seed 값 저장
    rng = np.random.default_rng(seed)

    # 유저 ID 기준으로 정렬해 각 유저의 평점 인덱스 구간을 O(N log N)으로 빠르게 찾음
    ## mergesort로 유저들을 정렬하고 인덱스 위치를 반환한다.
    order = np.argsort(users, kind="mergesort")
    ## 이후 정렬된 인덱스를 가지고 정렬된 user, item, rating을 만든다
    u_sorted = users[order]
    i_sorted = items[order]
    r_sorted = ratings[order]

    # np.unique(..., return_index=True)로 각 유저가 시작되는 위치(boundaries)를 구함
    ## 유저별로 시작위치를 정해준다.
    ## ex) 1,1,1,2,3,3 이라면 return_index는 1:0, 2:3, 3:4 이렇게 인덱스를 주는 듯하다.
    ## return_count로는 몇개가 나왔는지 알려준다.
    _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    ## 테스트 행렬을 만든다
    ## is_test는 0(False)으로 채워진 행렬을 전체 평점수(현재 평가된 약 10만개)만큼 만든다.
    is_test = np.zeros(len(u_sorted), dtype=bool)
    ## zip을 써서 같은 인덱스 위치의 것들을 가져온다.
    ## 유저당(start) 몇개의 인덱스(cnt)가 있는지 for문을 돌려서 확인한다.
    for start, cnt in zip(start_idx, counts):
        if cnt < 2:
            # 평점이 1개뿐인 유저는 학습에만 넣음
            continue
        ## test 세트를 만든다(2개에 0.2이면 0.4이니 최소 1개이상 만들어야해서 max())
        n_test = max(1, int(round(cnt * test_ratio)))
        ## 학습에 최소 1개는 반드시 남김, cnt만큼 test가 생길 수 있어서 넣은 부분
        n_test = min(n_test, cnt - 1)  
        ## cnt중 test 갯수만큼 뽑는다.
        chosen = rng.choice(cnt, size=n_test, replace=False)
        ## 뽑은 위치들을 True로 바꿔서 test_set를 만든다.
        is_test[start + chosen] = True

    ## ~(not)으로 test를 False 나머지를 True(즉, 학습용 데이터로 바꿈)
    train_mask = ~is_test
    ## 이제 정렬된 유저, 아이템, 평점을 train_mask로 분류해준다.
    train_users = u_sorted[train_mask]
    train_items = i_sorted[train_mask]
    train_ratings = r_sorted[train_mask]

    ## 테스트용은 is_test로 따로 만들어준다.
    test_users = u_sorted[is_test]
    test_items = i_sorted[is_test]
    test_ratings = r_sorted[is_test]

    # 5. 유저별 학습 아이템 배열 I_train(u), 전체 아이템 집합 I(u), 테스트 평점 사전 구축
    ## 유저는   List[List]로 유저당 아이템 ID를 다 저장
    ## 아이템은 List[Set()]으로 유저당 어떤 아이템을 평가했나 저장
    ## 점수는   Dict{int, Dict{int, float}}으로 유저당 {아이템: 점수}를 저장한다.(아마?)
    user_train_lists: List[List[int]] = [[] for _ in range(num_users)]
    user_all_items: List[Set[int]] = [set() for _ in range(num_users)]
    user_test_ratings: Dict[int, Dict[int, float]] = {}

    ## 위에 만들어놓은 구조에 유저, 아이템, rating을 입력한다.
    ## 여기 for문은 학습용 유저 데이터 저장 + 모든 유저당 어떤 아이템을 평가했는지도 저장
    for u, i in zip(train_users, train_items):
        u_int, i_int = int(u), int(i)
        user_train_lists[u_int].append(i_int)
        user_all_items[u_int].add(i_int)

    ## 이 부분은 테스트 케이스 저장
    ## + 유저당 아이템도 저장, 유저당 테스트용 데이터도 저장
    for u, i, r in zip(test_users, test_items, test_ratings):
        u_int, i_int, r_flt = int(u), int(i), float(r)
        user_all_items[u_int].add(i_int)
        ## 만약 테스트 케이스에 없다면 비어있는 걸 넣는다, 비어있는 dict가 없다면 error가 나기 때문이다.
        if u_int not in user_test_ratings:
            user_test_ratings[u_int] = {}
        ## 빈 배열 생성 후 추가해준다.
        user_test_ratings[u_int][i_int] = r_flt

    ## 학습용 유저가 점수 준 아이템들도 저장
    user_train_items = [np.array(lst, dtype=np.int64) for lst in user_train_lists]

    ## 위에서 구한거 싹 다 리턴
    return RatingDataset(
        name=name,
        num_users=num_users,
        num_items=num_items,
        max_rating=max_rating,
        min_rating=min_rating,
        train_users=train_users,
        train_items=train_items,
        train_ratings=train_ratings,
        test_users=test_users,
        test_items=test_items,
        test_ratings=test_ratings,
        user_train_items=user_train_items,
        user_all_items=user_all_items,
        user_test_ratings=user_test_ratings,
    )


def select_target_items(
    dataset: RatingDataset,
    num_targets: int = 5,
    strategy: str = "random",
    seed: int = 42,
) -> List[int]:
    """
    Push Attack의 표적이 될 타겟 아이템(i^T)들을 선정합니다. (논문 Section V-B)

    - strategy == 'random': 논문 방식대로 전체 아이템 중 무작위로 선택 (단, 이미 너무 많은 유저가
      평가해버려 미평가 테스트 유저가 없는 극단적 아이템은 제외)
    - strategy == 'low_pop': 평점 수가 하위 50%인 비인기 아이템 중에서 선택
      (Push Attack은 현실에서 인기 없는 상품을 억지로 끌어올리는 데 주로 쓰임)
    """
    ## seed 값 저장
    rng = np.random.default_rng(seed)

    # 각 아이템이 학습 데이터에서 몇 번 평가되었는지 카운트
    ## minlength로 아예 안나온 아이템도 0으로 넣어서 최소 길이를 맞추어준다
    item_counts = np.bincount(dataset.train_items, minlength=dataset.num_items)

    # 최소 1명 이상이 평가했으면서도, 미평가 유저가 절반 이상 남아있는 아이템을 후보로 사용
    ## 튜플로 반환해서 [0]을 쓰는 것이다.
    valid_items = np.where(
        (item_counts >= 1) & (item_counts <= int(dataset.num_users * 0.5))
    )[0]

    ## 조건에 맞는 아이템이 아예 없으면 그냥 0~len(num_items)-1 array로 만들어버린다.
    ## 모든 아이템을 후보로 삼는다.
    if len(valid_items) == 0:
        valid_items = np.arange(dataset.num_items)

    if strategy == "low_pop":
        median_cnt = np.median(item_counts[valid_items])
        low_pop = valid_items[item_counts[valid_items] <= median_cnt]
        if len(low_pop) >= num_targets:
            valid_items = low_pop

    ## 타겟의 갯수와 아이템들 중 최솟값으로 선택
    k = min(num_targets, len(valid_items))
    ## 이후 아이템들 중 k개를 선택한다.
    chosen = rng.choice(valid_items, size=k, replace=False)
    ## 그걸 list로 변환 후 보내기
    return [int(x) for x in chosen]
