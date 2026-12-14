import json
import os
import random
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import quote
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ローカルの.envおよびStreamlit Cloudのst.secretsからAPIキーを読み込む
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
DB_PATH = BASE_DIR / "movies.db"
NPZ_PATH = BASE_DIR / "embeddings.npz"
WATCHED_PATH = BASE_DIR / "watched_movies.json"
PLACEHOLDER_API_KEYS = {"", "your_gemini_api_key_here", "ここにAPIキーを貼る"}

# ページ設定（中央寄せ1カラム、タイトル1行のみ）
st.set_page_config(page_title="映画検索", layout="centered")
st.title("映画検索")


def get_gemini_api_key() -> str:
    """ローカルの.env（環境変数）またはStreamlit Cloudのst.secretsからGEMINI_API_KEYを取得する"""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key not in PLACEHOLDER_API_KEYS:
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key not in PLACEHOLDER_API_KEYS:
            return secret_key
    except Exception:
        pass
    return ""


def has_valid_api_key() -> bool:
    """有効なGEMINI_API_KEYが設定されているかを返す"""
    return bool(GEMINI_API_KEY and GEMINI_API_KEY not in PLACEHOLDER_API_KEYS)


GEMINI_API_KEY = get_gemini_api_key()


@st.cache_data(show_spinner=False)
def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """事前生成した映画ID配列と正規化済みベクトル配列をメモリに読み込む"""
    data = np.load(NPZ_PATH)
    return data["ids"], data["vectors"]


def get_filter_options() -> tuple[int, list[str], list[str]]:
    """DBから最長の上映時間、国の一覧、ジャンルの一覧（件数が多い順）を取得する"""
    with sqlite3.connect(DB_PATH) as conn:
        max_row = conn.execute("SELECT MAX(runtime) FROM movies").fetchone()
        max_time = int(max_row[0]) if max_row and max_row[0] else 300
        country_rows = conn.execute(
            "SELECT country FROM movies WHERE country != '不明' GROUP BY country ORDER BY COUNT(*) DESC"
        ).fetchall()
        genre_rows = conn.execute("SELECT genres FROM movies").fetchall()

    genre_counts: Counter[str] = Counter()
    for (genres_str,) in genre_rows:
        if not genres_str:
            continue
        for token in str(genres_str).split(","):
            genre = token.strip()
            if genre:
                genre_counts[genre] += 1

    has_unclassified = "未分類" in genre_counts
    genre_options = [g for g, _ in genre_counts.most_common() if g != "未分類"]
    if has_unclassified:
        genre_options.append("未分類")

    return max_time, ["すべて"] + [r[0] for r in country_rows] + ["不明"], genre_options


def load_watched_ids() -> set[int]:
    """保存済みの視聴済み映画ID集合をJSONファイルから読み込む"""
    if not WATCHED_PATH.exists():
        return set()
    try:
        data = json.loads(WATCHED_PATH.read_text(encoding="utf-8"))
        ids = data.get("watched_ids", []) if isinstance(data, dict) else data
        return {int(x) for x in ids}
    except Exception:
        return set()


def save_watched_ids(watched_ids: set[int]) -> None:
    """視聴済み映画ID集合をJSONファイルへ保存する"""
    payload = {"watched_ids": sorted(watched_ids)}
    WATCHED_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def toggle_watched(movie_id: int, source_key: str) -> None:
    """チェックボックス変更時に視聴済み状態を更新・永続化し、他箇所のチェック状態と同期する"""
    is_checked = bool(st.session_state.get(source_key, False))
    watched_ids: set[int] = st.session_state.setdefault("watched_ids", load_watched_ids())
    if is_checked:
        watched_ids.add(movie_id)
    else:
        watched_ids.discard(movie_id)
    save_watched_ids(watched_ids)
    for prefix in ("watched_item_", "watched_list_"):
        sibling_key = f"{prefix}{movie_id}"
        if sibling_key != source_key and sibling_key in st.session_state:
            st.session_state[sibling_key] = is_checked


def get_movies_by_ids(movie_ids: set[int]) -> list:
    """指定ID集合に一致する映画一覧をSQLiteから取得する"""
    if not movie_ids:
        return []
    ordered_ids = sorted(movie_ids)
    placeholders = ", ".join("?" for _ in ordered_ids)
    sql = f"""
        SELECT id, title, release_year, runtime, genres, country, overview
        FROM movies
        WHERE id IN ({placeholders})
        ORDER BY release_year DESC, title ASC
    """
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(sql, ordered_ids).fetchall()


def build_filter_clause(
    country: str,
    min_min: int,
    max_min: int,
    genres: list[str],
    excluded_ids: set[int] | None = None,
) -> tuple[str, list]:
    """国・上映時間・ジャンル・視聴済み除外のSQLite WHERE句とパラメータを組み立てる"""
    where_parts = ["runtime BETWEEN ? AND ?"]
    params: list = [min_min, max_min]
    if country != "すべて":
        where_parts.append("country = ?")
        params.append(country)
    if genres:
        genre_clauses = ["(',' || replace(genres, ', ', ',') || ',') LIKE ?" for _ in genres]
        where_parts.append(f"({' OR '.join(genre_clauses)})")
        params.extend(f"%,{g},%" for g in genres)
    if excluded_ids:
        ordered_excluded = sorted(excluded_ids)
        placeholders = ", ".join("?" for _ in ordered_excluded)
        where_parts.append(f"id NOT IN ({placeholders})")
        params.extend(ordered_excluded)
    return " AND ".join(where_parts), params


@st.cache_data(show_spinner=False)
def embed_query_text(query_text: str) -> np.ndarray:
    """ユーザーの検索文をEmbeddingモデルでベクトル化（768次元）し、正規化して返す"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    for model_name in ["gemini-embedding-001", "text-embedding-004"]:
        try:
            resp = client.models.embed_content(
                model=model_name,
                contents=query_text,
                config=types.EmbedContentConfig(output_dimensionality=768),
            )
            vec = np.array(resp.embeddings[0].values, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / (norm if norm > 0 else 1.0)
        except Exception:
            if model_name == "text-embedding-004":
                raise
    raise RuntimeError("検索文のベクトル化に失敗しました。")


def fetch_vector_candidates(
    query_text: str,
    country: str,
    min_min: int,
    max_min: int,
    genres: list[str],
    excluded_ids: set[int] | None = None,
) -> tuple[list, int]:
    """【第1・2段階】SQLiteで国・上映時間・ジャンル・除外IDを絞り込み、上位40件と該当総数を返す"""
    where_sql, params = build_filter_clause(country, min_min, max_min, genres, excluded_ids)

    # 1. 条件に合う映画の情報をSQLiteから取得
    sql = f"SELECT id, title, release_year, runtime, genres, country, overview FROM movies WHERE {where_sql}"
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        return [], 0

    movie_map = {r[0]: r for r in rows}
    ids_arr, vectors_arr = load_embeddings()

    # 条件に合う映画IDのインデックスだけを抽出
    mask = np.isin(ids_arr, list(movie_map.keys()))
    filtered_ids = ids_arr[mask]
    filtered_vecs = vectors_arr[mask]
    total_available = len(filtered_ids)
    if total_available == 0:
        return [], 0

    # 2. 検索文ベクトルとの内積（正規化済みのためコサイン類似度と一致）で上位40件を取得
    query_vec = embed_query_text(query_text)
    similarities = filtered_vecs @ query_vec
    top_indices = np.argsort(similarities)[::-1][:40]
    return [movie_map[int(filtered_ids[i])] for i in top_indices], total_available


GEMINI_TEXT_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]


@st.cache_data(show_spinner=False)
def rerank_movies_with_gemini(user_text: str, candidates_json: str) -> list[dict]:
    """【第3段階】上位40件の候補からリクエストに最も合う最大10本と1行のおすすめ理由をJSONで返す"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        f"ユーザーのリクエスト: 「{user_text}」\n候補映画リスト: {candidates_json}\n"
        "上記候補の中からリクエストに最も合う順に最大10本選び、"
        '[{"id": 映画の数値ID, "reason": "1行のおすすめ理由"}] のJSON配列のみを返してください。'
    )
    for idx, model_name in enumerate(GEMINI_TEXT_MODELS):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            result = json.loads(resp.text)
            return result if isinstance(result, list) else []
        except Exception:
            if idx == len(GEMINI_TEXT_MODELS) - 1:
                raise
    return []


def fetch_movie_candidates(query_title: str, valid_genres: list[str], max_candidates: int = 5) -> list[dict]:
    """映画タイトル（一部入力を含む）から候補映画一覧と各メタ情報をGeminiで自動取得する"""
    client = genai.Client(api_key=GEMINI_API_KEY)
    selectable_genres = [g for g in valid_genres if g != "未分類"]
    prompt = (
        f"入力された映画タイトル（一部または正式名称）: 「{query_title}」\n"
        f"この入力に一致または部分一致する実在の映画候補を関連度が高い順に最大{max_candidates}件挙げ、"
        "以下のJSON配列のみを返してください。\n"
        "同名異作・リメイク・シリーズ続編・部分一致する別作品がある場合は、ユーザーが選べるよう複数件返してください。\n"
        "該当する実在の映画が全く見つからない場合は空配列 [] を返してください。\n"
        "[\n"
        "  {\n"
        '    "title": "日本語の正式タイトル（邦題がある場合は邦題、なければ原題）",\n'
        '    "release_year": 2020,\n'
        '    "runtime": 120,\n'
        '    "country": "主な製作国を1つだけ日本語の簡潔な国名で（例: アメリカ, 日本, イギリス, フランス, 韓国, カナダ, ドイツ, イタリア, 中国, 香港, 台湾。不明なら 不明）",\n'
        f'    "genres": ["次の候補から該当するものを1〜4個選択: {", ".join(selectable_genres)}"],\n'
        '    "overview": "ネタバレを避けた日本語のあらすじ（120〜250文字程度）"\n'
        "  }\n"
        "]\n"
        "数値が不明な場合は 0 にしてください。"
    )
    genre_aliases = {
        "SF": "サイエンスフィクション",
        "Sci-Fi": "サイエンスフィクション",
        "ミステリー": "謎",
        "歴史": "履歴",
        "西部劇": "西洋",
        "アニメ": "アニメーション",
        "恋愛": "ロマンス",
    }
    valid_set = set(selectable_genres)

    def safe_int(val) -> int:
        try:
            return max(0, int(val))
        except (TypeError, ValueError):
            return 0

    for idx, model_name in enumerate(GEMINI_TEXT_MODELS):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            raw = json.loads(resp.text)
            if isinstance(raw, dict):
                raw = raw.get("candidates") if isinstance(raw.get("candidates"), list) else [raw]
            if not isinstance(raw, list):
                return []

            candidates: list[dict] = []
            seen: set[tuple[str, int]] = set()
            for item in raw[:max_candidates]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                year = safe_int(item.get("release_year", 0))
                dedup_key = (title.lower(), year)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                raw_genres = item.get("genres") or []
                if isinstance(raw_genres, str):
                    raw_genres = [g.strip() for g in raw_genres.split(",")]
                filtered_genres = []
                for g in raw_genres:
                    mapped = genre_aliases.get(str(g).strip(), str(g).strip())
                    if mapped in valid_set and mapped not in filtered_genres:
                        filtered_genres.append(mapped)

                candidates.append(
                    {
                        "title": title,
                        "release_year": year,
                        "runtime": safe_int(item.get("runtime", 0)),
                        "country": str(item.get("country") or "不明").strip() or "不明",
                        "genres": filtered_genres,
                        "overview": str(item.get("overview") or "").strip(),
                    }
                )
            return candidates
        except Exception:
            if idx == len(GEMINI_TEXT_MODELS) - 1:
                raise
    raise RuntimeError("映画候補の取得に失敗しました。")


def apply_candidate_to_form(meta: dict) -> None:
    """選択した映画候補のメタ情報を追加フォームのsession_stateへ反映する"""
    st.session_state["add_title"] = meta["title"]
    st.session_state["add_release_year"] = meta["release_year"]
    st.session_state["add_runtime"] = meta["runtime"]
    st.session_state["add_country"] = meta["country"]
    st.session_state["add_genres"] = meta["genres"]
    st.session_state["add_overview"] = meta["overview"]


def on_candidate_select() -> None:
    """候補ラジオ選択時に該当候補のメタ情報をフォームへ反映する"""
    candidates: list[dict] = st.session_state.get("add_candidates", [])
    idx = st.session_state.get("add_selected_candidate_idx", 0)
    if isinstance(idx, int) and 0 <= idx < len(candidates):
        apply_candidate_to_form(candidates[idx])


def normalize_title_for_dedup(title: str) -> str:
    """重複判定用にタイトルを正規化する（原題/英題表記・全角半角・空白・大文字小文字の揺れを吸収）"""
    cleaned = TITLE_ANNOTATION_PATTERN.sub("", title)
    normalized = unicodedata.normalize("NFKC", cleaned).lower()
    return re.sub(r"\s+", "", normalized)


def find_existing_movies_by_title(title: str) -> list:
    """正規化タイトルが一致する既存映画を検索する"""
    target = normalize_title_for_dedup(title)
    if not target:
        return []
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT id, title, release_year, runtime, genres, country FROM movies").fetchall()
    return [r for r in rows if normalize_title_for_dedup(r[1]) == target]


def append_embedding_to_npz(movie_id: int, title: str, genres_str: str, overview: str) -> bool:
    """新規追加した映画のベクトルを生成してembeddings.npzに追記し、キャッシュを更新する"""
    if not has_valid_api_key():
        return False
    embed_text = (
        f"タイトル: {title} / ジャンル: {genres_str} / あらすじ: "
        f"{overview if overview != '（あらすじ情報なし）' else ''}"
    )
    vec = embed_query_text(embed_text).astype(np.float32)
    ids_arr, vectors_arr = load_embeddings()

    # 同一IDが既にあれば差し替え、なければ末尾に追加
    existing_idx = np.where(ids_arr == movie_id)[0]
    if len(existing_idx) > 0:
        new_ids = ids_arr.copy()
        new_vectors = vectors_arr.copy()
        new_vectors[existing_idx[0]] = vec
    else:
        new_ids = np.append(ids_arr, np.int32(movie_id)).astype(np.int32)
        new_vectors = np.vstack([vectors_arr, vec.reshape(1, -1)]).astype(np.float32)

    np.savez_compressed(NPZ_PATH, ids=new_ids, vectors=new_vectors)
    load_embeddings.clear()
    return True


def add_movie_to_database(
    title: str,
    release_year: int,
    runtime: int,
    genres: list[str],
    country: str,
    overview: str,
) -> tuple[int, bool]:
    """映画をmovies.dbへ登録し、可能であればembeddings.npzへもベクトルを追加する"""
    safe_title = title.strip()
    if not safe_title:
        raise ValueError("タイトルが空のため登録できません。")
    if find_existing_movies_by_title(safe_title):
        raise ValueError(f"「{safe_title}」はすでにリストに登録されているため追加できません。")
    safe_year = max(0, int(release_year))
    safe_runtime = max(0, int(runtime))
    safe_genres = ", ".join(genres) if genres else "未分類"
    safe_country = country.strip() or "不明"
    safe_overview = overview.strip() or "（あらすじ情報なし）"

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO movies (title, release_year, runtime, genres, country, overview)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (safe_title, safe_year, safe_runtime, safe_genres, safe_country, safe_overview),
        )
        conn.commit()
        new_id = int(cursor.lastrowid)

    embedded = False
    try:
        embedded = append_embedding_to_npz(new_id, safe_title, safe_genres, safe_overview)
    except Exception:
        embedded = False

    return new_id, embedded


def search_movies_simple(
    country: str,
    min_min: int,
    max_min: int,
    sort_choice: str,
    genres: list[str],
    excluded_ids: set[int] | None = None,
) -> list:
    """検索バーが空のとき用：国・上映時間・ジャンル・視聴済み除外・並び替えでSQLiteから一覧を取得する"""
    order_map = {
        "公開年が新しい順": "release_year DESC",
        "上映時間が短い順": "runtime ASC",
        "上映時間が長い順": "runtime DESC",
    }
    where_sql, params = build_filter_clause(country, min_min, max_min, genres, excluded_ids)

    sql = f"""
        SELECT id, title, release_year, runtime, genres, country, overview
        FROM movies
        WHERE {where_sql}
        ORDER BY {order_map.get(sort_choice, 'release_year DESC')}
    """
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(sql, params).fetchall()


TITLE_ANNOTATION_PATTERN = re.compile(r"\s*[（(]\s*(?:原題|英題|仮題|仮|邦題|旧題|別題|直訳)\s*[）)]\s*")


def build_filmarks_url(title: str) -> str:
    """タイトルから（原題）・（英題）などの補足を除き、Filmarks検索URLを生成する"""
    clean_title = TITLE_ANNOTATION_PATTERN.sub("", title).strip() or title.strip()
    return f"https://filmarks.com/search/movies?q={quote(clean_title)}"


def render_movie_item(row: tuple, watched_ids: set[int], reason: str = "") -> None:
    """映画1件の情報を表示し、視聴済みチェックボックスとFilmarks検索ボタンを配置する"""
    movie_id, title, year, runtime, genres, country, overview = row
    year_text = f"{year}年" if year > 0 else "公開年不明"
    genre_text = genres if genres else "未分類"
    watched_badge = " ✅視聴済み" if movie_id in watched_ids else ""
    block = f"**{title}**{watched_badge}（{year_text} / {runtime}分 / {country}）\n\nジャンル: {genre_text}"
    if reason:
        block += f"\n\nおすすめ理由: {reason}"
    if overview and overview != "（あらすじ情報なし）":
        block += f"\n\n{overview}"
    st.divider()
    st.markdown(block)
    col_check, col_link = st.columns([1, 1])
    with col_check:
        item_key = f"watched_item_{movie_id}"
        if item_key not in st.session_state:
            st.session_state[item_key] = movie_id in watched_ids
        st.checkbox(
            "見た（視聴済み）",
            key=item_key,
            on_change=toggle_watched,
            args=(movie_id, item_key),
        )
    with col_link:
        st.link_button("Filmarksで見る", build_filmarks_url(title))


# --- 初期チェック ---
if not DB_PATH.exists():
    st.error("movies.db が見つかりません。先に `python build_db.py` を実行してください。")
    st.stop()
if not NPZ_PATH.exists():
    st.error("embeddings.npz が見つかりません。先に `python build_embeddings.py` を実行してください。")
    st.stop()

load_embeddings()

if not has_valid_api_key():
    st.warning("`.env` または Streamlit Cloud の Secrets に `GEMINI_API_KEY` を設定してください。")

def render_search_page(
    max_db_runtime: int, country_options: list[str], genre_options: list[str], watched_ids: set[int]
) -> None:
    """映画の検索・絞り込み画面を描画する"""
    user_query = st.text_input("キーワード検索", placeholder="例: 泣けるSF映画、気軽に観られるコメディ")

    if not user_query.strip():
        col1, col2 = st.columns(2)
        with col1:
            selected_country = st.selectbox("国", country_options)
        with col2:
            sort_option = st.selectbox(
                "並び替え", ["公開年が新しい順", "上映時間が短い順", "上映時間が長い順", "ランダム"]
            )
    else:
        selected_country = st.selectbox("国", country_options)
        sort_option = "公開年が新しい順"

    selected_genres = st.multiselect("ジャンル", genre_options, placeholder="指定なし（全ジャンル対象）")
    min_runtime, max_runtime = st.slider("上映時間（分）", 0, max_db_runtime, (1, min(180, max_db_runtime)), step=5)

    hide_watched = st.checkbox(
        f"見た映画を隠す（視聴済み: {len(watched_ids)} 本）",
        value=False,
        key="hide_watched",
    )
    excluded_ids = watched_ids if hide_watched else None

    if watched_ids:
        with st.expander("視聴済みリスト"):
            for w_row in get_movies_by_ids(watched_ids):
                w_id, w_title, w_year, w_runtime, _, w_country, _ = w_row
                w_year_text = f"{w_year}年" if w_year > 0 else "公開年不明"
                col_w1, col_w2 = st.columns([4, 1])
                with col_w1:
                    w_key = f"watched_list_{w_id}"
                    if w_key not in st.session_state:
                        st.session_state[w_key] = True
                    st.checkbox(
                        f"{w_title}（{w_year_text} / {w_runtime}分 / {w_country}）",
                        key=w_key,
                        on_change=toggle_watched,
                        args=(w_id, w_key),
                    )
                with col_w2:
                    st.link_button("Filmarks", build_filmarks_url(w_title))

    if user_query.strip():
        if not has_valid_api_key():
            st.error("AI検索には `.env` または Streamlit Secrets の `GEMINI_API_KEY` 設定が必要です。")
            st.stop()

        ai_signature = (
            user_query.strip(),
            selected_country,
            min_runtime,
            max_runtime,
            tuple(selected_genres),
            hide_watched,
        )
        if st.session_state.get("ai_search_signature") != ai_signature:
            st.session_state["ai_search_signature"] = ai_signature
            st.session_state["ai_excluded_ids"] = set()
            st.session_state["ai_batch_num"] = 1

        ai_excluded_ids: set[int] = st.session_state["ai_excluded_ids"]
        batch_num: int = st.session_state["ai_batch_num"]
        combined_excluded = (excluded_ids or set()) | ai_excluded_ids

        with st.spinner("検索中..."):
            candidates, total_available = fetch_vector_candidates(
                user_query.strip(),
                selected_country,
                min_runtime,
                max_runtime,
                selected_genres,
                combined_excluded or None,
            )
            selected_items = []
            if candidates:
                compact_list = [{"id": r[0], "title": r[1], "genres": r[4], "overview": r[6][:150]} for r in candidates]
                picks = rerank_movies_with_gemini(user_query.strip(), json.dumps(compact_list, ensure_ascii=False))
                candidate_map = {r[0]: r for r in candidates}
                selected_items = [
                    (candidate_map[p["id"]], p.get("reason", "")) for p in picks if p.get("id") in candidate_map
                ]

        if batch_num == 1:
            st.caption(f"該当: {len(selected_items)} 件")
        else:
            st.caption(
                f"第 {batch_num} 候補: {len(selected_items)} 件（これまでに表示した {len(ai_excluded_ids)} 件を除外）"
            )

        if not selected_items and batch_num > 1:
            st.info("これ以上表示できる別の候補はありません。「最初の結果に戻す」か、条件を変更してみてください。")
        else:
            for row, reason in selected_items:
                render_movie_item(row, watched_ids, reason)

        has_more = total_available > len(selected_items)
        if selected_items or batch_num > 1:
            st.divider()
            col_more, col_reset = st.columns(2)
            with col_more:
                if st.button(
                    "ほかの検索結果を表示",
                    type="primary",
                    use_container_width=True,
                    disabled=not has_more,
                    key="ai_show_more",
                ):
                    st.session_state["ai_excluded_ids"] = ai_excluded_ids | {row[0] for row, _ in selected_items}
                    st.session_state["ai_batch_num"] = batch_num + 1
                    st.rerun()
            with col_reset:
                if batch_num > 1 and st.button(
                    "最初の結果に戻す",
                    use_container_width=True,
                    key="ai_reset_results",
                ):
                    st.session_state["ai_excluded_ids"] = set()
                    st.session_state["ai_batch_num"] = 1
                    st.rerun()
    else:
        simple_signature = (
            selected_country,
            min_runtime,
            max_runtime,
            tuple(selected_genres),
            sort_option,
            hide_watched,
        )
        if st.session_state.get("simple_search_signature") != simple_signature:
            st.session_state["simple_search_signature"] = simple_signature
            st.session_state["simple_page"] = 0
            st.session_state.setdefault("simple_random_seed", 0)

        movies = search_movies_simple(
            selected_country, min_runtime, max_runtime, sort_option, selected_genres, excluded_ids
        )
        if sort_option == "ランダム":
            movies = list(movies)
            random.Random(st.session_state.get("simple_random_seed", 0)).shuffle(movies)

        page_size = 50
        total_count = len(movies)
        total_pages = max(1, (total_count + page_size - 1) // page_size)
        current_page = min(st.session_state.get("simple_page", 0), total_pages - 1)
        st.session_state["simple_page"] = current_page

        start_idx = current_page * page_size
        end_idx = min(start_idx + page_size, total_count)
        if total_count == 0:
            st.caption("該当: 0 件")
        elif total_pages == 1:
            st.caption(f"該当: {total_count} 件")
        else:
            st.caption(f"該当: {total_count} 件（{start_idx + 1}〜{end_idx} 件目を表示 / 全 {total_pages} ページ）")

        for row in movies[start_idx:end_idx]:
            render_movie_item(row, watched_ids)

        if total_pages > 1 or sort_option == "ランダム":
            st.divider()
            if sort_option == "ランダム":
                col_prev, col_next, col_shuffle = st.columns(3)
            else:
                col_prev, col_next = st.columns(2)
                col_shuffle = None

            with col_prev:
                if st.button(
                    f"前の{page_size}件",
                    use_container_width=True,
                    disabled=current_page == 0,
                    key="simple_prev_page",
                ):
                    st.session_state["simple_page"] = max(0, current_page - 1)
                    st.rerun()
            with col_next:
                if st.button(
                    f"ほかの結果を表示（次の{page_size}件）",
                    type="primary",
                    use_container_width=True,
                    disabled=current_page >= total_pages - 1,
                    key="simple_next_page",
                ):
                    st.session_state["simple_page"] = min(total_pages - 1, current_page + 1)
                    st.rerun()
            if col_shuffle is not None:
                with col_shuffle:
                    if st.button(
                        "別のランダム結果を表示",
                        use_container_width=True,
                        key="simple_shuffle",
                    ):
                        st.session_state["simple_random_seed"] = st.session_state.get("simple_random_seed", 0) + 1
                        st.session_state["simple_page"] = 0
                        st.rerun()


def render_add_page(genre_options: list[str]) -> None:
    """見たいものリストへの映画追加画面を描画する"""
    st.caption(
        "タイトル（一部でも可）を入力して「候補を検索・メタ情報を取得」を押すと、候補映画のメタ情報を自動取得します。複数の候補がある場合は選択できます。"
    )

    # 追加完了後のフォーム初期化（ウィジェット生成前に実行）
    if st.session_state.pop("reset_add_form", False):
        for k in ("add_query_title", "add_title", "add_country", "add_overview"):
            st.session_state[k] = ""
        st.session_state["add_release_year"] = 0
        st.session_state["add_runtime"] = 0
        st.session_state["add_genres"] = []
        st.session_state["add_candidates"] = []
        st.session_state["add_selected_candidate_idx"] = 0

    if "last_added_notice" in st.session_state:
        notice = st.session_state.pop("last_added_notice")
        st.success(notice["message"])
        if notice.get("title"):
            st.link_button("追加した映画をFilmarksで見る", build_filmarks_url(notice["title"]))

    query_title = st.text_input(
        "追加したい映画のタイトル（一部でも可）",
        placeholder="例: ジョーカー、バック・トゥ、インセプション、Dune",
        key="add_query_title",
    )

    if st.button("候補を検索・メタ情報を取得", type="primary", use_container_width=True):
        if not query_title.strip():
            st.warning("映画タイトルを入力してください。")
        elif not has_valid_api_key():
            st.error("メタ情報の自動取得には `.env` または Streamlit Secrets の `GEMINI_API_KEY` 設定が必要です。")
        else:
            with st.spinner("AIが映画候補とメタ情報を取得中..."):
                try:
                    candidates = fetch_movie_candidates(query_title.strip(), genre_options)
                    st.session_state["add_candidates"] = candidates
                    st.session_state["add_selected_candidate_idx"] = 0
                    if not candidates:
                        st.session_state["add_title"] = query_title.strip()
                        st.warning("該当する映画候補が見つかりませんでした。タイトルを変えるか、下のフォームへ手動で入力してください。")
                    else:
                        apply_candidate_to_form(candidates[0])
                        if len(candidates) == 1:
                            st.info("映画を特定し、メタ情報を自動入力しました。内容を確認して追加してください。")
                        else:
                            st.info(f"{len(candidates)} 件の候補が見つかりました。下の候補から選ぶとメタ情報が切り替わります。")
                except Exception as err:
                    st.error(f"メタ情報の取得に失敗しました: {err}")

    candidates: list[dict] = st.session_state.get("add_candidates", [])
    if len(candidates) >= 2:
        if st.session_state.get("add_selected_candidate_idx", 0) >= len(candidates):
            st.session_state["add_selected_candidate_idx"] = 0

        existing_flags = [bool(find_existing_movies_by_title(c["title"])) for c in candidates]

        def format_candidate(i: int) -> str:
            c = candidates[i]
            year_text = f"{c['release_year']}年" if c["release_year"] > 0 else "公開年不明"
            runtime_text = f"{c['runtime']}分" if c["runtime"] > 0 else "時間不明"
            genres_text = ", ".join(c["genres"]) if c["genres"] else "未分類"
            dup_badge = " 【登録済み】" if existing_flags[i] else ""
            return f"{c['title']}{dup_badge}（{year_text} / {runtime_text} / {c['country']} / {genres_text}）"

        st.radio(
            "映画候補を選択",
            options=list(range(len(candidates))),
            format_func=format_candidate,
            key="add_selected_candidate_idx",
            on_change=on_candidate_select,
        )

    st.divider()
    st.subheader("登録内容の確認・編集")

    title_val = st.text_input("タイトル", key="add_title")
    col_y, col_r = st.columns(2)
    with col_y:
        year_val = st.number_input("公開年", min_value=0, max_value=2100, step=1, key="add_release_year")
    with col_r:
        runtime_val = st.number_input("上映時間（分）", min_value=0, max_value=1000, step=1, key="add_runtime")

    country_val = st.text_input("製作国", placeholder="例: アメリカ、日本、イギリス", key="add_country")
    selectable_genres = [g for g in genre_options if g != "未分類"]
    genres_val = st.multiselect("ジャンル", selectable_genres, placeholder="ジャンルを選択", key="add_genres")
    overview_val = st.text_area("あらすじ", height=120, key="add_overview")

    existing = find_existing_movies_by_title(title_val) if title_val.strip() else []
    if existing:
        ex_titles = " / ".join(f"{r[1]}（{r[2]}年・{r[5]}）" for r in existing)
        st.error(f"この映画はすでにリストに登録されているため追加できません: {ex_titles}")

    if st.button(
        "見たいものリストに追加",
        type="primary",
        use_container_width=True,
        disabled=bool(existing),
    ):
        if not title_val.strip():
            st.warning("タイトルを入力するか、上の欄から「候補を検索・メタ情報を取得」を実行してください。")
        else:
            try:
                with st.spinner("リストに追加中..."):
                    new_id, embedded = add_movie_to_database(
                        title=title_val,
                        release_year=int(year_val),
                        runtime=int(runtime_val),
                        genres=genres_val,
                        country=country_val,
                        overview=overview_val,
                    )
            except ValueError as err:
                st.error(str(err))
            else:
                embed_note = "（AI検索にも即反映済み）" if embedded else "（一覧表示に反映済み・AI検索ベクトルは未生成）"
                st.session_state["last_added_notice"] = {
                    "title": title_val.strip(),
                    "message": f"「{title_val.strip()}」（ID: {new_id}）を見たいものリストに追加しました{embed_note}",
                }
                st.session_state["reset_add_form"] = True
                st.rerun()


# --- 画面切替 ---
max_db_runtime, country_options, genre_options = get_filter_options()
if "watched_ids" not in st.session_state:
    st.session_state["watched_ids"] = load_watched_ids()
watched_ids: set[int] = st.session_state["watched_ids"]

selected_page = st.segmented_control(
    "画面切替",
    options=["映画を探す", "映画を追加"],
    default="映画を探す",
    selection_mode="single",
    label_visibility="collapsed",
)
if selected_page is None:
    selected_page = st.session_state.get("current_page", "映画を探す")
st.session_state["current_page"] = selected_page

if selected_page == "映画を探す":
    render_search_page(max_db_runtime, country_options, genre_options, watched_ids)
else:
    render_add_page(genre_options)
