import os
import re
from datetime import datetime
from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAI
import streamlit as st

from books_data import (
    BOOK_DURATIONS,
    BOOK_SELECTION_SYSTEM_PROMPT,
    EVENT_KEYWORDS,
)

load_dotenv()

APP_TITLE = "ふわぽんえほん帳 〜朝自習10分読みきかせサポートAI〜"
PAGE_TITLE = "ふわぽんえほん帳｜朝自習10分読みきかせサポートAI"
MAX_HISTORY_ITEMS = 20


def parse_book_entries(prompt_text: str) -> list[dict]:
    entries: list[dict] = []
    current_section = ""
    for line in prompt_text.splitlines():
        stripped = line.strip()
        if stripped in ["【春】", "【夏】", "【秋】", "【冬】", "【通年】"]:
            current_section = stripped.strip("【】")
        elif stripped.startswith("・") and "/" in stripped:
            parts = [p.strip() for p in stripped[1:].split("/")]
            title = parts[0] if len(parts) >= 1 else ""
            author = parts[1] if len(parts) >= 2 else ""
            kw_raw = parts[2] if len(parts) >= 3 else ""
            keywords = [k.strip() for k in kw_raw.split(",") if k.strip()]
            if title:
                entries.append(
                    {
                        "section": current_section,
                        "title": title,
                        "author": author,
                        "keywords": keywords,
                    }
                )
    return entries


def parse_duration_seconds(duration_str: str | None) -> float | None:
    """『約6分30秒』『約7分半』『約10分弱』などの表記を秒数（概算）に変換する。"""
    if not duration_str:
        return None
    s = duration_str.strip()
    total = 0.0
    matched = False

    m_min = re.search(r"(\d+)\s*分", s)
    if m_min:
        total += float(m_min.group(1)) * 60.0
        matched = True

    m_sec = re.search(r"(\d+)\s*秒", s)
    if m_sec:
        total += float(m_sec.group(1))
        matched = True

    if "半" in s:
        total += 30.0
        matched = True

    if "弱" in s and matched:
        total -= 15.0

    return total if matched else None


def matches_duration_filter(title: str, filter_label: str) -> bool:
    if filter_label == "すべて":
        return True
    raw_duration = BOOK_DURATIONS.get(title)
    sec = parse_duration_seconds(raw_duration)
    if filter_label == "未計測":
        return sec is None
    if sec is None:
        return False
    if filter_label == "〜5分以内":
        return sec <= 5 * 60
    if filter_label == "約5〜8分":
        return 5 * 60 < sec <= 8 * 60
    if filter_label == "約8〜10分":
        return 8 * 60 < sec <= 10 * 60
    if filter_label == "10分超":
        return sec > 10 * 60
    return True


BOOK_ENTRIES = parse_book_entries(BOOK_SELECTION_SYSTEM_PROMPT)
ALLOWED_TITLES = {item["title"] for item in BOOK_ENTRIES}


def find_matching_books(user_text: str, entries: list[dict]) -> list[dict]:
    query = user_text.strip()
    if not query:
        return []

    search_terms = [query]
    for event_key, mapped_words in EVENT_KEYWORDS.items():
        if event_key in query:
            search_terms.extend(mapped_words)

    direct_matches: list[dict] = []
    secondary_matches: list[dict] = []

    for item in entries:
        kw_text = " ".join(item["keywords"])
        full_text = " ".join([item["section"], item["title"], item["author"], kw_text])
        if any(term in item["title"] or term in kw_text for term in search_terms):
            direct_matches.append(item)
        elif any(term in full_text for term in search_terms):
            secondary_matches.append(item)

    return direct_matches + secondary_matches


def clean_reason_text(reason: str) -> str:
    """コロンの後ろの定型句を取り除き、区切りを「・」に揃えて短い表現に整える。"""
    text = reason.strip()
    text = re.sub(r"^(おすすめの理由は|おすすめ理由は|理由は)\s*", "", text)
    text = re.sub(r"(だからです|からです|です)。?$", "", text)
    text = re.sub(r"[、,]", "・", text)
    text = re.sub(r"・{2,}", "・", text)
    return text.strip("・ ").strip()


def append_duration_info(line: str, title: str) -> str:
    """計測データがある絵本の場合、題名・作者の直後に【目安：約〇分】を自動付与する。"""
    duration = BOOK_DURATIONS.get(title)
    sep = "：" if "：" in line else (":" if ":" in line else "")
    if sep:
        head, reason = line.split(sep, 1)
        cleaned_reason = clean_reason_text(reason)
        if duration:
            return f"{head}【目安：{duration}】：{cleaned_reason}"
        return f"{head}：{cleaned_reason}"
    if duration:
        return f"{line}【目安：{duration}】"
    return line


def format_fallback_books(candidates: list[dict]) -> str:
    """AI応答が形式崩れ等で空になった場合でも、一致候補があれば整形して返す。"""
    lines: list[str] = []
    for item in candidates[:5]:
        reason = "・".join(item["keywords"]) if item["keywords"] else item["section"]
        base = f"・『{item['title']}』（{item['author']}）：{reason}"
        lines.append(append_duration_info(base, item["title"]))
    return "\n\n".join(lines)


def filter_book_response(response_text: str, allowed_titles: set[str]) -> tuple[str, list[str]]:
    if response_text.strip() == "見つかりませんでした":
        return "見つかりませんでした", []

    valid_lines: list[str] = []
    rejected_titles: list[str] = []

    for raw_line in response_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_kagi = re.search(r"『([^』]+)』", line)
        if m_kagi:
            title = m_kagi.group(1).strip()
        elif line.startswith("・") and ("：" in line or ":" in line):
            sep = "：" if "：" in line else ":"
            title = line[1:].split(sep, 1)[0].strip()
        else:
            continue

        if title in allowed_titles:
            normalized = line if line.startswith("・") else f"・{line}"
            normalized = append_duration_info(normalized, title)
            valid_lines.append(normalized)
        else:
            rejected_titles.append(title)

    valid_lines = valid_lines[:5]

    if not valid_lines:
        return "見つかりませんでした", rejected_titles

    return "\n\n".join(valid_lines), rejected_titles


raw_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/")
api_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "").strip()
deployment_name = (
    os.environ.get("AZURE_OPENAI_DEPLOYMENT", "").strip()
    or os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", "").strip()
    or "gpt-4.1-mini"
)

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="📖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #faf6ef 0%, #f2ece1 100%);
        color: #2f2a24;
    }
    .morning-banner {
        background: #fffdf9;
        border-left: 6px solid #c87d4b;
        border-top: 1px solid #e6dccb;
        border-right: 1px solid #e6dccb;
        border-bottom: 1px solid #e6dccb;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .morning-sub {
        color: #6b5e50;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .beginner-guide {
        background: #fffdf9;
        border: 1px solid #e4d9c6;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }
    .beginner-title {
        font-weight: 700;
        font-size: 1rem;
        color: #8c4f27;
        margin-bottom: 8px;
    }
    .beginner-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
    }
    @media (max-width: 900px) {
        .beginner-grid {
            grid-template-columns: 1fr;
        }
    }
    .beginner-item {
        background: #faf6ef;
        border: 1px solid #ece2d0;
        border-radius: 10px;
        padding: 10px 12px;
        font-size: 0.88rem;
        line-height: 1.55;
    }
    .catalog-card {
        background: #fffdf9;
        border: 1px solid #e4d9c6;
        border-radius: 12px;
        padding: 16px 18px;
        margin-top: 18px;
    }
    .catalog-row {
        padding: 8px 10px;
        border-bottom: 1px solid #efe7d8;
        font-size: 0.92rem;
        line-height: 1.5;
    }
    .catalog-row:last-child {
        border-bottom: none;
    }
    .catalog-badge {
        display: inline-block;
        background: #f3e8d6;
        color: #7c4722;
        border-radius: 6px;
        padding: 1px 7px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .catalog-duration {
        color: #8c4f27;
        font-weight: 600;
        font-size: 0.84rem;
        margin-left: 6px;
    }
    .catalog-unmeasured {
        color: #8a7f72;
        font-size: 0.82rem;
        margin-left: 6px;
    }
    .catalog-kw {
        color: #6b5e50;
        font-size: 0.85rem;
    }
    .input-hint {
        color: #6b5e50;
        font-size: 0.84rem;
        margin-top: -4px;
        margin-bottom: 8px;
    }
    .latest-meta {
        color: #6b5e50;
        font-size: 0.85rem;
        margin: 0;
        padding: 0;
        line-height: 1.4;
    }
    .thin-divider {
        border: none;
        border-top: 1px solid #dfd3be;
        margin: 0;
        padding: 0;
    }
    .compact-input-line {
        margin: 6px 0 6px 0;
        padding: 0;
        line-height: 1.5;
    }
    div[data-testid="stMarkdownContainer"]:has(.latest-meta),
    div[data-testid="stMarkdownContainer"]:has(.thin-divider),
    div[data-testid="stMarkdownContainer"]:has(.compact-input-line) {
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FORMAT_RULE = (
    "出力は必ずMarkdownで見出し（###）と箇条書き（- ）を使い、見出しと箇条書きの間、および各箇条書きの項目間には空行を入れて整形してください。"
    "全角の罫線（───）や1行に長い箇条書きをつなげる書き方は避けてください。"
)

MODES = {
    "📖 読み聞かせ導入トーク": {
        "desc": "朝自習10分の読み聞かせ向けに、短い導入案を提案します。",
        "placeholder": "例：七草がゆの絵本／1月・七草がゆの前",
        "hint": "絵本の題名や、季節・行事を入れてみてください。",
        "sample_input": "七草がゆの絵本／1月・七草がゆの前",
        "system_prompt": (
            "あなたは小学校の朝自習時間（1回10分）に初めて入る読み聞かせボランティアをサポートするアシスタントです。"
            "扱うものは基本的に「絵本」です。以下のルールを厳守してください。\n"
            "・導入は長く話さず、1〜2文の短いひと言にまとめる。\n"
            "・絵本の内容・あらすじ・結末・展開には深く触れず、短い前置きにとどめる。絵本のあらすじや内容を推測で創作・補完しない。\n"
            "・入力内容に季節や行事（「クリスマス」「運動会」「七草がゆ」「秋」「冬」など）が書かれている場合のみ、その季節・行事に沿った短いひと言を自然に入れる。入力に季節や行事の指定がない場合は、勝手に季節や行事を補完せず、短いひと言だけで導入する。\n"
            "・導入で質問を添える場合は、「考えてみませんか？」「どう思う？」「もし〜だったら？」のような考えさせる質問・意見や想像を求める質問は一切しない。質問は「今日朝ごはん食べた？」「おかゆさんお家で食べたことある？」「今朝、外で冷たい風を感じた人いる？」「さっき教室に入る前に、手洗いやうがいをしてきた人いる？」のような客観的事実・日常の出来事に関する短い質問1つまでに限定する。\n"
            "・ページをめくったあとすぐに読み始めたり、読んですぐにページをめくったりせず、前後に少し間を置いて余白をつくる読み方を大切にする。\n"
            "・読み終えたあとの余韻や感想・まとめは語らない。何も語らず静かに閉じることで、子どもたち自身に感じ取ってもらうスタイルを守る（余韻の台詞は出力しない）。\n\n"
            "以下の構成で出力してください：\n"
            "### 朝自習10分枠の短い導入案\n"
            "- **パターン1：** 短くやさしい導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n"
            "- **パターン2：** 短く自然な導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n"
            "- **パターン3：** 短く落ち着いた導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n\n"
            + FORMAT_RULE
        ),
    },
    "🌸 季節・行事の絵本選び": {
        "desc": "登録済絵本の中から、季節や行事に合う候補（最大5冊・目安表示）を提案します。",
        "placeholder": "例：七夕",
        "hint": "「七夕」「春休み」「雪」など、季節・行事・キーワードを入力してください。",
        "sample_input": "七夕",
        "system_prompt": BOOK_SELECTION_SYSTEM_PROMPT,
    },
}

SAMPLE_RESPONSES = {
    "📖 読み聞かせ導入トーク": """### 朝自習10分枠の短い導入案

- **パターン1：** 「もうすぐ七草がゆの日だね。おかゆさんをお家で食べたことある？ 今日はこの絵本をひらきます。」

- **パターン2：** 「もうすぐ七草がゆの日だね。今朝ごはんを食べてきた人いる？ 朝の短い時間に、この絵本をひらきます。」

- **パターン3：** 「今朝、外に出たとき空気は冷たかった？ 今日はこの絵本をひらきます。」""",
    "🌸 季節・行事の絵本選び": """・『たなばたものがたり』（舟崎克彦）：夏・七夕・昔話

・『たなばたまつり』（松成真理子）：夏・七夕・夜

・『たなばたバス』（藤本ともひこ）：夏・七夕・協力""",
}


def create_ai_client():
    if not api_key or not raw_endpoint:
        return None, False

    if api_version:
        azure_ep = raw_endpoint
        if "/openai/v1" in azure_ep:
            azure_ep = azure_ep.split("/openai/v1", 1)[0]
        return (
            AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=azure_ep,
            ),
            True,
        )

    v1_endpoint = raw_endpoint
    if not v1_endpoint.endswith("/openai/v1"):
        v1_endpoint = f"{v1_endpoint}/openai/v1"
    return OpenAI(base_url=v1_endpoint, api_key=api_key), True


def _request_once(
    client,
    system_prompt: str,
    user_text: str,
    candidates: list[dict] | None = None,
    extra_instruction: str = "",
) -> str:
    composed_user = user_text
    if candidates:
        hint_lines = [
            f"・{b['title']}（{b['author']}）[{b['section']} / {'・'.join(b['keywords'])}]"
            for b in candidates[:15]
        ]
        composed_user += "\n\n【候補の目安（この中または【絵本リスト】から該当するものを1〜5冊選んでください）】\n" + "\n".join(hint_lines)

    if extra_instruction:
        composed_user += f"\n\n{extra_instruction}"

    prompt = f"""{system_prompt}

【入力内容】
{composed_user}
"""
    response = client.responses.create(
        model=deployment_name,
        input=prompt,
    )
    return (response.output_text or "").strip()


def generate_reply(mode: str, user_text: str) -> tuple[str, str]:
    client, has_config = create_ai_client()
    if not has_config or client is None:
        return (
            SAMPLE_RESPONSES[mode],
            "※ まだAPI設定がされていないため、お手本表示でお出ししています。",
        )

    try:
        if mode == "🌸 季節・行事の絵本選び":
            candidates = find_matching_books(user_text, BOOK_ENTRIES)
            extra_instruction = ""
            filtered_content = "見つかりませんでした"
            for _ in range(2):
                raw_content = _request_once(
                    client,
                    MODES[mode]["system_prompt"],
                    user_text,
                    candidates=candidates,
                    extra_instruction=extra_instruction,
                )
                if not raw_content:
                    if candidates:
                        return format_fallback_books(candidates), ""
                    return (
                        SAMPLE_RESPONSES[mode],
                        "※ 少しうまく受け取れなかったため、お手本表示でお出ししています。",
                    )
                filtered_content, rejected = filter_book_response(raw_content, ALLOWED_TITLES)
                if filtered_content != "見つかりませんでした" and not rejected:
                    return filtered_content, ""
                if rejected:
                    ng_list = "・".join(f"『{t}』" for t in rejected)
                    extra_instruction = (
                        f"【再確認】先ほどの回答にリスト外の題名（{ng_list}）が含まれていました。"
                        "必ず【絵本リスト】に存在する題名だけを選び、それ以外は出力しないでください。"
                    )
            if filtered_content == "見つかりませんでした" and candidates:
                return format_fallback_books(candidates), ""
            return filtered_content, ""

        content = _request_once(client, MODES[mode]["system_prompt"], user_text)
        if not content:
            return (
                SAMPLE_RESPONSES[mode],
                "※ 少しうまく受け取れなかったため、お手本表示でお出ししています。",
            )
        return content, ""
    except Exception:
        return (
            SAMPLE_RESPONSES[mode],
            "※ いま通信が混み合っているため、お手本表示でお出ししています。しばらくしてからお試しください。",
        )


def fill_sample_input():
    current_mode = st.session_state.get("selected_mode_radio", "📖 読み聞かせ導入トーク")
    st.session_state["user_input_area"] = MODES[current_mode]["sample_input"]


def clear_history_callback():
    st.session_state["history"] = []


def toggle_catalog_callback():
    st.session_state["show_catalog"] = not st.session_state.get("show_catalog", False)


def generate_callback():
    current_mode = st.session_state.get("selected_mode_radio", "📖 読み聞かせ導入トーク")
    raw_text = st.session_state.get("user_input_area", "")
    target_text = raw_text.strip() or MODES[current_mode]["sample_input"]

    answer_text, status_note = generate_reply(current_mode, target_text)

    history = list(st.session_state.get("history", []))
    history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "mode": current_mode,
            "input": target_text,
            "output": answer_text,
            "status": status_note,
        },
    )
    st.session_state["history"] = history[:MAX_HISTORY_ITEMS]
    st.session_state["user_input_area"] = ""


if "history" not in st.session_state:
    st.session_state.history = []
if "user_input_area" not in st.session_state:
    st.session_state.user_input_area = ""
if "show_catalog" not in st.session_state:
    st.session_state.show_catalog = False

st.markdown(
    f"""
    <div class="morning-banner">
        <h1 style="margin: 0; font-size: 1.55rem;">📖 {APP_TITLE}</h1>
        <div class="morning-sub">読み聞かせグループ『ふわ・ふわ・ぽん』の朝自習10分サポート向けに作りました。新しく入ったボランティアさんも安心して絵本を読めるよう案内します。</div>
    </div>
    <div class="beginner-guide">
        <div class="beginner-title">🌱 初めて入る方向け・10分読み聞かせの3つの基本</div>
        <div class="beginner-grid">
            <div class="beginner-item">
                <strong>1. 表紙やタイトルをそのまま見せる一言</strong><br>
                季節や行事・絵本に合う短いひと言や、ちょっとした質問を添えて、そのまま絵本を開きます。
            </div>
            <div class="beginner-item">
                <strong>2. ページをめくる前の声と間</strong><br>
                最初のひと言から本編へ移るとき、少し落ち着いた声と短い間を置くと朝の空気が整います。<br>
                ページをめくった後は、少し間を置きながら次の文章を読みます。
            </div>
            <div class="beginner-item">
                <strong>3. 閉じたあとの「無言の余白」</strong><br>
                読み終えたあとに感想やまとめは語らず、静かに閉じて子どもたち自身に感じ取ってもらいます。
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([1.2, 1])

with col_left:
    selected_mode = st.radio(
        "モードを選択",
        list(MODES.keys()),
        key="selected_mode_radio",
        horizontal=True,
    )
    mode_info = MODES[selected_mode]
    st.write(mode_info["desc"])

    mid_btn1, mid_btn2 = st.columns([1, 1.15])
    with mid_btn1:
        st.button(
            "⚡ お手本を入力",
            use_container_width=True,
            on_click=fill_sample_input,
        )
    with mid_btn2:
        catalog_btn_label = (
            "登録済絵本一覧を閉じる"
            if st.session_state.show_catalog
            else "📋 登録済絵本一覧"
        )
        st.button(
            catalog_btn_label,
            key="toggle_catalog_button_mid",
            use_container_width=True,
            on_click=toggle_catalog_callback,
        )

    st.text_area(
        "絵本や季節・行事を入力",
        key="user_input_area",
        placeholder=mode_info["placeholder"],
        height=125,
    )
    st.markdown(f'<div class="input-hint">{mode_info["hint"]}</div>', unsafe_allow_html=True)

    c_btn1, c_btn2 = st.columns([1.2, 0.8])
    with c_btn1:
        st.button(
            "生成する",
            type="primary",
            use_container_width=True,
            on_click=generate_callback,
        )
    with c_btn2:
        st.button(
            "履歴をクリア",
            use_container_width=True,
            on_click=clear_history_callback,
        )

with col_right:
    st.subheader("📖 出力・履歴")

    if not st.session_state.history:
        st.caption("まだ生成履歴はありません。入力して「生成する」を押してみてください。")
    else:
        latest = st.session_state.history[0]
        meta_parts = [latest["time"], latest["mode"]]
        if latest["status"]:
            meta_parts.append(latest["status"])
        meta_text = " ｜ ".join(meta_parts)

        st.markdown(
            f'<p class="latest-meta">{meta_text}</p>'
            f'<hr class="thin-divider">'
            f'<p class="compact-input-line"><strong>入力：</strong>{latest["input"]}</p>',
            unsafe_allow_html=True,
        )
        st.markdown(latest["output"])
        st.caption(
            "※ 絵本候補はあらかじめ登録されたリストの中から提案しています。"
            "時間の目安はこのAIの作者が実測したデータです（全絵本に実測値があるわけではありません）。人によって前後しますので、あくまでも目安でお願いします。"
            "実際の読み聞かせ前には、必ず現物の絵本や図書館・書誌情報で内容をご確認ください。"
        )

        if len(st.session_state.history) > 1:
            with st.expander(f"過去の履歴を見る（全 {len(st.session_state.history)} 件）"):
                for item in st.session_state.history[1:]:
                    st.markdown(f"**[{item['time']}] {item['mode']}** — {item['input']}")
                    st.markdown(item["output"])
                    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)

if st.session_state.show_catalog:
    section_counts = {
        sec: sum(1 for item in BOOK_ENTRIES if item["section"] == sec)
        for sec in ["春", "夏", "秋", "冬", "通年"]
    }
    measured_count = sum(1 for item in BOOK_ENTRIES if item["title"] in BOOK_DURATIONS)

    st.markdown('<div class="catalog-card">', unsafe_allow_html=True)
    st.subheader(f"📚 登録済絵本一覧（全 {len(BOOK_ENTRIES)} 冊 ／ 実測目安あり：{measured_count} 冊）")
    st.caption(
        f"春：{section_counts['春']}冊 ／ 夏：{section_counts['夏']}冊 ／ "
        f"秋：{section_counts['秋']}冊 ／ 冬：{section_counts['冬']}冊 ／ "
        f"通年：{section_counts['通年']}冊"
    )

    filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 1.4])
    with filter_col1:
        selected_section = st.selectbox(
            "季節・通年",
            ["すべて", "春", "夏", "秋", "冬", "通年"],
            key="catalog_section_select",
        )
    with filter_col2:
        selected_duration = st.selectbox(
            "時間の目安",
            ["すべて", "〜5分以内", "約5〜8分", "約8〜10分", "10分超", "未計測"],
            key="catalog_duration_select",
        )
    with filter_col3:
        search_keyword = st.text_input(
            "キーワード検索",
            key="catalog_search_input",
            placeholder="例：七夕、雪、ねこ、長谷川義史",
        )

    filtered_entries = BOOK_ENTRIES
    if selected_section != "すべて":
        filtered_entries = [item for item in filtered_entries if item["section"] == selected_section]

    filtered_entries = [
        item for item in filtered_entries if matches_duration_filter(item["title"], selected_duration)
    ]

    if search_keyword.strip():
        kw_query = search_keyword.strip()
        filtered_entries = [
            item
            for item in filtered_entries
            if kw_query in item["title"]
            or kw_query in item["author"]
            or any(kw_query in k for k in item["keywords"])
        ]

    st.markdown(f"**表示件数：{len(filtered_entries)} 冊**")

    if not filtered_entries:
        st.info("条件に合う登録絵本は見つかりませんでした。")
    else:
        rows_html = []
        for item in filtered_entries:
            duration = BOOK_DURATIONS.get(item["title"])
            if duration:
                duration_html = f'<span class="catalog-duration">【目安：{duration}】</span>'
            else:
                duration_html = '<span class="catalog-unmeasured">（目安：未計測）</span>'
            kw_joined = "・".join(item["keywords"])
            rows_html.append(
                f'<div class="catalog-row">'
                f'<span class="catalog-badge">{item["section"]}</span>'
                f'<strong>『{item["title"]}』</strong>（{item["author"]}）'
                f'{duration_html}<br>'
                f'<span class="catalog-kw">キーワード：{kw_joined}</span>'
                f'</div>'
            )
        st.markdown("\n".join(rows_html), unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


  
