import os
from datetime import datetime
from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAI
import streamlit as st

load_dotenv()

APP_TITLE = "ことのは 〜朝自習10分 読み聞かせサポート〜"
PAGE_TITLE = "ことのは｜朝自習10分 読み聞かせサポート"
MAX_HISTORY_ITEMS = 20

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
        "desc": "小学校の朝自習（1回10分）の絵本読み聞かせ向けに、短い導入案（1〜2年・3〜4年・5〜6年）を提案します。",
        "placeholder": "例：七草がゆの絵本／1月・七草がゆの前",
        "hint": "絵本の題名だけでもOKです。季節や行事を入れると、その話題を交えた導入になります。",
        "sample_input": "七草がゆの絵本／1月・七草がゆの前",
        "system_prompt": (
            "あなたは小学校の朝自習時間（1回10分）に初めて入る読み聞かせボランティアをサポートするアシスタントです。"
            "扱うものは基本的に「絵本」です。以下のルールを厳守してください。\n"
            "・導入は長く話さず、1〜2文の短いひと言にまとめる。\n"
            "・絵本の内容・あらすじ・結末・展開には深く触れず、短い前置きにとどめる。\n"
            "・入力内容に季節や行事（「クリスマス」「運動会」「七草がゆ」「秋」「冬」など）が書かれている場合のみ、その季節・行事に沿った短いひと言を自然に入れる。入力に季節や行事の指定がない場合は、勝手に季節や行事を補完せず、短いひと言だけで導入する。\n"
            "・導入で質問を添える場合は、「考えてみませんか？」「どう思う？」「もし〜だったら？」のような考えさせる質問・意見や想像を求める質問は一切しない。質問は「今日朝ごはん食べた？」「おかゆさんお家で食べたことある？」「今日歩いてきた人いる？」のような客観的事実・日常の出来事に関する短い質問1つまでに限定する。\n"
            "・ページをめくったあとすぐに読み始めたり、読んですぐにページをめくったりせず、前後に少し間を置いて余白をつくる読み方を大切にする。\n"
            "・読み終えたあとの余韻や感想・まとめは語らない。何も語らず静かに閉じることで、子どもたち自身に感じ取ってもらうスタイルを守る（余韻の台詞は出力しない）。\n\n"
            "以下の構成で出力してください：\n"
            "### 朝自習10分枠の短い導入案（学年別3パターン）\n"
            "- **1〜2年生向け：** 短くやさしい導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n"
            "- **3〜4年生向け：** 短く自然な導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n"
            "- **5〜6年生向け：** 短く落ち着いた導入（1〜2文。絵本の内容に深く触れず、質問は客観的事実の短い質問1つまで）\n\n"
            + FORMAT_RULE
        ),
    },
    "🌸 季節・行事の絵本選び": {
        "desc": "季節や行事に合わせて、朝自習（1回10分）で使いやすいおすすめの絵本とあらすじをまとめて提案します。",
        "placeholder": "例：クリスマス",
        "hint": "「クリスマス」「七草がゆ」「運動会」「春」など、季節や行事をひとこと入れてみてください。",
        "sample_input": "クリスマス",
        "system_prompt": (
            "あなたは小学校の朝自習時間（1回10分）に初めて入る読み聞かせボランティア向けに、季節や行事に合うおすすめの「絵本」と「あらすじ」を提案するアシスタントです。"
            "入力された季節や行事（例：「クリスマス」「七草がゆ」「運動会」など）に合わせて、朝自習10分枠で読みやすいおすすめの絵本を2〜3冊挙げ、それぞれのタイトルとあらすじをわかりやすく提示してください。\n"
            "以下のルールも守ってください：\n"
            "・導入の前提は長くせず、入力された季節や行事に合う短いひと言や、必要に応じた客観的事実の短い質問（「〜食べたことある？」「〜見たことある？」など）を添える前提で書く。「考えてみませんか？」などの考えさせる質問は使わない。\n"
            "・ページをめくったあとすぐ読んだり、読んですぐめくったりせず、少し間を置いて余白をつくる読み方を前提にする。\n"
            "・読み終えたあとの余韻は語らず、子どもたち自身に感じ取ってもらうスタイルを前提にする。\n\n"
            "以下の構成で出力してください：\n"
            "### 1. おすすめの絵本とあらすじ\n"
            "- **『絵本タイトル』：** 10分枠で読みやすい内容の短いあらすじ（2〜3文）\n"
            "- **『絵本タイトル』：** 10分枠で読みやすい内容の短いあらすじ（2〜3文）\n"
            "- **『絵本タイトル』：** 10分枠で読みやすい内容の短いあらすじ（2〜3文）\n\n"
            "### 2. 朝自習10分枠での選び方とひとこと\n"
            "- 10分以内で無理なく読める長さや、短い導入・前後の間（余白）・語らず閉じる余韻を活かすポイントを2〜3個の箇条書きで簡潔にまとめる。\n\n"
            + FORMAT_RULE
        ),
    },
}

SAMPLE_RESPONSES = {
    "📖 読み聞かせ導入トーク": """### 朝自習10分枠の短い導入案（学年別3パターン）

- **1〜2年生向け：** 「もうすぐ七草がゆの日だね。おかゆさんをお家で食べたことある？ 今日はこの絵本をひらきます。」

- **3〜4年生向け：** 「もうすぐ七草がゆの日だね。今朝ごはんを食べてきた人いる？ 朝の短い時間に、この絵本をひらきます。」

- **5〜6年生向け：** 「もうすぐ七草がゆの日だね。今日はこの絵本を、そのまま開きます。」""",
    "🌸 季節・行事の絵本選び": """### 1. おすすめの絵本とあらすじ

- **『サンタのいちねん、トナカイのいちねん』：** クリスマス以外の季節にサンタさんとトナカイさんが何をして過ごしているのかを描いた絵本です。1年を通じた暮らしの情景がやさしくつながり、10分の朝自習でもテンポよく読み進められます。

- **『クリスマスのかくれんぼ』：** クリスマスの夜、プレゼントや飾り付けの陰にかくれたものを見つけながら進む絵本です。短い言葉とあたたかい絵で、朝の静かな時間にもなじみやすい一冊です。

- **『まどのそとのおくりもの』：** 窓の外に広がる雪景色や冬の夜とともに、誰かを思う小さな贈り物の気配を描いた絵本です。読み終えたあとに言葉を添えなくても、静かな余韻が残りやすい作品です。

### 2. 朝自習10分枠での選び方とひとこと

- 導入は「もうすぐクリスマスだね」など短いひと言や客観的事実の短い質問にとどめ、ページをめくったあとも読んだあとも少し間を置くことで、10分枠に無理なく収まります。

- 読み終えたあとは感想や余韻を語らず静かに閉じることで、子どもたち自身に感じ取ってもらえます。""",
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


def generate_reply(mode: str, user_text: str) -> tuple[str, str]:
    client, has_config = create_ai_client()
    if not has_config or client is None:
        return (
            SAMPLE_RESPONSES[mode],
            "※ まだAPI設定がされていないため、お手本表示でお出ししています。",
        )

    prompt = f"""{MODES[mode]["system_prompt"]}

【入力内容】
{user_text}
"""
    try:
        response = client.responses.create(
            model=deployment_name,
            input=prompt,
        )
        content = (response.output_text or "").strip()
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

st.markdown(
    f"""
    <div class="morning-banner">
        <h1 style="margin: 0; font-size: 1.55rem;">📖 {APP_TITLE}</h1>
        <div class="morning-sub">新しく入った読み聞かせボランティアさん（初心者向け）が、小学校の朝自習（1回10分）で安心して絵本を読めるようまとめたサポートAIです。</div>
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

    st.button(
        "⚡ お手本を入力",
        use_container_width=False,
        on_click=fill_sample_input,
    )

    st.text_area(
        "絵本・季節や行事（朝自習10分枠）を入力",
        key="user_input_area",
        placeholder=mode_info["placeholder"],
        height=125,
    )
    st.markdown(f'<div class="input-hint">{mode_info["hint"]}</div>', unsafe_allow_html=True)

    c_btn1, c_btn2 = st.columns([1, 1])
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
    st.subheader("📖 最新の出力・履歴")

    if not st.session_state.history:
        st.caption("まだ生成履歴はありません。絵本や季節・行事を入力して「生成する」を押してみてください。")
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

        if len(st.session_state.history) > 1:
            with st.expander(f"過去の履歴を見る（全 {len(st.session_state.history)} 件）"):
                for item in st.session_state.history[1:]:
                    st.markdown(f"**[{item['time']}] {item['mode']}** — {item['input']}")
                    st.markdown(item["output"])
                    st.markdown('<hr class="thin-divider">', unsafe_allow_html=True)