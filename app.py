import html
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Bookie | Book Recommendations",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------
# PAGE + BRAND
# ---------------------------------------------------------------------

st.markdown("<style>footer{visibility:hidden;}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# MODEL LOADING
# Expected compact bundle:
# books, train_data, tfidf_matrix, book_index, book_isbns,
# popularity_ranking, best_model_name
# ---------------------------------------------------------------------
PICKLE_PATH = Path(__file__).parent / "book_recommender_lite.pkl"

@st.cache_resource(show_spinner="Getting the shelves ready...")
def load_bundle(path_string: str):
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.name}. Keep it in the same folder as app.py."
        )
    with path.open("rb") as file:
        data = cloudpickle.load(file)

    required = {
        "books", "train_data", "tfidf_matrix", "book_index",
        "book_isbns", "popularity_ranking"
    }
    missing = required.difference(data.keys())
    if missing:
        raise KeyError("The model file is missing: " + ", ".join(sorted(missing)))
    return data

try:
    bundle = load_bundle(str(PICKLE_PATH))
    books = bundle["books"]
    train_data = bundle["train_data"].copy()
    tfidf_matrix = bundle["tfidf_matrix"]
    book_index = bundle["book_index"]
    book_isbns = list(bundle["book_isbns"])
    popularity_ranking = bundle["popularity_ranking"].copy()
    model_label = bundle.get("best_model_name", "Content-based recommendations")
except Exception as exc:
    st.error("We couldn't open the recommendation engine.")
    st.code(str(exc))
    st.info(
        "Check that `book_recommender_lite.pkl` is beside `app.py`, "
        "and that it is the compact bundle created in Colab."
    )
    st.stop()

# ---------------------------------------------------------------------
# DATA PREPARATION + SAFE HELPERS
# ---------------------------------------------------------------------
required_columns = {"User-ID", "ISBN", "Book-Rating"}
missing_columns = required_columns.difference(train_data.columns)
if missing_columns:
    st.error("The ratings data is missing: " + ", ".join(sorted(missing_columns)))
    st.stop()

def clean_isbn(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

train_data["ISBN_KEY"] = train_data["ISBN"].map(clean_isbn)
train_data["RATING_NUM"] = pd.to_numeric(train_data["Book-Rating"], errors="coerce")

book_details = books.copy()
if not {"ISBN", "Book-Title"}.issubset(book_details.columns):
    st.error("The books table must contain ISBN and Book-Title columns.")
    st.stop()

book_details["ISBN_KEY"] = book_details["ISBN"].map(clean_isbn)
metadata_columns = ["ISBN_KEY", "Book-Title"]
for col in ["Book-Author", "Year-Of-Publication", "Publisher",
            "Image-URL-M", "Image-URL-L", "Image-URL-S"]:
    if col in train_data.columns:
        metadata_columns.append(col)

metadata = train_data[metadata_columns].copy() if len(metadata_columns) > 2 else pd.DataFrame()
if not metadata.empty:
    metadata = metadata.drop_duplicates("ISBN_KEY").set_index("ISBN_KEY")
else:
    metadata = pd.DataFrame(index=book_details["ISBN_KEY"].drop_duplicates())

catalog = book_details.drop_duplicates("ISBN_KEY").set_index("ISBN_KEY")
if not metadata.empty:
    for col in metadata.columns:
        if col not in catalog.columns:
            catalog[col] = metadata[col]

# Mapping supports both original ISBN keys and their string form.
index_by_isbn = {clean_isbn(k): v for k, v in book_index.items()}

def get_user_history(user_id):
    return train_data[train_data["User-ID"] == user_id].copy()

def popularity_recommend(user_id, count):
    history = get_user_history(user_id)
    already_read = set(history["ISBN_KEY"])
    ranked = popularity_ranking.copy()
    ranked["_ISBN_KEY"] = ranked["ISBN"].map(clean_isbn)
    ranked = ranked[~ranked["_ISBN_KEY"].isin(already_read)]
    return ranked["_ISBN_KEY"].head(count).tolist()

def content_recommend(user_id, count):
    history = get_user_history(user_id)
    liked = history[history["RATING_NUM"] >= 8]
    liked = liked[liked["ISBN_KEY"].isin(index_by_isbn)]

    if liked.empty:
        return popularity_recommend(user_id, count), True

    positions = [index_by_isbn[isbn] for isbn in liked["ISBN_KEY"].unique()]
    profile = tfidf_matrix[positions].mean(axis=0)
    scores = cosine_similarity(np.asarray(profile), tfidf_matrix).ravel()

    already_read = set(history["ISBN_KEY"])
    ranked_positions = np.argsort(scores)[::-1]
    result = []
    for position in ranked_positions:
        if position >= len(book_isbns):
            continue
        isbn = clean_isbn(book_isbns[position])
        if isbn and isbn not in already_read and isbn in catalog.index:
            result.append(isbn)
        if len(result) >= count:
            break
    return result, False

def get_book_value(isbn, column, default=""):
    if isbn in catalog.index and column in catalog.columns:
        value = catalog.at[isbn, column]
        if pd.notna(value):
            return str(value)
    return default

def get_cover_url(isbn):
    for col in ["Image-URL-M", "Image-URL-L", "Image-URL-S"]:
        url = get_book_value(isbn, col)
        if url.startswith("http"):
            return url
    # Open Library fallback; the app remains usable if cover images are unavailable.
    return f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false"

def display_book_card(isbn, rank, reason):
    title = get_book_value(isbn, "Book-Title", "Untitled book")
    author = get_book_value(isbn, "Book-Author", "Author not listed")
    safe_title = html.escape(title)
    safe_author = html.escape(author)
    cover = get_cover_url(isbn)

    st.markdown('<div class="book-card">', unsafe_allow_html=True)
    st.markdown(f'<span class="rank-pill">YOUR PICK #{rank:02d}</span>', unsafe_allow_html=True)
    st.image(cover, use_container_width=True)
    st.markdown(f"<h3>{safe_title}</h3>", unsafe_allow_html=True)
    st.markdown(f'<div class="book-author">{safe_author}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="reason">{html.escape(reason)}</div>', unsafe_allow_html=True)
    with st.expander("Book details"):
        st.write(f"**ISBN:** {isbn}")
        year = get_book_value(isbn, "Year-Of-Publication")
        publisher = get_book_value(isbn, "Publisher")
        if year:
            st.write(f"**Published:** {year}")
        if publisher:
            st.write(f"**Publisher:** {publisher}")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# DATA PREPARATION + SAFE HELPERS
# ---------------------------------------------------------------------
required_columns = {"User-ID", "ISBN", "Book-Rating"}
missing_columns = required_columns.difference(train_data.columns)
if missing_columns:
    st.error("The ratings data is missing: " + ", ".join(sorted(missing_columns)))
    st.stop()

def clean_isbn(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

train_data["ISBN_KEY"] = train_data["ISBN"].map(clean_isbn)
train_data["RATING_NUM"] = pd.to_numeric(train_data["Book-Rating"], errors="coerce")

book_details = books.copy()
if not {"ISBN", "Book-Title"}.issubset(book_details.columns):
    st.error("The books table must contain ISBN and Book-Title columns.")
    st.stop()

book_details["ISBN_KEY"] = book_details["ISBN"].map(clean_isbn)
metadata_columns = ["ISBN_KEY", "Book-Title"]
for col in ["Book-Author", "Year-Of-Publication", "Publisher",
            "Image-URL-M", "Image-URL-L", "Image-URL-S"]:
    if col in train_data.columns:
        metadata_columns.append(col)

metadata = train_data[metadata_columns].copy() if len(metadata_columns) > 2 else pd.DataFrame()
if not metadata.empty:
    metadata = metadata.drop_duplicates("ISBN_KEY").set_index("ISBN_KEY")
else:
    metadata = pd.DataFrame(index=book_details["ISBN_KEY"].drop_duplicates())

catalog = book_details.drop_duplicates("ISBN_KEY").set_index("ISBN_KEY")
if not metadata.empty:
    for col in metadata.columns:
        if col not in catalog.columns:
            catalog[col] = metadata[col]

# Mapping supports both original ISBN keys and their string form.
index_by_isbn = {clean_isbn(k): v for k, v in book_index.items()}

def get_user_history(user_id):
    return train_data[train_data["User-ID"] == user_id].copy()

def popularity_recommend(user_id, count):
    history = get_user_history(user_id)
    already_read = set(history["ISBN_KEY"])
    ranked = popularity_ranking.copy()
    ranked["_ISBN_KEY"] = ranked["ISBN"].map(clean_isbn)
    ranked = ranked[~ranked["_ISBN_KEY"].isin(already_read)]
    return ranked["_ISBN_KEY"].head(count).tolist()

def content_recommend(user_id, count):
    history = get_user_history(user_id)
    liked = history[history["RATING_NUM"] >= 8]
    liked = liked[liked["ISBN_KEY"].isin(index_by_isbn)]

    if liked.empty:
        return popularity_recommend(user_id, count), True

    positions = [index_by_isbn[isbn] for isbn in liked["ISBN_KEY"].unique()]
    profile = tfidf_matrix[positions].mean(axis=0)
    scores = cosine_similarity(np.asarray(profile), tfidf_matrix).ravel()

    already_read = set(history["ISBN_KEY"])
    ranked_positions = np.argsort(scores)[::-1]
    result = []
    for position in ranked_positions:
        if position >= len(book_isbns):
            continue
        isbn = clean_isbn(book_isbns[position])
        if isbn and isbn not in already_read and isbn in catalog.index:
            result.append(isbn)
        if len(result) >= count:
            break
    return result, False

def get_book_value(isbn, column, default=""):
    if isbn in catalog.index and column in catalog.columns:
        value = catalog.at[isbn, column]
        if pd.notna(value):
            return str(value)
    return default

def get_cover_url(isbn):
    for col in ["Image-URL-M", "Image-URL-L", "Image-URL-S"]:
        url = get_book_value(isbn, col)
        if url.startswith("http"):
            return url
    # Open Library fallback; the app remains usable if cover images are unavailable.
    return f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false"

def display_book_card(isbn, rank, reason):
    title = get_book_value(isbn, "Book-Title", "Untitled book")
    author = get_book_value(isbn, "Book-Author", "Author not listed")
    safe_title = html.escape(title)
    safe_author = html.escape(author)
    cover = get_cover_url(isbn)

    st.markdown('<div class="book-card">', unsafe_allow_html=True)
    st.markdown(f'<span class="rank-pill">YOUR PICK #{rank:02d}</span>', unsafe_allow_html=True)
    st.image(cover, use_container_width=True)
    st.markdown(f"<h3>{safe_title}</h3>", unsafe_allow_html=True)
    st.markdown(f'<div class="book-author">{safe_author}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="reason">{html.escape(reason)}</div>', unsafe_allow_html=True)
    with st.expander("Book details"):
        st.write(f"**ISBN:** {isbn}")
        year = get_book_value(isbn, "Year-Of-Publication")
        publisher = get_book_value(isbn, "Publisher")
        if year:
            st.write(f"**Published:** {year}")
        if publisher:
            st.write(f"**Publisher:** {publisher}")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# DISCOVERY HELPERS
# The source dataset has no verified genre/description field. These are
# transparent, keyword-based topic signals inferred from title/features.
# ---------------------------------------------------------------------
import re

GENRE_KEYWORDS = {
    "Mystery & Thriller": ["mystery", "detective", "murder", "crime", "thriller", "suspense", "secret", "killer"],
    "Romance": ["romance", "love", "lover", "heart", "wedding", "kiss", "bride", "romantic"],
    "Fantasy & Science Fiction": ["fantasy", "dragon", "magic", "wizard", "witch", "space", "galaxy", "alien", "future", "science fiction"],
    "History & War": ["history", "historical", "war", "world war", "battle", "ancient", "empire", "military"],
    "Biography & Memoir": ["biography", "autobiography", "memoir", "life of", "my life", "diary", "letters"],
    "Business & Economics": ["business", "economics", "finance", "money", "investment", "leadership", "management", "marketing"],
    "Science & Technology": ["science", "technology", "computer", "physics", "biology", "mathematics", "engineering", "internet"],
    "Self-Help & Psychology": ["self help", "psychology", "mind", "habit", "success", "motivation", "happiness", "stress", "personality"],
    "Literature & Classics": ["classic", "poem", "poetry", "literature", "selected poems", "plays", "novel", "shakespeare"],
    "Children & Young Adult": ["children", "kids", "juvenile", "young adult", "school", "tale", "fairy"],
    "Travel & Culture": ["travel", "journey", "culture", "india", "country", "world", "guide", "geography"],
    "Religion & Philosophy": ["religion", "philosophy", "bible", "christian", "buddh", "islam", "spiritual", "faith"],
}

def infer_topics(isbn):
    title = get_book_value(isbn, "Book-Title", "")
    features = get_book_value(isbn, "Book-Features", "")
    text_value = f"{title} {features}".lower()
    matched = []
    for genre, words in GENRE_KEYWORDS.items():
        if any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text_value) for word in words):
            matched.append(genre)
    return matched or ["General Fiction & Other"]

def get_catalog_frame():
    frame = catalog.reset_index().copy()
    if "ISBN_KEY" not in frame.columns:
        frame["ISBN_KEY"] = frame["ISBN"].map(clean_isbn)
    frame["TITLE_SEARCH"] = frame.get("Book-Title", "").fillna("").astype(str)
    frame["AUTHOR_SEARCH"] = frame.get("Book-Author", "").fillna("").astype(str)
    frame["PUBLISHER_SEARCH"] = frame.get("Publisher", "").fillna("").astype(str)
    frame["TOPICS"] = frame["ISBN_KEY"].map(infer_topics)
    return frame

catalog_view = get_catalog_frame()

def user_content_scores(user_id):
    history = get_user_history(user_id)
    liked = history[history["RATING_NUM"] >= 8]
    liked = liked[liked["ISBN_KEY"].isin(index_by_isbn)]
    if liked.empty:
        return None
    positions = [index_by_isbn[key] for key in liked["ISBN_KEY"].drop_duplicates()]
    profile = tfidf_matrix[positions].mean(axis=0)
    return cosine_similarity(np.asarray(profile), tfidf_matrix).ravel()

def discover_ranked(user_id, count=8, topic=None, query="", sort_mode="For this reader"):
    history = get_user_history(user_id)
    already_read = set(history["ISBN_KEY"])
    frame = catalog_view.copy()
    frame = frame[~frame["ISBN_KEY"].isin(already_read)]
    if topic and topic != "All topics":
        frame = frame[frame["TOPICS"].apply(lambda values: topic in values)]
    if query.strip():
        q = query.strip().casefold()
        frame = frame[
            frame["TITLE_SEARCH"].str.casefold().str.contains(q, na=False, regex=False)
            | frame["AUTHOR_SEARCH"].str.casefold().str.contains(q, na=False, regex=False)
            | frame["PUBLISHER_SEARCH"].str.casefold().str.contains(q, na=False, regex=False)
        ]
    if frame.empty:
        return []

    scores = user_content_scores(user_id)
    if sort_mode == "Popular":
        pop = popularity_ranking.copy()
        pop["_ISBN_KEY"] = pop["ISBN"].map(clean_isbn)
        pop_map = dict(zip(pop["_ISBN_KEY"], range(len(pop), 0, -1)))
        frame["_SCORE"] = frame["ISBN_KEY"].map(pop_map).fillna(0)
    elif scores is not None:
        score_map = {
            clean_isbn(isbn): float(scores[pos])
            for pos, isbn in enumerate(book_isbns)
            if pos < len(scores)
        }
        frame["_SCORE"] = frame["ISBN_KEY"].map(score_map).fillna(0)
        # Blend a little popularity signal to avoid an overly narrow list.
        pop = popularity_ranking.copy()
        pop["_ISBN_KEY"] = pop["ISBN"].map(clean_isbn)
        pop_map = dict(zip(pop["_ISBN_KEY"], range(len(pop), 0, -1)))
        frame["_SCORE"] += frame["ISBN_KEY"].map(pop_map).fillna(0) * 0.00001
    else:
        pop = popularity_ranking.copy()
        pop["_ISBN_KEY"] = pop["ISBN"].map(clean_isbn)
        pop_map = dict(zip(pop["_ISBN_KEY"], range(len(pop), 0, -1)))
        frame["_SCORE"] = frame["ISBN_KEY"].map(pop_map).fillna(0)

    frame = frame.sort_values("_SCORE", ascending=False)
    return frame["ISBN_KEY"].head(count).tolist()

def render_book_shelf(title, isbns, reason, key_prefix):
    if not isbns:
        st.info("No matching books were found in the current catalogue. Try a broader topic or search.")
        return
    st.markdown(f'<div class="shelf-heading">{html.escape(title)}</div>', unsafe_allow_html=True)
    for start in range(0, len(isbns), 4):
        cols = st.columns(4, gap="medium")
        for col, isbn in zip(cols, isbns[start:start+4]):
            with col:
                book_title = get_book_value(isbn, "Book-Title", "Untitled book")
                author = get_book_value(isbn, "Book-Author", "Author not listed")
                topics = ", ".join(infer_topics(isbn)[:2])
                with st.container(border=True):
                    st.image(get_cover_url(isbn), use_container_width=True)
                    st.markdown(f"**{html.escape(book_title)}**")
                    st.caption(author)
                    st.caption(topics)
                    st.caption(reason)
                    fav_key = f"fav_{isbn}"
                    if st.button("Saved" if st.session_state.get(fav_key) else "Add to favourites",
                                 key=f"{key_prefix}_{isbn}", use_container_width=True):
                        st.session_state[fav_key] = not st.session_state.get(fav_key, False)
                        st.rerun()
                    with st.expander("Book details"):
                        st.write(f"ISBN: {isbn}")
                        year = get_book_value(isbn, "Year-Of-Publication")
                        publisher = get_book_value(isbn, "Publisher")
                        if year: st.write(f"Published: {year}")
                        if publisher: st.write(f"Publisher: {publisher}")


# ---------------------------------------------------------------------
# BOOKIE — BOOK RECOMMENDATION EXPERIENCE
# ---------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
:root {
  --bg:#101012; --panel:#1b1a1d; --panel2:#242126; --text:#f3eee9;
  --muted:#aaa2a0; --line:#383238; --accent:#c72b3b; --accent2:#8e1f2b;
}
.stApp {background:var(--bg); color:var(--text);}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.block-container {padding-top:1rem; padding-bottom:3rem; max-width:1600px;}
h1,h2,h3,p,label {color:var(--text);}
[data-testid="stHeader"] {background:rgba(16,16,18,.96);}
[data-testid="stSidebar"] {background:#171619; border-right:1px solid #302b30;}
[data-testid="stSidebar"] * {color:#eee8e4;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {font-family:'Playfair Display',serif;color:#fff;letter-spacing:.3px;}
[data-testid="stSidebar"] hr {border-color:#393238;}
.hero {
 display:flex; align-items:center; min-height:250px; padding:2.5rem 2.7rem;
 border-radius:10px; color:#f6efeb;
 background:radial-gradient(ellipse at 78% 45%,rgba(137,27,43,.42),transparent 38%),
            linear-gradient(112deg,#1a1115 0%,#261217 55%,#171316 100%);
 border:1px solid #54232c; margin:.4rem 0 1.8rem; overflow:hidden;
}
.hero .kicker {font-size:.7rem;letter-spacing:2.8px;text-transform:uppercase;color:#d58a91;font-weight:700;}
.hero h1 {font-family:'Playfair Display',serif;color:#fff;font-size:clamp(2.3rem,4vw,3.7rem);
 font-weight:600;letter-spacing:-1px;line-height:1.08;margin:.65rem 0;}
.hero h1 span {color:#dc3948;}
.hero p {color:#d0c4c2;max-width:680px;font-size:1rem;line-height:1.7;margin:0;}
.hero-books {display:flex;justify-content:center;align-items:center;gap:1rem;padding:.4rem;}
.hero-books img {height:175px;width:112px;object-fit:cover;border-radius:3px;box-shadow:0 16px 28px rgba(0,0,0,.5);border:1px solid #55434a;}
.hero-books img:nth-child(2) {height:205px;width:132px;}
.section-kicker {color:#d47b84;font-weight:700;font-size:.7rem;letter-spacing:2.2px;text-transform:uppercase;}
.shelf-heading {font-family:'Playfair Display',serif;font-size:1.55rem;font-weight:600;
 margin:1.45rem 0 .85rem;color:#f5eeea;letter-spacing:-.2px;}
div[data-testid="stVerticalBlockBorderWrapper"] {background:#1c1a1e;border:1px solid #393238;border-radius:8px;box-shadow:0 5px 18px rgba(0,0,0,.18);transition:transform .18s ease,border-color .18s ease;}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {border-color:#80505a;transform:translateY(-2px);}
[data-testid="stImage"] img {border-radius:5px;object-fit:cover;}
.stButton>button[kind="primary"] {background:#bd2637;color:white;border:1px solid #bd2637;border-radius:5px;font-weight:700;padding:.62rem 1rem;}
.stButton>button[kind="primary"]:hover {background:#961d2b;color:white;border-color:#961d2b;}
.stButton>button {background:#211e22;color:#eee8e4;border:1px solid #494148;border-radius:5px;}
.stButton>button:hover {border-color:#c75a66;color:white;background:#2a2227;}
.stTextInput input,.stSelectbox div[data-baseweb="select"],.stMultiSelect div[data-baseweb="select"],.stNumberInput input {background:#211e22;color:#f2ece8;border-color:#494148;border-radius:5px;}
div[data-testid="stMetric"] {background:#1c1a1e;border:1px solid #393238;padding:1rem;border-radius:8px;}
div[data-testid="stMetric"] label,div[data-testid="stMetric"] [data-testid="stMetricLabel"] {color:#b7acad;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#fff;}
div[data-testid="stAlert"] {background:#211d21;color:#eee8e4;border:1px solid #494148;}
div[data-testid="stExpander"] {background:#1c1a1e;border:1px solid #393238;border-radius:7px;}
div[data-testid="stTabs"] button {color:#eee8e4;font-weight:600;}
hr {border-color:#393238;}
small,.stCaption,.small-note {color:#aaa2a0!important;}
.stRadio [role="radiogroup"] {gap:.35rem;}
.stRadio [role="radio"] {background:#211e22;border:1px solid #494148;padding:.45rem .7rem;border-radius:5px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# Sidebar: profile, discovery mode and result controls.
user_ids = sorted(train_data["User-ID"].dropna().unique().tolist())
if not user_ids:
    st.error("No reader profiles are available in the ratings data.")
    st.stop()

all_topics = ["All topics"] + sorted({topic for values in catalog_view["TOPICS"] for topic in values})
with st.sidebar:
    st.markdown("## BOOKIE")
    st.caption("Your next favourite book starts here.")
    st.markdown("---")
    st.markdown("### Reader profile")
    selected_user = st.selectbox("Choose a reader profile", user_ids, index=0)
    st.markdown("### Discovery preferences")
    selected_topic = st.selectbox("Explore a topic", all_topics, index=0)
    sort_mode = st.radio("Recommendation style",
                         ["For this reader", "Popular"],
                         horizontal=False)
    top_n = st.slider("Books to show", min_value=5, max_value=10, value=8, step=1)
    st.markdown("---")
    st.markdown("### Quick navigation")
    page = st.radio("Go to", ["Discover", "Search books", "My favourites", "Your insights"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.caption("Book recommendations powered by your reading history. Topic labels are estimated from available title and feature text.")

history = get_user_history(selected_user)
history_ratings = history["RATING_NUM"].dropna()
liked_history = history[history["RATING_NUM"] >= 8]
avg_rating = history_ratings.mean() if not history_ratings.empty else None

# Use real catalogue covers in the hero instead of decorative symbols or emoji.
hero_isbns = []
for candidate in popularity_recommend(selected_user, 3):
    if candidate not in hero_isbns:
        hero_isbns.append(candidate)
hero_isbns = (hero_isbns + [x for x in catalog_view["ISBN_KEY"].tolist() if x not in hero_isbns])[:3]

hero_left, hero_right = st.columns([1.55, 1], vertical_alignment="center")
with hero_left:
    st.markdown("""
    <div class="hero">
      <div class="hero-copy">
        <div class="kicker">BOOKIE · PERSONAL READING</div>
        <h1>Entering a <span>World of Books.</span></h1>
        <p>Discover your next read through thoughtful recommendations shaped by reading history, interests and reader activity. Explore the catalogue and build a shelf worth returning to.</p>
      </div>
    </div>
    """, unsafe_allow_html=True)
with hero_right:
    cover_cols = st.columns(3, gap="small")
    for cover_col, hero_isbn in zip(cover_cols, hero_isbns):
        with cover_col:
            st.image(get_cover_url(hero_isbn), use_container_width=True)

# Summary strip
m1,m2,m3,m4 = st.columns(4)
m1.metric("Books in reader history", f"{history['ISBN_KEY'].nunique():,}")
m2.metric("Highly rated books", f"{liked_history['ISBN_KEY'].nunique():,}")
m3.metric("Average rating", f"{avg_rating:.1f}/10" if avg_rating is not None else "—")
m4.metric("Books in catalogue", f"{len(catalog_view):,}")

if page == "Discover":
    st.markdown('<div class="section-kicker">Personalized discovery</div>', unsafe_allow_html=True)
    st.markdown("## Recommended for you")
    st.caption("Personalized book recommendations, popular titles and curated topic shelves.")

    # Main search bar: title, author or publisher.
    qcol, bcol = st.columns([5,1])
    with qcol:
        search_query = st.text_input("Search the catalogue", placeholder="Search by book title, author or publisher…",
                                     label_visibility="collapsed", key="discover_search")
    with bcol:
        search_clicked = st.button("Search", type="primary", use_container_width=True)

    if search_clicked or search_query:
        found = discover_ranked(selected_user, top_n, topic=None, query=search_query,
                                sort_mode=sort_mode)
        render_book_shelf(f"Search results · {len(found)} books", found,
                          "Matched your search", "search")
        st.divider()

    if selected_topic != "All topics":
        topic_books = discover_ranked(selected_user, top_n, topic=selected_topic, sort_mode=sort_mode)
        render_book_shelf(f"Explore {selected_topic}", topic_books,
                          f"Topic match · {sort_mode}", "topic")
    else:
        personalized = discover_ranked(selected_user, top_n, sort_mode=sort_mode)
        render_book_shelf("Picked for your reading profile", personalized,
                          "Based on highly rated reading history and popularity", "personal")
        st.divider()
        popular = discover_ranked(selected_user, top_n, sort_mode="Popular")
        render_book_shelf("Popular on the shelf", popular,
                          "Ranked using the project's weighted popularity score", "popular")

        st.divider()
        st.markdown('<div class="section-kicker">Browse by interest</div>', unsafe_allow_html=True)
        st.markdown("## Find a topic for your next read")
        topic_cols = st.columns(3)
        topic_list = [x for x in all_topics if x != "All topics"]
        for i, topic in enumerate(topic_list):
            with topic_cols[i % 3]:
                if st.button(topic, key=f"topic_pick_{i}", use_container_width=True):
                    st.session_state["topic_jump"] = topic
                    st.rerun()
        chosen_topic = st.session_state.get("topic_jump")
        if chosen_topic:
            topic_books = discover_ranked(selected_user, top_n, topic=chosen_topic, sort_mode=sort_mode)
            render_book_shelf(f"More in {chosen_topic}", topic_books,
                              "Estimated topic match, ranked for discovery", "topic_shelf")

elif page == "Search books":
    st.markdown('<div class="section-kicker">Explore the catalogue</div>', unsafe_allow_html=True)
    st.markdown("## Search and refine")
    query = st.text_input("Find a book", placeholder="Enter a title, author or publisher")
    f1, f2 = st.columns(2)
    with f1:
        topic_filter = st.selectbox("Topic category", all_topics, key="search_topic")
    with f2:
        author_options = sorted(x for x in catalog_view["AUTHOR_SEARCH"].dropna().unique() if x.strip())
        author_filter = st.selectbox("Author", ["All authors"] + author_options, key="author_filter")
    results = discover_ranked(selected_user, top_n=10, topic=None if topic_filter=="All topics" else topic_filter,
                              query=query, sort_mode=sort_mode)
    if author_filter != "All authors":
        results = [isbn for isbn in results if get_book_value(isbn, "Book-Author", "") == author_filter]
    render_book_shelf(f"Results · {len(results)} found", results,
                      "Filtered catalogue result", "catalogue")

elif page == "My favourites":
    st.markdown('<div class="section-kicker">Your personal shelf</div>', unsafe_allow_html=True)
    st.markdown("## My favourites")
    favourites = [key[4:] for key, value in st.session_state.items()
                  if key.startswith("fav_") and value]
    render_book_shelf("Saved books", favourites, "Saved during this session", "favourites")
    if not favourites:
        st.info("Your favourites shelf is empty. Use the Add to favourites button on any book card to save a title.")

elif page == "Your insights":
    st.markdown('<div class="section-kicker">Your reading signals</div>', unsafe_allow_html=True)
    st.markdown("## Your insights")
    if history.empty:
        st.info("No reading history is available for this profile.")
    else:
        left,right = st.columns(2)
        with left:
            st.markdown("### Rating distribution")
            rating_counts = history["RATING_NUM"].dropna().value_counts().sort_index()
            st.bar_chart(rating_counts)
        with right:
            st.markdown("### Most-read authors")
            history_titles = history.copy()
            history_titles["Author"] = history_titles["ISBN_KEY"].map(
                lambda x: get_book_value(x, "Book-Author", "Unknown"))
            st.bar_chart(history_titles["Author"].value_counts().head(10))
        st.markdown("### Your reading history")
        display = history.copy()
        display["Book title"] = display["ISBN_KEY"].map(
            lambda x: get_book_value(x, "Book-Title", "Title not found"))
        cols = ["Book title", "ISBN", "Book-Rating"]
        if "Book-Author" in display.columns: cols.insert(1, "Book-Author")
        st.dataframe(display[[c for c in cols if c in display.columns]].head(30),
                     use_container_width=True, hide_index=True)

st.divider()
with st.expander("How recommendations work"):
    st.write(
        "The existing content-based engine builds a reader profile from books rated 8 or higher, "
        "then compares that profile with TF-IDF book-feature vectors using cosine similarity. "
        "Books already present in the reader's rating history are excluded. When there is no "
        "highly rated history, popularity ranking provides a fallback."
    )
    st.write(
        "The dataset does not contain verified genre labels or book descriptions. Topic shelves "
        "are therefore estimated from keywords in the available title and feature text; they are "
        "discovery aids, not authoritative classifications."
    )
    st.caption(f"Recommendation model recorded in the deployment bundle: {model_label}")

st.markdown("<div style='text-align:center;color:#777970;padding:2rem 0 1rem;font-size:.8rem;'>BOOKIE · FIND YOUR NEXT FAVOURITE BOOK</div>",
            unsafe_allow_html=True)
