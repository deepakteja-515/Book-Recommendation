import html
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------
# PAGE + BRAND
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="The Reading Room | Find your next favourite",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

    :root {
        --ink: #20213A;
        --muted: #77788D;
        --paper: #FAF8F4;
        --card: #FFFFFF;
        --plum: #563A70;
        --plum-dark: #39264D;
        --coral: #E58A78;
        --gold: #D7A94B;
        --line: #EEE9E3;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { color: var(--ink); }
    .hero {
        padding: 2.4rem 2.6rem;
        border-radius: 26px;
        color: white;
        background: linear-gradient(118deg, #30213F 0%, #634477 58%, #B66E75 100%);
        margin: 0.4rem 0 1.7rem 0;
        box-shadow: 0 16px 38px rgba(55, 34, 70, .15);
    }
    .hero-kicker { color: #F4D9C8; text-transform: uppercase; letter-spacing: 2px;
                   font-size: .76rem; font-weight: 700; }
    .hero h1 { color: white; font-family: 'Playfair Display', serif;
               font-size: clamp(2.1rem, 4vw, 3.5rem); line-height: 1.1;
               margin: .55rem 0 .65rem 0; }
    .hero p { color: #F3EAF1; max-width: 720px; font-size: 1.04rem; margin: 0; }
    .eyebrow { color: var(--plum); text-transform: uppercase; letter-spacing: 1.5px;
               font-size: .72rem; font-weight: 700; }
    .section-title { font-family: 'Playfair Display', serif; font-size: 1.8rem;
                     font-weight: 700; margin: .2rem 0 .35rem 0; }
    .soft-copy { color: var(--muted); font-size: .95rem; }
    .book-card {
        background: var(--card); border: 1px solid var(--line); border-radius: 18px;
        padding: 1rem; height: 100%; box-shadow: 0 7px 22px rgba(42, 31, 47, .045);
    }
    .book-card h3 { font-family: 'Playfair Display', serif; font-size: 1.12rem;
                    line-height: 1.3; margin: .6rem 0 .3rem 0; }
    .book-author { color: var(--muted); font-size: .86rem; min-height: 2.4rem; }
    .rank-pill { display: inline-block; border-radius: 30px; padding: .24rem .65rem;
                 background: #F4EAF3; color: var(--plum); font-size: .72rem;
                 font-weight: 700; margin-bottom: .5rem; }
    .reason { background: #F8F2E9; color: #745B35; border-radius: 10px;
              padding: .55rem .7rem; font-size: .78rem; margin-top: .65rem; }
    .metric-box {
        background: white; border: 1px solid var(--line); border-radius: 15px;
        padding: .9rem 1rem;
    }
    .metric-label { color: var(--muted); font-size: .78rem; }
    .metric-value { color: var(--ink); font-size: 1.55rem; font-weight: 700; }
    [data-testid="stSidebar"] { background: #F0EAE4; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color: var(--plum-dark); }
    .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #563A70, #8C557D);
        border: 0; color: white; border-radius: 12px; font-weight: 700;
        padding: .65rem 1.1rem;
    }
    .stButton > button { border-radius: 11px; }
    div[data-testid="stAlert"] { border-radius: 13px; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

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
# HUMAN-FACING EXPERIENCE
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">A little more you, in every recommendation</div>
      <h1>Find the book<br>you didn’t know you needed.</h1>
      <p>Tell us a little about your reading journey. We’ll look at the books
      you’ve enjoyed and help you discover what might feel right for your next chapter.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Your reading corner")
    st.write("Choose a reader profile to get started.")
    user_ids = sorted(train_data["User-ID"].dropna().unique().tolist())
    if not user_ids:
        st.error("No reader profiles are available in the ratings data.")
        st.stop()
    selected_user = st.selectbox("Reader profile", user_ids)
    top_n = st.select_slider(
        "How many suggestions would you like?",
        options=[5, 8, 10, 12, 15, 20],
        value=10,
    )
    st.markdown("---")
    st.caption("Your suggestions are generated from the reading and rating history in this project dataset.")
    st.caption("The reader ID is used to select a dataset profile; this demo does not create a personal account.")

history = get_user_history(selected_user)
history_ratings = history["RATING_NUM"].dropna()
liked_history = history[history["RATING_NUM"] >= 8]
avg_rating = history_ratings.mean() if not history_ratings.empty else None

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f'<div class="metric-box"><div class="metric-label">Books in this reader’s history</div>'
        f'<div class="metric-value">{history["ISBN_KEY"].nunique():,}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-box"><div class="metric-label">Highly rated books</div>'
        f'<div class="metric-value">{liked_history["ISBN_KEY"].nunique():,}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    rating_text = f"{avg_rating:.1f} / 10" if avg_rating is not None else "—"
    st.markdown(
        f'<div class="metric-box"><div class="metric-label">Average rating given</div>'
        f'<div class="metric-value">{rating_text}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
st.markdown('<div class="eyebrow">Made around your reading history</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Let’s find your next favourite</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="soft-copy">We give more weight to books you rated highly. '
    'If this reader profile has not rated any books highly, we gently fall back '
    'to popular titles rather than showing an empty shelf.</p>',
    unsafe_allow_html=True,
)

if st.button("✨ Find my next reads", type="primary", use_container_width=True):
    with st.spinner("Browsing the shelves for you..."):
        recommendations, used_popularity = content_recommend(selected_user, top_n)
    st.session_state["recommendations"] = recommendations
    st.session_state["recommendation_user"] = selected_user
    st.session_state["recommendation_fallback"] = used_popularity

if (
    "recommendations" in st.session_state
    and st.session_state.get("recommendation_user") == selected_user
):
    recommendations = st.session_state["recommendations"]
    used_popularity = st.session_state.get("recommendation_fallback", False)

    st.divider()
    if used_popularity:
        st.info(
            "This reader profile has no highly rated books to learn from yet, "
            "so we’ve started with popular books they haven’t already read."
        )
    else:
        st.success("Your reading history helped shape these suggestions.")

    if not recommendations:
        st.warning("We couldn't find any new titles for this profile in the current catalogue.")
    else:
        st.markdown('<div class="section-title">Picked for your next chapter 📖</div>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="soft-copy">Here are {len(recommendations)} titles to explore. '
            'Think of these as thoughtful suggestions, not a promise that every book will be a perfect match.</p>',
            unsafe_allow_html=True,
        )
        for start in range(0, len(recommendations), 4):
            row = recommendations[start:start + 4]
            cols = st.columns(4, gap="medium")
            for offset, (col, isbn) in enumerate(zip(cols, row)):
                with col:
                    rank = start + offset + 1
                    reason = (
                        "Based on books you rated 8 or higher"
                        if not used_popularity
                        else "A popular title you haven’t read in this profile"
                    )
                    display_book_card(isbn, rank, reason)

        export_rows = []
        for rank, isbn in enumerate(recommendations, start=1):
            export_rows.append({
                "Recommendation Rank": rank,
                "Book Title": get_book_value(isbn, "Book-Title", "Untitled book"),
                "Author": get_book_value(isbn, "Book-Author", "Not listed"),
                "ISBN": isbn,
                "Reason": (
                    "Similar to highly rated books in this reader profile"
                    if not used_popularity else "Popular title not in this reader's history"
                ),
            })
        export_df = pd.DataFrame(export_rows)
        st.download_button(
            "⬇️ Save your reading list",
            data=export_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="my_reading_list.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------
# DISCOVERY + TRANSPARENCY
# ---------------------------------------------------------------------
st.divider()
tab_about, tab_history, tab_method = st.tabs(
    ["🌿 About this experience", "📚 Reading history", "🔎 How suggestions work"]
)

with tab_about:
    st.markdown("### Books are more than data points.")
    st.write(
        "The Reading Room turns the ratings in this project dataset into a "
        "simple discovery experience. Choose a reader profile, explore a short "
        "list of suggestions, and save titles that catch your eye."
    )
    st.write(
        "Book availability, cover images, and descriptions can vary because "
        "the catalogue is based on the data supplied with the project."
    )

with tab_history:
    st.markdown("### A snapshot of this reader’s shelf")
    if history.empty:
        st.info("There is no reading history recorded for this profile.")
    else:
        recent = history.copy()
        recent["Book Title"] = recent["ISBN_KEY"].map(
            lambda key: get_book_value(key, "Book-Title", "Title not found")
        )
        recent = recent.sort_values("RATING_NUM", ascending=False, na_position="last")
        show_cols = ["Book Title", "ISBN", "Book-Rating"]
        if "Book-Author" in recent.columns:
            show_cols.insert(1, "Book-Author")
        st.dataframe(
            recent[[c for c in show_cols if c in recent.columns]].head(15),
            use_container_width=True,
            hide_index=True,
        )
        if not liked_history.empty:
            st.caption("A few titles this reader rated highly:")
            liked_titles = [
                get_book_value(key, "Book-Title", "Title not found")
                for key in liked_history["ISBN_KEY"].drop_duplicates().head(8)
            ]
            st.write(" · ".join(liked_titles))

with tab_method:
    st.markdown("### A clear explanation, without the jargon")
    st.write(
        "1. We look at the books in the selected reader profile’s history.\n"
        "2. Books rated 8 or higher are treated as positive signals.\n"
        "3. The content-based model compares the text features of those books "
        "with the catalogue and ranks similar titles.\n"
        "4. Books already present in the reader’s history are filtered out.\n"
        "5. If there are no highly rated books to learn from, the app uses the "
        "project’s popularity ranking as a fallback."
    )
    st.caption(
        f"Recommendation approach stored with this project: {model_label}. "
        "This interface does not display unverified accuracy or quality scores."
    )

st.markdown(
    "<div style='text-align:center;color:#9290A0;padding:2rem 0 1rem 0;font-size:.82rem;'>"
    "THE READING ROOM · A book discovery experience"
    "</div>",
    unsafe_allow_html=True,
)
