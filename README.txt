THE READING ROOM — STREAMLIT APP

Files required in one folder:
1. app.py
2. requirements.txt
3. book_recommender_lite.pkl

IMPORTANT:
This app expects the compact pickle bundle created in Colab with these keys:
- books
- train_data
- tfidf_matrix
- book_index
- book_isbns
- popularity_ranking
- best_model_name (optional)

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy:
1. Upload app.py, requirements.txt and book_recommender_lite.pkl to one GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to app.py.
4. Deploy.

The interface uses the content-based recommendation workflow and popularity fallback.
It does not claim model accuracy or recommendation metrics that have not been verified.
