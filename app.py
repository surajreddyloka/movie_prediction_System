import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.model import MovieRecommender
from src.api import get_movie_details

# Page configuration
st.set_page_config(
    page_title="CineMatch AI | Intelligent Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling for a state-of-the-art cinematic UI
st.markdown("""
<style>
    /* Modern color scheme and typography */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Sidebar styling */
    .css-1542g73 {
        background-color: #0f111a;
    }
    
    /* Premium Title and Header Styling */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #8a8d9a;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Movie Card Container and hover effects */
    .movie-card {
        background: #1e2230;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border: 1px solid #2d3246;
    }
    
    .movie-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 12px 25px rgba(255, 75, 43, 0.3);
        border-color: #ff4b2b;
    }
    
    /* Rating Pill styling */
    .rating-badge {
        background: linear-gradient(135deg, #f5af19 0%, #f12711 100%);
        color: white;
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 5px;
        margin-bottom: 8px;
    }
    
    .match-badge {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 5px;
        margin-bottom: 8px;
    }

    /* Custom CSS to hide default Streamlit branding slightly */
    footer {visibility: hidden;}
    
    /* Genre pills styling */
    .genre-pill {
        background-color: #2b3046;
        color: #c9ccd8;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        margin-right: 5px;
        margin-bottom: 5px;
        display: inline-block;
        font-weight: 400;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #ffffff;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-left: 5px solid #ff4b2b;
        padding-left: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Recommender and Cache resources for smooth performance
@st.cache_resource
def get_recommender():
    recommender = MovieRecommender()
    recommender.load_data()
    recommender.build_recommendation_engine(min_ratings=5)
    recommender.train_svd_model(n_factors=15)
    return recommender

# Load engine
try:
    with st.spinner("🚀 Bootstrapping recommendation intelligence engine..."):
        recommender = get_recommender()
except Exception as e:
    st.error(f"Failed to load dataset. Make sure you downloaded it first! Error: {e}")
    st.stop()

# Helper function to render a movie grid with TMDB metadata
def render_movie_grid(movies_df, is_recommendation=False, score_col=None):
    if movies_df.empty:
        st.warning("No movies match the specified criteria.")
        return
        
    # Standardize columns to 4 per row
    cols_per_row = 4
    num_movies = len(movies_df)
    rows = (num_movies + cols_per_row - 1) // cols_per_row
    
    for r in range(rows):
        cols = st.columns(cols_per_row)
        for c in range(cols_per_row):
            idx = r * cols_per_row + c
            if idx < num_movies:
                movie = movies_df.iloc[idx]
                
                # Fetch metadata dynamically from TMDB
                tmdb_id = movie.get('tmdbId')
                details = get_movie_details(tmdb_id)
                
                with cols[c]:
                    # Create card container
                    st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                    
                    # Poster Image
                    st.image(details['poster_url'], use_container_width=True)
                    
                    # Title & Year
                    title = movie['clean_title']
                    year_val = f" ({int(movie['year'])})" if not pd.isna(movie['year']) else ""
                    st.markdown(f"### **{title}{year_val}**")
                    
                    # Rating Badge / Match score
                    if is_recommendation and score_col in movie:
                        match_pct = int(min(99.0, movie[score_col] * 20)) # Normalize out of 100% (assuming max score is ~5)
                        st.markdown(f'<span class="match-badge">🎯 {match_pct}% Match Score</span>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<span class="rating-badge">⭐ {movie["avg_rating"]} / 5.0</span>', unsafe_allow_html=True)
                    
                    # Genre pills
                    genres_to_show = details['genres'] if details['genres'] else movie['genre_list']
                    # Limit to 3 genres
                    for genre in genres_to_show[:3]:
                        st.markdown(f'<span class="genre-pill">{genre}</span>', unsafe_allow_html=True)
                        
                    # Overview expander
                    with st.expander("Read Overview"):
                        st.write(details['overview'])
                        
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.write("") # Spacer

# App Title & Layout
st.markdown('<h1 class="main-title">🎬 CineMatch AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Next-Generation Collaborative Filtering Recommendation & Matrix Decompositions Engine</p>', unsafe_allow_html=True)

# Navigation tabs
tab_home, tab_similar, tab_analytics = st.tabs([
    "🏠 Personalized Recommender", 
    "🔍 Similar Movie Explorer", 
    "📊 Engine Diagnostics & Latent Space"
])

# Sidebar Controls
st.sidebar.markdown("## ⚙️ Filter Engine")
selected_genres = st.sidebar.multiselect(
    "Preferred Genres",
    options=sorted(list(set([g for sublist in recommender.movies_df['genre_list'] for g in sublist]))),
    default=[]
)

min_rating_filter = st.sidebar.slider(
    "Minimum Average Rating",
    min_value=0.0,
    max_value=5.0,
    value=3.0,
    step=0.5
)

# Year filters
min_year, max_year = int(recommender.movies_df['year'].min()), int(recommender.movies_df['year'].max())
year_range = st.sidebar.slider(
    "Release Year Range",
    min_value=1900,
    max_value=2026,
    value=(1980, 2026)
)

# --- Tab 1: Personalized Recommender ---
with tab_home:
    st.markdown('<h2 class="section-header">Rate your favorites to generate AI recommendations</h2>', unsafe_allow_html=True)
    st.markdown("Select at least 3 movies that you love, rate them, and CineMatch AI will use Item-Item Collaborative Filtering models to calculate your custom movie match metrics.")
    
    # Session state for user profile ratings
    if 'profile_ratings' not in st.session_state:
        st.session_state['profile_ratings'] = {}
        
    # Input Row for adding movies
    col_sel, col_rat, col_btn = st.columns([5, 2, 2])
    
    # Sort movies by average rating & rating count to show relevant popular ones first in selectbox
    popular_selections = recommender.movies_df.sort_values(by='rating_count', ascending=False)
    movie_options = popular_selections[['movieId', 'title']].values.tolist()
    movie_dict = {row[1]: row[0] for row in movie_options}
    
    with col_sel:
        movie_select = st.selectbox(
            "Search and select movie:",
            options=list(movie_dict.keys()),
            help="Type a movie title to search"
        )
        
    with col_rat:
        rating_select = st.slider(
            "Your Rating:",
            min_value=1.0,
            max_value=5.0,
            value=4.0,
            step=0.5
        )
        
    with col_btn:
        st.write("") # Padding
        st.write("") 
        if st.button("➕ Add to Profile", use_container_width=True):
            selected_movie_id = movie_dict[movie_select]
            st.session_state['profile_ratings'][selected_movie_id] = rating_select
            st.success(f"Added {movie_select} ({rating_select}⭐) to profile!")
            
    # Display current user profile ratings
    if st.session_state['profile_ratings']:
        st.write("---")
        st.markdown("### **Your Virtual Cinematic Profile**")
        
        # Display selected movies in small chips
        profile_cols = st.columns(min(len(st.session_state['profile_ratings']), 6))
        for idx, (m_id, r_val) in enumerate(st.session_state['profile_ratings'].items()):
            m_title = recommender.movies_df[recommender.movies_df['movieId'] == m_id]['title'].values[0]
            col_idx = idx % len(profile_cols)
            with profile_cols[col_idx]:
                st.info(f"**{m_title}**\n\n⭐ {r_val}")
                if st.button("🗑️ Remove", key=f"del_{m_id}"):
                    del st.session_state['profile_ratings'][m_id]
                    st.rerun()
                    
        # Generate Recommendations button
        st.write("---")
        if st.button("🎬 Generate AI Matches", type="primary", use_container_width=True):
            if len(st.session_state['profile_ratings']) < 1:
                st.warning("Please add at least 1 movie to your profile first!")
            else:
                with st.spinner("🤖 Simulating user profile embeddings and computing collaborative similarity maps..."):
                    # Get personalized predictions
                    recs = recommender.get_personalized_recommendations(
                        st.session_state['profile_ratings'],
                        top_n=20
                    )
                    
                    # Apply sidebar filters
                    if selected_genres:
                        for g in selected_genres:
                            recs = recs[recs['genres'].str.contains(g, case=False, na=False)]
                            
                    recs = recs[recs['avg_rating'] >= min_rating_filter]
                    recs = recs[(recs['year'] >= year_range[0]) & (recs['year'] <= year_range[1])]
                    
                    st.markdown('<h2 class="section-header">Recommended For You</h2>', unsafe_allow_html=True)
                    render_movie_grid(recs.head(8), is_recommendation=True, score_col='predicted_score')
    else:
        # Default view (cold start) -> display popular high rated movies
        st.info("💡 Add some movies to your virtual profile above to generate personalized AI recommendations. Below are standard top-rated movies matching your sidebar filters.")
        
        # Top-rated movies falling back
        top_movies = recommender.get_top_rated_movies(genres=selected_genres, min_ratings=50, top_n=8)
        top_movies = top_movies[top_movies['avg_rating'] >= min_rating_filter]
        top_movies = top_movies[(top_movies['year'] >= year_range[0]) & (top_movies['year'] <= year_range[1])]
        
        render_movie_grid(top_movies.head(8))

# --- Tab 2: Similar Movie Explorer ---
with tab_similar:
    st.markdown('<h2 class="section-header">Find movies that match a specific favorite</h2>', unsafe_allow_html=True)
    
    col_explorer_sel, col_spacer = st.columns([6, 3])
    with col_explorer_sel:
        target_movie_title = st.selectbox(
            "Select target movie to analyze similar entries:",
            options=recommender.movies_df.sort_values(by='title')['title'].values,
            key="similar_target"
        )
        
    if target_movie_title:
        target_movie = recommender.movies_df[recommender.movies_df['title'] == target_movie_title].iloc[0]
        target_id = target_movie['movieId']
        
        st.write("---")
        # Display main movie card details in columns
        target_details = get_movie_details(target_movie.get('tmdbId'))
        
        col_post, col_info = st.columns([1, 2])
        with col_post:
            st.image(target_details['poster_url'], use_container_width=True)
        with col_info:
            st.markdown(f"## **{target_movie['clean_title']}**")
            st.markdown(f"⭐ **CineMatch Rating:** {target_movie['avg_rating']} / 5.0  ({target_movie['rating_count']} reviews)")
            st.markdown(f"📅 **Year:** {int(target_movie['year']) if not pd.isna(target_movie['year']) else 'N/A'}")
            
            # Show genres as pills
            genres_list = target_details['genres'] if target_details['genres'] else target_movie['genre_list']
            st.write("🎭 **Genres:**")
            for g in genres_list:
                st.markdown(f'<span class="genre-pill">{g}</span>', unsafe_allow_html=True)
                
            st.markdown(f"📝 **Overview:** \n{target_details['overview']}")
            
        st.write("---")
        st.markdown(f'<h2 class="section-header">Similar movies to {target_movie["clean_title"]}</h2>', unsafe_allow_html=True)
        
        # Get highly similar movies
        similar_movies = recommender.get_similar_movies(target_id, n_recommendations=15)
        
        if not similar_movies.empty:
            # Apply filters
            if selected_genres:
                for g in selected_genres:
                    similar_movies = similar_movies[similar_movies['genres'].str.contains(g, case=False, na=False)]
            similar_movies = similar_movies[similar_movies['avg_rating'] >= min_rating_filter]
            similar_movies = similar_movies[(similar_movies['year'] >= year_range[0]) & (similar_movies['year'] <= year_range[1])]
            
            render_movie_grid(similar_movies.head(8), is_recommendation=True, score_col='similarity')
        else:
            st.info("No similar movies found matching the filters.")

# --- Tab 3: Engine Diagnostics & Latent Space ---
with tab_analytics:
    st.markdown('<h2 class="section-header">Recommendation Engine Analytics & Metrics</h2>', unsafe_allow_html=True)
    
    col_metric1, col_metric2, col_metric3 = st.columns(3)
    
    with col_metric1:
        st.metric(
            label="SVD RMSE (Root Mean Squared Error)",
            value=f"{recommender.rmse:.4f}",
            delta="Lower is Better",
            delta_color="normal"
        )
    with col_metric2:
        st.metric(
            label="SVD MAE (Mean Absolute Error)",
            value=f"{recommender.mae:.4f}",
            delta="Lower is Better",
            delta_color="normal"
        )
    with col_metric3:
        st.metric(
            label="Total Dataset Ratings Loaded",
            value=f"{len(recommender.ratings_df):,}",
            delta="Collaborative Matrix Size"
        )
        
    st.write("---")
    
    col_desc, col_plot = st.columns([1, 1])
    
    with col_desc:
        st.markdown("### **How the ML Models Work**")
        st.markdown("""
        #### **1. Item-Item Collaborative Filtering**
        - CineMatch AI analyzes the rating vector of movies across all users.
        - Using **Cosine Similarity**, we measure the angular distance between movie rating arrays:
        $$\\text{similarity}(A, B) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|}$$
        - This forms a symmetric $N \\times N$ similarity map, helping find titles with identical rating profiles.
        
        #### **2. Matrix Factorization (Truncated SVD)**
        - User-Item matrix factorization decomposes the massive rating grid $R$ into two lower-rank matrices:
        $$R \\approx U \\Sigma V^T$$
        - $U$ represents **User Latent Vectors**, $V^T$ represents **Movie Latent Vectors**, representing intrinsic dimensions like "Action-packed", "Melancholy", or "Sci-Fi concepts".
        - SVD helps capture hidden preferences even when a user hasn't rated a specific movie.
        """)
        
    with col_plot:
        st.markdown("### **Cosine Similarity Visualization (Sub-matrix)**")
        st.markdown("This heatmap displays similarity coefficients between top-rated high-interaction movies.")
        
        # Plot sub-matrix of similarity coefficients
        popular_movies_list = recommender.movies_df.sort_values(by='rating_count', ascending=False).head(10)
        pop_ids = popular_movies_list['movieId'].values
        pop_titles = popular_movies_list['clean_title'].values
        
        # Build similarity sub-matrix
        sub_matrix = recommender.movie_similarity_df.loc[pop_ids, pop_ids]
        
        fig, ax = plt.subplots(figsize=(6, 5))
        # Custom sleek dark styling for visual wow
        fig.patch.set_facecolor('#0f111a')
        ax.set_facecolor('#0f111a')
        
        sns.heatmap(
            sub_matrix,
            xticklabels=pop_titles,
            yticklabels=pop_titles,
            cmap="rocket",
            annot=True,
            fmt=".2f",
            ax=ax,
            cbar=True,
            annot_kws={"size": 8, "weight": "bold", "color": "white"}
        )
        
        # Clean labels styling
        ax.tick_params(colors='white', which='both', labelsize=8)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.title("Cos-Similarity for Blockbusters", color='white', fontsize=12, pad=15)
        plt.tight_layout()
        
        st.pyplot(fig)
