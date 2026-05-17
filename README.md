# 🎬 CineMatch AI: Intelligent Movie Recommendation System

[![Streamlit App](https://static.streamlit.io/badge_gradient.svg)](https://share.streamlit.io)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**CineMatch AI** is a state-of-the-art Movie Recommendation System web application built from the ground up using **Python**, **Machine Learning (Collaborative Filtering)**, and **Streamlit**. 

Designed with a premium dark cinematic aesthetic, this portfolio-ready application allows users to build a personal profile of rated movies, compute real-time personalized recommendations, explore similar content, and dissect recommendation accuracy and latent space diagnostics.

---

## ✨ Features

- **🏠 Personalized Recommendation Engine**: Uses Item-Item Collaborative Filtering to recommend movies based on a custom user rating profile (add 3+ movies to see the magic!).
- **🔍 Similar Movie Explorer**: Analyze a single movie's details (synopsis, ratings, genres, and poster fetched dynamically from the **TMDB API**) and explore titles with similar rating vectors.
- **📈 Latent Space Diagnostics (SVD)**: Analyzes the matrix factorizations of GroupLens MovieLens ratings with **Truncated SVD** and calculates standard performance metrics (**RMSE** and **MAE**).
- **🎨 Interactive Cosine Heatmap**: Renders heatmaps showcasing similarity coefficients between top-rated blockbusters.
- **⚡ Advanced Filtering**: Real-time side filters for Genre, Minimum Average Rating, and Release Year Range.
- **🌗 Native Responsive Design**: Fully optimized for mobile, tablet, and desktop screens with custom premium CSS and loading animations.

---

## 🛠️ Tech Stack & Algorithms

- **Frontend & App Framework**: Streamlit (with custom HTML/CSS injections)
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (Cosine Similarity, Truncated SVD, Train/Test splitting, Error Metrics)
- **Data Visualizations**: Matplotlib, Seaborn
- **API Fetcher**: Requests (TMDB Movie Database integration for dynamic posters and synopses)

---

## 📐 How the Recommendation Models Work

### 1. Item-Item Collaborative Filtering (Similarity Engine)
The system calculates the similarity between movie profiles using **Cosine Similarity** over the User-Item interaction matrix. 
$$\text{similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$
For personalized user recommendations, we predict the user's score for all unrated movies by computing a weighted average similarity relative to the movies they've rated:
$$\hat{R}_{u, i} = \frac{\sum_{j \in \text{Rated}} \text{similarity}(i, j) \times R_{u, j}}{\sum_{j \in \text{Rated}} |\text{similarity}(i, j)|}$$

### 2. Matrix Factorization via Truncated SVD
To handle sparse user-item interaction grids, CineMatch AI performs singular value decomposition (SVD):
$$R \approx U \Sigma V^T$$
Where:
- $U$ is a $U \times k$ user-to-concept alignment matrix (User Latent Features).
- $\Sigma$ represents the singular values (weights of concepts).
- $V^T$ is a $k \times M$ movie-to-concept alignment matrix (Movie Latent Features).

This reduces rating matrices into lower-dimensional dense vectors, allowing the model to detect deep latent tastes (e.g., preference for "gritty sci-fi thrillers") even with extremely sparse data.

---

## 📁 Project Structure

```directory
movie_prediction_system/
│
├── data/
│   ├── download_data.py      # Automated dataset downloader & unpacker
│   └── (MovieLens files are downloaded here: movies.csv, ratings.csv, links.csv)
│
├── src/
│   ├── __init__.py
│   ├── model.py              # ML recommendation engine (CF & SVD logic)
│   └── api.py                # TMDB API handler (falls back elegantly)
│
├── app.py                    # Streamlit web application & gorgeous UI
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
└── README.md                 # Project documentation
```

---

## 🚀 Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/movie_prediction_system.git
cd movie_prediction_system
```

### 2. Create and Activate a Virtual Environment
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Fetch the Dataset
Run the automated downloader script:
```bash
python3 data/download_data.py
```

### 5. Setup TMDB API Key (Optional, but highly recommended!)
1. Register for a free account at [The Movie Database (TMDB)](https://www.themoviedb.org/).
2. Navigate to your Profile Settings -> API to request a free developer API Key.
3. Create a `.env` file in the root folder based on `.env.example`:
   ```bash
   cp .env.example .env
   ```
4. Insert your API key:
   ```env
   TMDB_API_KEY=your_actual_api_key_here
   ```
*(Note: If no TMDB API key is found, the system falls back gracefully to a beautiful default cinematic mockup poster and generic description)*

### 6. Run the App Locally
```bash
streamlit run app.py
```

---

## ☁️ Deployment to Streamlit Cloud

This project is fully ready for deployment to **Streamlit Community Cloud**:
1. Push your project files (including `.gitignore` to exclude `venv/` and `data/` if needed, although keeping raw MovieLens data is fine since GroupLens data is downloaded automatically).
2. Go to [share.streamlit.io](https://share.streamlit.io) and link your GitHub repository.
3. In **Advanced Settings**, add your secret TMDB API Key:
   ```toml
   TMDB_API_KEY = "your_actual_api_key_here"
   ```
4. Click **Deploy**! The app will automatically run `requirements.txt` and launch.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

*Created for portfolio showcase, academic resumes, and professional demonstrations.*
