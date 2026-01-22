import os
import time
from typing import List, Optional

import pandas as pd
import streamlit as st
import plotly.express as px


DATA_PATH = os.path.join("Dataset", "Final_IMDB_Movies.csv")


def _standardize_column(name: str) -> str:
    return (
        name.strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")
    )


def _add_fallback_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map_candidates = {
        "title": ["title", "movie_title", "name"],
        "year": ["year", "release_year"],
        "genre": ["genre", "genres"],
        "director": ["director", "directors"],
        "actors": ["actors", "cast", "stars"],
        "imdb_rating": ["imdb_rating", "rating", "imdb_score"],
        "metascore": ["metascore", "meta_score"],
        "votes": ["votes", "imdb_votes"],
        "gross": ["gross", "box_office", "revenue"],
        "country": ["country", "countries"],
        "runtime": ["runtime", "duration"],
        "certificate": ["certificate", "content_rating", "rated"],
        "released": ["released", "release_date"],
        "language": ["language", "languages"],
    }

    existing = set(df.columns)
    for normalized, candidates in col_map_candidates.items():
        if normalized in existing:
            continue
        for candidate in candidates:
            if candidate in existing:
                df.rename(columns={candidate: normalized}, inplace=True)
                break
    return df


@st.cache_data(ttl=60, show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [_standardize_column(c) for c in df.columns]
    df = _add_fallback_columns(df)

    # Clean types where possible
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
    if "imdb_rating" in df.columns:
        df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce")
    if "metascore" in df.columns:
        df["metascore"] = pd.to_numeric(df["metascore"], errors="coerce")
    if "votes" in df.columns:
        df["votes"] = (
            df["votes"].astype(str).str.replace(",", "", regex=False).astype(float)
        )
    if "gross" in df.columns:
        df["gross"] = (
            df["gross"].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False)
        )
        df["gross"] = pd.to_numeric(df["gross"], errors="coerce")

    # Split genre into list for filtering
    if "genre" in df.columns and df["genre"].dtype == object:
        df["genre_list"] = df["genre"].fillna("").astype(str).str.split("|")
    else:
        df["genre_list"] = [[] for _ in range(len(df))]

    return df


def apply_filters(
    df: pd.DataFrame,
    years: Optional[List[int]] = None,
    genres: Optional[List[str]] = None,
    min_rating: Optional[float] = None,
    max_rating: Optional[float] = None,
    certificates: Optional[List[str]] = None,
) -> pd.DataFrame:
    mask = pd.Series([True] * len(df))

    if years and "year" in df.columns:
        mask &= df["year"].isin(years)
    if genres and "genre_list" in df.columns:
        mask &= df["genre_list"].apply(lambda g: any(x in g for x in genres))
    if min_rating is not None and "imdb_rating" in df.columns:
        mask &= df["imdb_rating"].fillna(-1) >= float(min_rating)
    if max_rating is not None and "imdb_rating" in df.columns:
        mask &= df["imdb_rating"].fillna(-1) <= float(max_rating)
    if certificates and "certificate" in df.columns:
        mask &= df["certificate"].isin(certificates)

    return df[mask]


def kpi_card(label: str, value: str, icon: str = "🎬"):
    """Enhanced KPI card with custom styling"""
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            text-align: center;
            margin-bottom: 1rem;
        ">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
            <div style="color: #ffffff; font-size: 0.9rem; font-weight: 600; margin-bottom: 0.5rem; text-transform: uppercase; letter-spacing: 1px;">{label}</div>
            <div style="color: #ffffff; font-size: 1.8rem; font-weight: 700;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def _format_indian_number(n: float) -> str:
    s = f"{int(round(n))}"
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts + [last3])


def _to_crore(n_inr: float) -> float:
    return n_inr / 10_000_000.0


def render_kpis(df: pd.DataFrame, inr_per_usd: float = 83.0):
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi_card("Movies", f"{len(df):,}", "🎬")
    with c2:
        if "imdb_rating" in df.columns and len(df) > 0:
            kpi_card("Avg IMDb", f"{df['imdb_rating'].mean():.2f}", "⭐")
        else:
            kpi_card("Avg IMDb", "-", "⭐")
    with c3:
        if "gross" in df.columns and len(df) > 0:
            total_usd = float(df["gross"].sum())
            total_inr = total_usd * float(inr_per_usd)
            crores = total_inr / 10_000_000.0
            kpi_card("Total Gross (₹)", f"₹ {_format_indian_number(total_inr)} (~{crores:.0f} Cr)", "💰")
        else:
            kpi_card("Total Gross (₹)", "-", "💰")
    with c4:
        if "votes" in df.columns and len(df) > 0:
            kpi_card("Total Votes", f"{df['votes'].sum():,.0f}", "👍")
        else:
            kpi_card("Total Votes", "-", "👍")


# Color palette for consistent theming
COLOR_PALETTE = [
    '#667eea', '#764ba2', '#f093fb', '#4facfe', '#00f2fe',
    '#43e97b', '#fa709a', '#fee140', '#30cfd0', '#330867',
    '#a8edea', '#fed6e3', '#ffecd2', '#fcb69f', '#ff9a9e'
]

def apply_chart_theme(fig, title: str = ""):
    """Apply consistent dark theme to all charts"""
    fig.update_layout(
        plot_bgcolor='rgba(0, 0, 0, 0.8)',
        paper_bgcolor='rgba(0, 0, 0, 0.9)',
        font=dict(family="Segoe UI, sans-serif", size=12, color="#ffffff"),
        title=dict(
            text=title,
            font=dict(size=20, color="#ffffff", family="Segoe UI, sans-serif", weight="bold"),
            x=0.5,
            xanchor='center'
        ) if title else None,
        xaxis=dict(
            gridcolor='rgba(255, 255, 255, 0.1)',
            linecolor='rgba(102, 126, 234, 0.5)',
            title_font=dict(size=14, color="#ffffff", weight="bold"),
            tickfont=dict(size=11, color="#ffffff")
        ),
        yaxis=dict(
            gridcolor='rgba(255, 255, 255, 0.1)',
            linecolor='rgba(102, 126, 234, 0.5)',
            title_font=dict(size=14, color="#ffffff", weight="bold"),
            tickfont=dict(size=11, color="#ffffff")
        ),
        legend=dict(
            bgcolor='rgba(0, 0, 0, 0.8)',
            bordercolor='rgba(102, 126, 234, 0.8)',
            borderwidth=2,
            font=dict(size=11, color="#ffffff")
        ),
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='rgba(0, 0, 0, 0.95)',
            bordercolor='rgba(102, 126, 234, 0.8)',
            font_size=12,
            font_color='#ffffff'
        )
    )
    return fig

def render_charts(df: pd.DataFrame):
    st.markdown("### 🎭 Genre Distribution")
    if "genre_list" in df.columns:
        exploded = df.explode("genre_list")
        # Build counts and ensure the category column is named 'genre'
        genre_counts = (
            exploded["genre_list"].value_counts().rename_axis("genre").reset_index(name="count")
        )
        fig = px.bar(
            genre_counts.head(20), 
            x="genre", 
            y="count", 
            text_auto=True,
            color="count",
            color_continuous_scale="Viridis"
        )
        fig.update_traces(
            marker=dict(line=dict(width=1, color='#667eea')),
            textfont=dict(size=11, color='#ffffff', family="Arial Black")
        )
        fig.update_layout(
            height=450, 
            xaxis_title="Genre", 
            yaxis_title="Number of Movies",
            showlegend=False
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Genre data not available")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 📈 Ratings Over Years")
        if "year" in df.columns and "imdb_rating" in df.columns:
            by_year = (
                df.dropna(subset=["year"]).groupby("year")["imdb_rating"].mean().reset_index()
            )
            if not by_year.empty:
                fig = px.line(
                    by_year,
                    x="year",
                    y="imdb_rating",
                    markers=True,
                    line_shape='spline'
                )
                fig.update_traces(
                    line=dict(width=3, color='#667eea'),
                    marker=dict(size=6, color='#f093fb')
                )
                fig.update_layout(
                    height=450,
                    xaxis_title="Year",
                    yaxis_title="Average IMDb Rating"
                )
                fig = apply_chart_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No rating data available for the selected filters")
        else:
            st.info("Year or rating not available")

    with c2:
        st.markdown("### 🎬 Top Directors by Average Rating")
        if "director" in df.columns and "imdb_rating" in df.columns:
            by_dir = (
                df.dropna(subset=["director"])
                .groupby("director")["imdb_rating"].mean()
                .reset_index()
                .sort_values("imdb_rating", ascending=False)
            )
            if not by_dir.empty:
                fig = px.bar(
                    by_dir.head(15),
                    x="director",   
                    y="imdb_rating",
                    color="imdb_rating",
                    color_continuous_scale="Plasma"
                )
                fig.update_traces(
                    marker=dict(line=dict(width=1, color='#667eea')),
                    texttemplate='%{y:.2f}',
                    textposition='outside',
                    textfont=dict(size=11, color='#ffffff', family="Arial")
                )
                fig.update_layout(
                    height=450,
                    xaxis_title="Director",
                    yaxis_title="Average IMDb Rating",
                    showlegend=False
                )
                fig = apply_chart_theme(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No director rating data for the selected filters")
        else:
            st.info("Director or rating not available")

    st.markdown("### 💰 Gross Revenue vs IMDb Rating")
    if "gross" in df.columns and "imdb_rating" in df.columns:
        scatter_df = df.dropna(subset=["gross", "imdb_rating"]).copy()
        try:
            fig = px.scatter(
                scatter_df,
                x="imdb_rating",
                y="gross",
                hover_data=[c for c in ["title", "year", "genre", "director"] if c in scatter_df.columns],
                trendline="ols",
                color="imdb_rating",
                color_continuous_scale="Viridis",
                size="gross",
                size_max=20
            )
        except Exception:
            fig = px.scatter(
                scatter_df,
                x="imdb_rating",
                y="gross",
                hover_data=[c for c in ["title", "year", "genre", "director"] if c in scatter_df.columns],
                color="imdb_rating",
                color_continuous_scale="Viridis",
                size="gross",
                size_max=20
            )
        fig.update_traces(
            marker=dict(line=dict(width=1, color='white'), opacity=0.7)
        )
        fig.update_layout(
            height=500, 
            xaxis_title="IMDb Rating", 
            yaxis_title="Gross Revenue (USD)",
            showlegend=False
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Gross or rating not available")

    st.markdown("### 🧠 Audience vs Critics: IMDb vs Metascore")
    if "imdb_rating" in df.columns and "metascore" in df.columns:
        score_df = df.dropna(subset=["imdb_rating", "metascore"]).copy()
        if not score_df.empty:
            corr = score_df["imdb_rating"].corr(score_df["metascore"])
            fig = px.scatter(
                score_df,
                x="imdb_rating",
                y="metascore",
                hover_data=[
                    c
                    for c in ["title", "year", "genre", "director"]
                    if c in score_df.columns
                ],
                color="year" if "year" in score_df.columns else None,
                color_continuous_scale="Plasma",
                trendline="ols",
                size="votes" if "votes" in score_df.columns else None,
                size_max=16,
            )
            fig.update_traces(marker=dict(line=dict(width=1, color="#ffffff"), opacity=0.75))
            fig.update_layout(
                height=500,
                xaxis_title="IMDb Rating (Audience)",
                yaxis_title="Metascore (Critics)",
                legend_title="Release Year" if "year" in score_df.columns else None,
                annotations=[
                    dict(
                        text=f"Correlation: {corr:.2f}",
                        xref="paper",
                        yref="paper",
                        x=0.01,
                        y=0.99,
                        xanchor="left",
                        yanchor="top",
                        showarrow=False,
                        font=dict(color="#ffffff", size=12, family="Segoe UI"),
                        bgcolor="rgba(0,0,0,0.5)",
                        bordercolor="#667eea",
                        borderwidth=1,
                        borderpad=6,
                    )
                ],
            )
            fig = apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Hover to see titles; bubble size shows votes when available. "
                "Trendline and correlation quantify alignment between audience and critics."
            )
        else:
            st.info("Not enough overlapping IMDb and Metascore data for this view")
    else:
        st.info("IMDb or Metascore not available")

    # Tabular Top Directors by Average Rating
    st.markdown("### 📊 Top Directors by Average Rating (Table)")
    if "director" in df.columns and "imdb_rating" in df.columns:
        by_dir_tbl = (
            df.dropna(subset=["director"]) 
            .groupby("director")["imdb_rating"].mean()
            .reset_index()
            .sort_values("imdb_rating", ascending=False)
            .rename(columns={"imdb_rating": "avg_imdb_rating"})
        )
        st.dataframe(
            by_dir_tbl.head(25), 
            use_container_width=True,
            height=400
        )
    else:
        st.info("Director or rating not available for table")

    st.divider()

    # ---------- Vertical pie-chart sections with right-side narrative ----------
    def pie_section(title: str, df_counts: pd.DataFrame, name_col: str, value_col: str, narrative: str, icon: str = "📊"):
        st.markdown(f"### {icon} {title}")
        col_chart, col_text = st.columns([2, 1])
        with col_chart:
            fig = px.pie(
                df_counts, 
                names=name_col, 
                values=value_col, 
                hole=0.4,
                color_discrete_sequence=COLOR_PALETTE
            )
            fig.update_traces(
                textposition='outside', 
                textinfo='percent+label',
                textfont=dict(size=11, color='#ffffff', family="Arial Black"),
                marker=dict(line=dict(width=3, color='#000000')),
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>',
                texttemplate='%{label}<br>%{percent}'
            )
            fig.update_layout(
                height=450,
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.05
                )
            )
            fig = apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
        with col_text:
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #1a1a1a 0%, #0d0d0d 100%);
                    padding: 1.5rem;
                    border-radius: 12px;
                    box-shadow: 0 2px 8px rgba(102, 126, 234, 0.3);
                    margin-top: 2rem;
                    height: fit-content;
                    border: 2px solid #667eea;
                ">
                    <p style="color: #ffffff; line-height: 1.8; font-size: 0.95rem; text-align: justify; font-weight: 500;">
                        {narrative}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        st.divider()

    def top_counts(df_in: pd.DataFrame, column: str, top_n: int = 10) -> pd.DataFrame:
        counts = (
            df_in[column]
            .fillna("Unknown")
            .astype(str)
            .str.split("|")
            .explode()
            .str.strip()
            .value_counts()
            .reset_index()
        )
        counts.columns = [column, "count"]
        if len(counts) > top_n:
            top = counts.iloc[:top_n].copy()
            other = pd.DataFrame({column: ["Other"], "count": [int(counts.iloc[top_n:]["count"].sum())]})
            counts = pd.concat([top, other], ignore_index=True)
        return counts

    # Language-wise distribution pie
    if "language" in df.columns:
        lang_counts = top_counts(df, "language", top_n=8)
        pie_section(
            "Language-wise Distribution",
            lang_counts,
            "language",
            "count",
            "This pie chart visualizes the distribution of movies by their primary language across the entire dataset. Larger slices represent languages that have a higher number of movies in the collection, providing insights into the linguistic diversity of the film industry. The chart helps identify dominant languages in cinema and can reveal cultural or regional trends in movie production. By applying filters for specific years or genres, users can observe how language distribution has evolved over time or varies across different film categories. The 'Other' category aggregates all less frequent languages, ensuring the chart remains readable while still accounting for the full dataset.",
            "🌍"
        )

    # Certificate/content rating distribution pie
    if "certificate" in df.columns:
        cert_counts = top_counts(df, "certificate", top_n=8)
        pie_section(
            "Certificate-wise Distribution",
            cert_counts,
            "certificate",
            "count",
            "This visualization breaks down movies by their content rating or certification categories, such as U/A, PG-13, R, and others, providing a clear view of the target audience maturity levels represented in the dataset. The chart helps stakeholders understand the distribution of age-appropriate content and can inform decisions about content strategy or audience targeting. By examining the relative sizes of each certificate category, viewers can identify which rating classifications dominate the collection. Combining this chart with rating filters allows for deeper analysis, such as exploring whether certain certificates correlate with higher or lower IMDb ratings. The 'Other' category groups together infrequent certification types to maintain chart clarity.",
            "🎫"
        )

    # Country distribution pie
    if "country" in df.columns:
        country_counts = top_counts(df, "country", top_n=8)
        pie_section(
            "Country-wise Distribution",
            country_counts,
            "country",
            "count",
            "This pie chart displays the geographic distribution of movie production countries, revealing which nations contribute most significantly to the film industry based on the dataset. The visualization highlights dominant production markets and can help identify regional trends in cinema, whether it's Hollywood's influence, Bollywood's presence, or emerging film industries from other countries. By applying year or genre filters, users can observe fascinating shifts in the country mix over time, such as the rise of international co-productions or the growing influence of specific regional markets. The chart provides valuable insights for understanding global cinema patterns and can inform decisions about content acquisition, distribution strategies, or market analysis. The 'Other' category aggregates countries with fewer movies to keep the visualization clean and readable.",
            "🌎"
        )

    # ---------- Highest IMDb by Genre (table + compact bar) ----------
    st.markdown("### 🏆 Highest IMDb Rating by Genre")
    if "genre_list" in df.columns and "imdb_rating" in df.columns:
        exploded = (
            df.explode("genre_list").dropna(subset=["genre_list"]).reset_index(drop=True)  # type: ignore
        )
        # Ensure a title column exists
        if "title" not in exploded.columns:
            if "name" in exploded.columns:
                exploded["title"] = exploded["name"]
            else:
                exploded["title"] = "Unknown"
        # Best per genre (single)
        best_idx = exploded.groupby("genre_list")["imdb_rating"].idxmax()
        best_rows = (
            exploded.loc[best_idx, ["genre_list", "title", "imdb_rating"]]
            .rename(columns={"genre_list": "genre", "title": "movie", "imdb_rating": "rating"})
            .sort_values("rating", ascending=False)
        )

        col_tbl, col_bar = st.columns([2, 1])
        with col_tbl:
            st.dataframe(
                best_rows.reset_index(drop=True), 
                use_container_width=True,
                height=400
            )
        with col_bar:
            fig = px.bar(
                best_rows.head(15), 
                x="rating", 
                y="genre", 
                orientation="h",
                color="rating",
                color_continuous_scale="Plasma"
            )
        fig.update_traces(
            marker=dict(line=dict(width=1, color='#667eea')),
            texttemplate='%{x:.2f}',
            textposition='outside',
            textfont=dict(size=11, color='#ffffff', family="Arial")
        )
        fig.update_layout(
            height=520, 
            xaxis_title="IMDb Rating", 
            yaxis_title="Genre",
            showlegend=False
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        # Top 3 per genre (handles ties, optional detailed view)
        st.markdown("\n")
        with st.expander("Show top 3 movies by rating for each genre", expanded=False):
            top3 = (
                exploded.sort_values(["genre_list", "imdb_rating"], ascending=[True, False])
                .groupby("genre_list")
                .head(3)[["genre_list", "title", "imdb_rating"]]
                .rename(columns={"genre_list": "genre", "title": "movie", "imdb_rating": "rating"})
            )
            st.dataframe(top3.reset_index(drop=True), use_container_width=True)
    else:
        st.info("Genre or rating not available for this view")

    st.divider()

    # ---------- Extra vertical sections to extend scroll ----------
    # Release decade pie
    if "year" in df.columns:
        decade_df = df.copy()
        decade_df["decade"] = (decade_df["year"].dropna().astype(float) // 10 * 10).astype("Int64").astype(str) + "s"
        dec_counts = (
            decade_df["decade"].fillna("Unknown").value_counts().reset_index()
        )
        dec_counts.columns = ["decade", "count"]
        pie_section(
            "Release Decade Distribution",
            dec_counts,
            "decade",
            "count",
            "This chart organizes movies by their release decade, providing a temporal perspective on when the majority of films in the dataset were produced. It helps identify prolific eras in cinema history, such as the golden age of Hollywood, the rise of international cinema, or modern streaming-era productions. By comparing decade distributions with average ratings, users can explore whether certain time periods produced higher quality films or if there are cyclical patterns in cinematic excellence. The visualization is particularly useful for understanding historical trends in movie production volume and can reveal shifts in industry activity across different decades. Applying genre or rating filters allows for more nuanced analysis, showing how specific film types or quality levels have evolved over time periods.",
            "📅"
        )

    # Runtime bucket pie
    if "runtime" in df.columns:
        buckets = pd.cut(
            pd.to_numeric(df["runtime"], errors="coerce"),
            bins=[0, 90, 120, 150, 10000],
            labels=["< 90m", "90-120m", "120-150m", "> 150m"],
            include_lowest=True,
        )
        rt_counts = pd.Series(buckets).value_counts().reset_index()
        rt_counts.columns = ["runtime_bucket", "count"]
        pie_section(
            "Runtime Bucket Distribution",
            rt_counts,
            "runtime_bucket",
            "count",
            "This pie chart categorizes movies into runtime buckets (less than 90 minutes, 90-120 minutes, 120-150 minutes, and over 150 minutes) to provide insights into typical movie lengths in the dataset. The visualization helps viewers understand the distribution of film durations, which is valuable for content planning, scheduling, and understanding industry standards for different types of productions. Shorter films might represent documentaries, comedies, or independent features, while longer films often indicate epic dramas, action blockbusters, or comprehensive storytelling. This information is particularly useful for streaming platforms, theaters, or content curators who need to plan watch time or programming slots. The chart can also reveal trends in storytelling length preferences across different eras or genres when combined with appropriate filters.",
            "⏱️"
        )

    # Votes bucket bar (quantiles)
    if "votes" in df.columns:
        q = pd.qcut(pd.to_numeric(df["votes"], errors="coerce"), q=5, duplicates="drop")
        vote_counts = pd.Series(q).value_counts().sort_index().reset_index()
        vote_counts.columns = ["votes_range", "count"]
        st.markdown("### 👍 Votes Distribution (Quintiles)")
        fig = px.bar(
            vote_counts, 
            x="votes_range", 
            y="count", 
            text_auto=True,
            color="count",
            color_continuous_scale="Viridis"
        )
        fig.update_traces(
            marker=dict(line=dict(width=1, color='#667eea')),
            textfont=dict(size=11, color='#ffffff', family="Arial Black")
        )
        fig.update_layout(
            height=450, 
            xaxis_title="Votes Range", 
            yaxis_title="Number of Movies",
            showlegend=False
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg, #1a1a1a 0%, #0d0d0d 100%);
                padding: 1rem;
                border-radius: 8px;
                margin-top: 1rem;
                border: 2px solid #667eea;
                box-shadow: 0 2px 4px rgba(102, 126, 234, 0.3);
            ">
                <p style="color: #ffffff; margin: 0; font-weight: 500;">
                    <strong style="color: #667eea;">💡 Insights:</strong> Higher vote ranges often correlate with wider audience reach. 
                    Combine with rating to study popularity vs quality.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # IMDb-based: Ratings vs Votes bubble chart by year
    st.markdown("### 📣 Popularity vs Quality: IMDb Rating vs Votes (by Year)")
    if "imdb_rating" in df.columns and "votes" in df.columns:
        rv_df = df.dropna(subset=["imdb_rating", "votes"]).copy()
        # Use full dataset as fallback if user filters remove all points
        if rv_df.empty:
            rv_df = df.copy()
        # Keep only positive vote counts for log scale; if none, switch to linear
        rv_df["votes"] = pd.to_numeric(rv_df["votes"], errors="coerce")
        has_positive = (rv_df["votes"] > 0).any()
        rv_df = rv_df[rv_df["votes"] > 0] if has_positive else rv_df
        # If year missing, fill with "Unknown"
        if "year" not in rv_df.columns:
            rv_df["year"] = "Unknown"
        rv_df["year"] = rv_df["year"].fillna("Unknown")
        if not rv_df.empty:
            fig = px.scatter(
                rv_df,
                x="imdb_rating",
                y="votes",
                color="year",
                size="votes",
                size_max=24,
                hover_data=[c for c in ["title", "year", "genre", "director"] if c in rv_df.columns],
                color_discrete_sequence=COLOR_PALETTE,
            )
            fig.update_traces(marker=dict(line=dict(width=0.8, color="#ffffff"), opacity=0.75))
            fig.update_layout(
                height=520,
                xaxis_title="IMDb Rating",
                yaxis_title="Votes (popularity)",
                legend_title="Release Year",
                yaxis_type="log" if has_positive else "linear",
            )
            fig = apply_chart_theme(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Bubble size reflects votes (popularity). Log scale on votes highlights both blockbusters and niche titles."
            )
        else:
            st.info("No usable IMDb rating and votes data to plot, even after fallback.")
    else:
        st.info("IMDb rating or votes not available for this view.")

    # Country-wise bar chart (top N)
    if "country" in df.columns:
        st.markdown("### 🗺️ Country-wise Distribution (Bar)")
        country_counts = (
            df["country"]
            .fillna("Unknown")
            .astype(str)
            .str.split("|")
            .explode()
            .str.strip()
            .value_counts()
            .reset_index()
        )
        country_counts.columns = ["country", "count"]
        top_n = 15
        if len(country_counts) > top_n:
            top = country_counts.iloc[:top_n].copy()
            other = pd.DataFrame(
                {"country": ["Other"], "count": [int(country_counts.iloc[top_n:]["count"].sum())]}
            )
            country_counts = pd.concat([top, other], ignore_index=True)

        fig = px.bar(
            country_counts,
            x="country",
            y="count",
            text_auto=True,
            color="count",
            color_continuous_scale="Viridis",
        )
        fig.update_traces(
            marker=dict(line=dict(width=1, color="#667eea")),
            textfont=dict(size=11, color="#ffffff", family="Arial Black"),
        )
        fig.update_layout(
            height=480,
            xaxis_title="Country",
            yaxis_title="Number of Movies",
            showlegend=False,
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    # Summary statistics bar chart
    st.markdown("### 📊 Overall Summary Stats (Filtered View)")
    summary_stats = []
    summary_stats.append({"metric": "Movies", "value": float(len(df))})
    if "imdb_rating" in df.columns and len(df) > 0:
        summary_stats.append({"metric": "Avg IMDb", "value": float(df["imdb_rating"].mean())})
    if "votes" in df.columns and len(df) > 0:
        median_votes = float(pd.to_numeric(df["votes"], errors="coerce").median())
        summary_stats.append({"metric": "Median Votes", "value": median_votes})
    if "gross" in df.columns and len(df) > 0:
        total_gross = float(pd.to_numeric(df["gross"], errors="coerce").sum())
        summary_stats.append({"metric": "Total Gross (USD)", "value": total_gross})

    if summary_stats:
        stats_df = pd.DataFrame(summary_stats)
        fig = px.bar(
            stats_df,
            x="metric",
            y="value",
            text_auto=".2s",
            color="metric",
            color_discrete_sequence=COLOR_PALETTE,
        )
        fig.update_traces(
            marker=dict(line=dict(width=1, color="#667eea")),
            textfont=dict(size=11, color="#ffffff", family="Arial Black"),
        )
        fig.update_layout(
            height=420,
            xaxis_title="Metric",
            yaxis_title="Value",
            showlegend=False,
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Derived from the currently filtered IMDB data.")
    else:
        st.info("No data available to compute summary statistics.")

    # Movies vs IMDb rating distribution (binned)
    st.markdown("### 🎯 SUMMARIZED Movies vs IMDb Rating (Distribution)")
    if "imdb_rating" in df.columns:
        rating_series = pd.to_numeric(df["imdb_rating"], errors="coerce")
        bins = list(range(0, 11))  # 0-10 integer buckets
        binned = pd.cut(rating_series, bins=bins, right=False, include_lowest=True)
        rating_counts = (
            binned.value_counts().sort_index().reset_index()
        )
        rating_counts.columns = ["rating_bin", "count"]
        rating_counts["rating_bin"] = rating_counts["rating_bin"].astype(str)

        fig = px.bar(
            rating_counts,
            x="rating_bin",
            y="count",
            text_auto=True,
            color="count",
            color_continuous_scale="Viridis",
        )
        fig.update_traces(
            marker=dict(line=dict(width=1, color="#667eea")),
            textfont=dict(size=11, color="#ffffff", family="Arial Black"),
        )
        fig.update_layout(
            height=420,
            xaxis_title="IMDb Rating Bin",
            yaxis_title="Number of Movies",
            showlegend=False,
        )
        fig = apply_chart_theme(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Shows how many movies fall into each 1-point IMDb rating band (filtered data).")

        # Tabular summary for rating distribution
        st.markdown("#### 📑 Summary Table: Movies vs IMDb Rating")
        table_df = rating_counts.rename(columns={"rating_bin": "IMDb rating band", "count": "Movies"})
        st.dataframe(table_df, use_container_width=True, height=360)
    else:
        st.info("IMDb rating not available to plot distribution.")


def sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    st.sidebar.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1.5rem;
            text-align: center;
        ">
            <h2 style="color: white; margin: 0; font-size: 1.5rem;">🎛️ Filters</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Auto refresh for near real-time updates
    st.sidebar.caption("🔄 Auto-refresh every 60s to pick up new data")
    st.sidebar.button("🔄 Refresh now", use_container_width=True, on_click=lambda: st.cache_data.clear())

    years = None
    if "year" in df.columns:
        years_available = sorted([int(y) for y in df["year"].dropna().unique()])
        years = st.sidebar.multiselect("Year", years_available)

    genres = None
    if "genre_list" in df.columns:
        all_genres = sorted({g for lst in df["genre_list"] for g in (lst or []) if g})
        genres = st.sidebar.multiselect("Genre", all_genres)

    min_rating, max_rating = None, None
    if "imdb_rating" in df.columns:
        rmin, rmax = float(df["imdb_rating"].min(skipna=True)), float(df["imdb_rating"].max(skipna=True))
        min_rating, max_rating = st.sidebar.slider(
            "IMDb rating range", min_value=0.0, max_value=10.0, value=(max(rmin, 0.0), min(rmax, 10.0)), step=0.1
        )

    certificates = None
    if "certificate" in df.columns:
        certificates = st.sidebar.multiselect(
            "Certificate",
            sorted([c for c in df["certificate"].dropna().unique()]),
        )

    inr_per_usd = st.sidebar.number_input("INR per USD (for gross conversion)", min_value=1.0, max_value=200.0, value=83.0, step=0.5)

    return (
        apply_filters(
            df,
            years=years,
            genres=genres,
            min_rating=min_rating,
            max_rating=max_rating,
            certificates=certificates,
        ),
        float(inr_per_usd),
    )


def main():
    st.set_page_config(
        page_title="IMDB Movies Dashboard", 
        layout="wide",
        page_icon="🎬",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for enhanced styling
    st.markdown(
        """
        <style>
        /* Main background - Dark/Black Theme */
        .stApp {
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 50%, #0d0d0d 100%);
        }
        
        /* Main content area */
        .main .block-container {
            background: rgba(0, 0, 0, 0.8);
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        }
        
        /* Header styling */
        h1 {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 3rem !important;
            font-weight: 700 !important;
            text-align: center;
            margin-bottom: 0.5rem !important;
        }
        
        /* Subheader styling */
        h3 {
            color: #ffffff !important;
            font-weight: 700 !important;
            margin-top: 2rem !important;
            margin-bottom: 1rem !important;
            padding-bottom: 0.5rem;
            border-bottom: 3px solid #667eea;
            text-shadow: 0 2px 4px rgba(102, 126, 234, 0.5);
        }
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d0d0d 0%, #1a1a1a 100%);
        }
        
        /* Sidebar labels and text */
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] .stMarkdown {
            color: #ffffff !important;
        }
        
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stSlider label,
        [data-testid="stSidebar"] .stNumberInput label {
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        
        /* Metric cards enhancement */
        [data-testid="stMetricValue"] {
            font-size: 1.5rem;
        }
        
        /* Divider styling */
        hr {
            border: none;
            height: 2px;
            background: linear-gradient(90deg, transparent, #667eea, transparent);
            margin: 2rem 0;
            box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(102, 126, 234, 0.4);
        }
        
        /* Dataframe styling */
        .dataframe {
            border-radius: 8px;
            overflow: hidden;
        }
        
        /* Info boxes */
        .stInfo {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-left: 4px solid #667eea;
            color: #ffffff !important;
            box-shadow: 0 0 15px rgba(102, 126, 234, 0.3);
        }
        
        .stInfo > div {
            color: #ffffff !important;
        }
        
        /* Caption styling */
        .stCaption {
            color: #b0b0b0 !important;
            font-weight: 500;
        }
        
        /* All text should be light */
        p, span, div, label {
            color: #ffffff !important;
        }
        
        /* Markdown text */
        .stMarkdown {
            color: #ffffff !important;
        }
        
        /* Dataframe styling for dark theme */
        .dataframe {
            background-color: #1a1a1a !important;
            color: #ffffff !important;
        }
        
        /* Expander styling */
        .streamlit-expanderHeader {
            background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
            border-radius: 8px;
            padding: 0.5rem;
            color: #ffffff !important;
            border: 1px solid #667eea;
        }
        
        .streamlit-expanderContent {
            background: #0d0d0d !important;
            color: #ffffff !important;
        }
        
        /* Input fields dark theme */
        .stSelectbox > div > div,
        .stSlider > div,
        .stNumberInput > div {
            background-color: #1a1a1a !important;
            color: #ffffff !important;
        }
        
        /* Text input dark theme */
        input, select, textarea {
            background-color: #1a1a1a !important;
            color: #ffffff !important;
            border-color: #667eea !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 2rem;">
            <h1 style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-size: 3rem;
                font-weight: 700;
                margin-bottom: 0.5rem;
            ">🎬 Cine graph - The visualization of top rated movies</h1>
            <p style="
                color: #b0b0b0;
                font-size: 1.1rem;
                font-style: italic;
                font-weight: 500;
            ">Interactive Analytics & Visualization Platform</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(
        '<p style="color: #b0b0b0; font-weight: 500; font-size: 0.95rem;">📊 Data source: Dataset/Final_IMDB_Movies.csv</p>',
        unsafe_allow_html=True
    )

    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at {DATA_PATH}. Please ensure the file exists.")
        return

    df = load_data(DATA_PATH)
    filtered, inr_per_usd = sidebar_filters(df)

    render_kpis(filtered, inr_per_usd)
    st.divider()
    render_charts(filtered)

    with st.expander("Preview data", expanded=False):
        st.dataframe(filtered.head(200), use_container_width=True)


if __name__ == "__main__":
    main()


