import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Tesla EV Analytics Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean, readable design
st.markdown("""
<style>
    /* Main background - clean white/light gray */
    .stApp {
        background: #f5f7fa;
        color: #333333;
    }
    
    /* Title styling */
    .dashboard-title {
        font-size: 3rem;
        font-weight: 800;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .dashboard-subtitle {
        text-align: center;
        color: #475569;
        font-size: 1.2rem;
        margin-bottom: 30px;
        font-weight: 500;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 2px solid #e2e8f0;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #1e3a8a;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        font-weight: 600;
        color: #475569;
    }
    
    /* Button styling */
    .stButton>button {
        background: #1e3a8a;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 30px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: #1e40af;
        transform: translateY(-2px);
    }
    
    /* Section headers */
    h2 {
        color: #1e3a8a;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('dataset_new.csv')
    return df

# Main app
def main():
    # Header
    st.markdown('<h1 class="dashboard-title">Tesla EV Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="dashboard-subtitle">Comprehensive Analysis of Tesla Electric Vehicle Performance & Deliveries</p>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    # Sidebar filters
    st.sidebar.markdown("## Filters & Controls")
    st.sidebar.markdown("---")
    
    # Year filter
    # Year filter
    min_year = int(df['year'].min())
    max_year = int(df['year'].max())
    
    selected_year_range = st.sidebar.slider(
        "Select Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        help="Filter data by year range"
    )
    
    # Model filter
    models = sorted(df['model'].unique())
    selected_models = st.sidebar.multiselect(
        "Select Models",
        options=models,
        default=models,
        help="Filter data by Tesla model"
    )
    
    # Filter data
    filtered_df = df[
        (df['year'] >= selected_year_range[0]) &
        (df['year'] <= selected_year_range[1]) &
        (df['model'].isin(selected_models))
    ]
    
    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Dataset Info")
    st.sidebar.info(f"""
    **Total Records:** {len(filtered_df)}  
    **Years:** {filtered_df['year'].min()} - {filtered_df['year'].max()}  
    **Models:** {', '.join(filtered_df['model'].unique())}
    """)
    
    # Key Metrics Row
    st.markdown("## Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_range = filtered_df['avg_ev_range_km'].mean()
        st.metric(
            label="Avg Range (km)",
            value=f"{avg_range:.0f}",
            delta=f"{(avg_range - df['avg_ev_range_km'].mean()):.0f} vs overall"
        )
    
    with col2:
        avg_price = filtered_df['avg_ev_price_usd'].mean()
        st.metric(
            label="Avg Price (USD)",
            value=f"${avg_price:,.0f}",
            delta=f"${(avg_price - df['avg_ev_price_usd'].mean()):,.0f} vs overall"
        )
    
    with col3:
        total_deliveries = filtered_df['total_estimated_deliveries'].sum()
        st.metric(
            label="Total Deliveries",
            value=f"{total_deliveries/1e9:.2f}B",
            delta="Estimated units"
        )
    
    with col4:
        total_co2_saved = filtered_df['total_co2_saved_tons'].sum()
        st.metric(
            label="CO₂ Saved (tons)",
            value=f"{total_co2_saved/1e9:.2f}B",
            delta="Environmental impact"
        )
    
    st.markdown("---")
    
    # Row 1: Time Series Analysis
    st.markdown("## Time Series Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        # Deliveries over time by model
        deliveries_by_year = filtered_df.groupby(['year', 'model'])['total_estimated_deliveries'].sum().reset_index()
        fig1 = px.line(
            deliveries_by_year,
            x='year',
            y='total_estimated_deliveries',
            color='model',
            title='Total Deliveries Over Time by Model',
            labels={'total_estimated_deliveries': 'Total Deliveries', 'year': 'Year'},
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa']
        )
        fig1.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            hovermode='x unified',
            title_font_size=16,
            title_font_color='#1e3a8a'
        )
        fig1.update_traces(line=dict(width=3))
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # CO2 Saved over time
        co2_by_year = filtered_df.groupby(['year', 'model'])['total_co2_saved_tons'].sum().reset_index()
        fig2 = px.area(
            co2_by_year,
            x='year',
            y='total_co2_saved_tons',
            color='model',
            title='CO₂ Saved Over Time by Model',
            labels={'total_co2_saved_tons': 'CO₂ Saved (tons)', 'year': 'Year'},
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa']
        )
        fig2.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            hovermode='x unified',
            title_font_size=16,
            title_font_color='#1e3a8a'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("---")
    
    # Row 2: Model Comparison
    st.markdown("## Model Comparison")
    col1, col2 = st.columns(2)
    
    with col1:
        # Average specs by model
        model_specs = filtered_df.groupby('model').agg({
            'avg_ev_range_km': 'mean',
            'avg_ev_battery_kwh': 'mean',
            'avg_top_speed_kmph': 'mean',
            'avg_acceleration_0_100_kmph': 'mean'
        }).reset_index()
        
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=model_specs['model'],
            y=model_specs['avg_ev_range_km'],
            name='Range (km)',
            marker_color='#1e3a8a',
            text=model_specs['avg_ev_range_km'].round(0),
            textposition='auto',
        ))
        fig3.add_trace(go.Bar(
            x=model_specs['model'],
            y=model_specs['avg_ev_battery_kwh'],
            name='Battery (kWh)',
            marker_color='#3b82f6',
            text=model_specs['avg_ev_battery_kwh'].round(0),
            textposition='auto',
        ))
        fig3.update_layout(
            title='Average Range & Battery Capacity by Model',
            barmode='group',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a',
            xaxis_title='Model',
            yaxis_title='Value'
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        # Performance metrics
        fig4 = go.Figure()
        fig4.add_trace(go.Bar(
            x=model_specs['model'],
            y=model_specs['avg_top_speed_kmph'],
            name='Top Speed (km/h)',
            marker_color='#1e3a8a',
            text=model_specs['avg_top_speed_kmph'].round(0),
            textposition='auto',
        ))
        fig4.add_trace(go.Bar(
            x=model_specs['model'],
            y=model_specs['avg_acceleration_0_100_kmph'],
            name='0-100 km/h (s)',
            marker_color='#3b82f6',
            text=model_specs['avg_acceleration_0_100_kmph'].round(2),
            textposition='auto',
        ))
        fig4.update_layout(
            title='Performance Metrics by Model',
            barmode='group',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a',
            xaxis_title='Model',
            yaxis_title='Value'
        )
        st.plotly_chart(fig4, use_container_width=True)
    
    st.markdown("---")
    
    # Row 3: Price & Efficiency Analysis
    st.markdown("## Price & Efficiency Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        # Price vs Range scatter
        fig5 = px.scatter(
            filtered_df,
            x='avg_ev_price_usd',
            y='avg_ev_range_km',
            color='model',
            size='avg_ev_battery_kwh',
            hover_data=['year', 'avg_efficiency_score'],
            title='Price vs Range Analysis',
            labels={
                'avg_ev_price_usd': 'Price (USD)',
                'avg_ev_range_km': 'Range (km)',
                'avg_ev_battery_kwh': 'Battery (kWh)'
            },
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa']
        )
        fig5.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a'
        )
        st.plotly_chart(fig5, use_container_width=True)
    
    with col2:
        # Efficiency score distribution
        fig6 = px.box(
            filtered_df,
            x='model',
            y='avg_efficiency_score',
            color='model',
            title='Efficiency Score Distribution by Model',
            labels={'avg_efficiency_score': 'Efficiency Score'},
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa']
        )
        fig6.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a',
            showlegend=False
        )
        st.plotly_chart(fig6, use_container_width=True)
    
    st.markdown("---")
    
    # Row 4: Advanced Metrics
    st.markdown("## Advanced Metrics")
    col1, col2 = st.columns(2)
    
    with col1:
        # Safety rating vs warranty
        fig7 = px.scatter(
            filtered_df,
            x='avg_safety_rating',
            y='avg_warranty_years',
            color='model',
            size='avg_ev_price_usd',
            title='Safety Rating vs Warranty Period',
            labels={
                'avg_safety_rating': 'Safety Rating',
                'avg_warranty_years': 'Warranty (years)',
                'avg_ev_price_usd': 'Price (USD)'
            },
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa']
        )
        fig7.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a'
        )
        st.plotly_chart(fig7, use_container_width=True)
    
    with col2:
        # Charging stations over time
        charging_by_year = filtered_df.groupby('year')['avg_charging_stations'].mean().reset_index()
        fig8 = px.line(
            charging_by_year,
            x='year',
            y='avg_charging_stations',
            title='Average Charging Stations Over Time',
            labels={'avg_charging_stations': 'Avg Charging Stations', 'year': 'Year'},
            markers=True
        )
        fig8.update_traces(
            line=dict(color='#1e3a8a', width=4),
            marker=dict(size=10, color='#3b82f6')
        )
        fig8.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a'
        )
        st.plotly_chart(fig8, use_container_width=True)
    
    st.markdown("---")
    
    # Row 5: Heatmap & Bar Chart
    st.markdown("## Correlation & Distribution Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        # Correlation heatmap with better contrast
        numeric_cols = ['avg_ev_battery_kwh', 'avg_ev_range_km', 'avg_ev_price_usd', 
                       'avg_efficiency_score', 'avg_top_speed_kmph', 'avg_safety_rating']
        corr_matrix = filtered_df[numeric_cols].corr()
        
        # Create annotations with better visibility
        annotations = []
        for i, row in enumerate(corr_matrix.index):
            for j, col in enumerate(corr_matrix.columns):
                annotations.append(
                    dict(
                        text=str(round(corr_matrix.iloc[i, j], 2)),
                        x=col,
                        y=row,
                        xref='x',
                        yref='y',
                        showarrow=False,
                        font=dict(size=13, color='white', family='Arial Black')
                    )
                )
        
        fig9 = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale=[[0, '#eff6ff'], [0.5, '#3b82f6'], [1, '#1e3a8a']],
            showscale=True,
            colorbar=dict(title="Correlation")
        ))
        
        fig9.update_layout(
            title='Feature Correlation Heatmap',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=10, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a',
            annotations=annotations,
            xaxis=dict(tickangle=-45)
        )
        st.plotly_chart(fig9, use_container_width=True)
    
    with col2:
        # Grouped bar chart - easier to read and explain
        deliveries_by_year_model = filtered_df.groupby(['year', 'model'])['total_estimated_deliveries'].sum().reset_index()
        
        fig10 = px.bar(
            deliveries_by_year_model,
            x='year',
            y='total_estimated_deliveries',
            color='model',
            title='Total Deliveries by Year and Model',
            labels={'total_estimated_deliveries': 'Total Deliveries', 'year': 'Year', 'model': 'Model'},
            color_discrete_sequence=['#1e3a8a', '#3b82f6', '#60a5fa'],
            barmode='group',

        )
        fig10.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(size=12, color='#1e3a8a'),
            title_font_size=16,
            title_font_color='#1e3a8a',
            xaxis_title='Year',
            yaxis_title='Total Deliveries',
            legend_title='Model',
            hovermode='x unified'
        )

        st.plotly_chart(fig10, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #1e3a8a; padding: 20px; background: white; border-radius: 10px; border: 2px solid #e2e8f0;'>
        <h4>Tesla EV Analytics Dashboard</h4>
        <p style='color: #475569;'>Built with Streamlit & Plotly | Data-driven insights for electric vehicle performance</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
