import streamlit as st
import pandas as pd
import folium
from streamlit_folium import folium_static
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import numpy as np

st.set_page_config(
    page_title="地铁站点数据可视化分析",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #f0f9f0;
    }
    .stApp {
        background-color: #f0f9f0;
    }
    .css-18e3th9 {
        padding-top: 0rem;
    }
    .css-1d391kg {
        padding-top: 0rem;
    }
    div.block-container {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        color: #1b5e20;
    }
    .stSidebar {
        background-color: #e8f5e9;
    }
    .stButton>button {
        background-color: #4caf50;
        color: white;
    }
    .stButton>button:hover {
        background-color: #388e3c;
    }
    .stMetric {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric label {
        color: #2e7d32;
    }
    .stMetric div[data-testid="stMetricValue"] {
        color: #1b5e20;
    }
</style>
""", unsafe_allow_html=True)

CITY_COORDINATES = {
    '北京': (39.9042, 116.4074),
    '上海': (31.2304, 121.4737),
    '广州': (23.1291, 113.2644),
    '深圳': (22.5431, 114.0579),
    '武汉': (30.5928, 114.3055),
    '天津': (39.0842, 117.2009),
    '南京': (32.0603, 118.7969),
    '香港': (22.3193, 114.1694),
    '重庆': (29.4316, 106.9123),
    '杭州': (30.2741, 120.1551),
    '沈阳': (41.8057, 123.4315),
    '苏州': (31.2989, 120.5853),
    '佛山': (23.0219, 113.1211),
    '昆明': (25.0389, 102.7183),
    '西安': (34.3416, 108.9398),
    '郑州': (34.7466, 113.6254),
    '长沙': (28.2282, 112.9388),
    '宁波': (29.8683, 121.5440),
    '无锡': (31.4912, 120.3119),
    '青岛': (36.0671, 120.3826),
    '南昌': (28.6820, 115.8579),
    '福州': (26.0745, 119.2965),
    '东莞': (23.0207, 113.7518),
    '南宁': (22.8170, 108.3665),
    '合肥': (31.8206, 117.2272),
    '贵阳': (26.6470, 106.6302),
    '厦门': (24.4798, 118.0894),
    '哈尔滨': (45.8038, 126.5350),
    '石家庄': (38.0428, 114.5149),
    '成都': (30.5728, 104.0668),
    '大连': (38.9140, 121.6147),
    '长春': (43.8171, 125.3235),
}

LINE_COLORS = [
    '#e53935', '#1e88e5', '#43a047', '#ffb300', '#8e24aa',
    '#f4511e', '#00acc1', '#c0ca33', '#546e7a', '#ec407a',
    '#7e57c2', '#26a69a', '#ffa726', '#66bb6a', '#42a5f5',
    '#ef5350', '#ab47bc', '#29b6f6', '#ffa000', '#607d8b',
]

@st.cache_data
def load_data():
    df = pd.read_csv('subway.csv', header=None, names=['city', 'line', 'station'], encoding='gbk')
    return df

def get_city_stats(df):
    df_line = df.groupby(['city', 'line']).count().reset_index()
    df_city = df_line.groupby(['city']).agg({'line': 'count', 'station': 'sum'}).reset_index()
    df_city.columns = ['city', 'line_count', 'station_count']
    df_city = df_city.sort_values(by='line_count', ascending=False)
    return df_city, df_line

def get_station_stats(df):
    df_station = df.groupby(['city', 'station']).count().reset_index()
    df_station_city = df_station.groupby(['city']).count().reset_index()
    df_station_city = df_station_city[['city', 'station']]
    df_station_city.columns = ['city', 'unique_station_count']
    return df_station, df_station_city

def create_map_view(df, selected_city=None, selected_line=None, map_type='2D'):
    if selected_city and selected_city in CITY_COORDINATES:
        center_lat, center_lon = CITY_COORDINATES[selected_city]
        zoom = 11
    else:
        center_lat, center_lon = 35.0, 110.0
        zoom = 4
    
    if map_type == '2D':
        tiles = 'OpenStreetMap'
    else:
        tiles = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
        attr = 'Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community'
        m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles=tiles, attr=attr)
        folium.TileLayer('OpenStreetMap', name='2D地图').add_to(m)
        folium.LayerControl().add_to(m)
        return m
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles=tiles)
    
    if selected_city and selected_line:
        city_df = df[(df['city'] == selected_city) & (df['line'] == selected_line)]
        stations = city_df['station'].unique().tolist()
        line_color = LINE_COLORS[hash(selected_line) % len(LINE_COLORS)]
        
        if selected_city in CITY_COORDINATES:
            base_lat, base_lon = CITY_COORDINATES[selected_city]
            
            points = []
            for i, station in enumerate(stations):
                angle = (i / len(stations)) * 2 * 3.14159
                radius = 0.03 + (i % 3) * 0.01
                lat = base_lat + radius * np.cos(angle)
                lon = base_lon + radius * np.sin(angle)
                points.append((lat, lon))
                
                popup_html = f"""
                <div style="font-family: 'Microsoft YaHei', sans-serif; padding: 10px;">
                    <h4 style="color: #1b5e20; margin: 0 0 8px 0;">🚇 {station}</h4>
                    <p style="margin: 4px 0;"><strong>城市:</strong> {selected_city}</p>
                    <p style="margin: 4px 0;"><strong>线路:</strong> {selected_line}</p>
                </div>
                """
                folium.Marker(
                    [lat, lon],
                    popup=folium.Popup(popup_html, max_width=300),
                    tooltip=station,
                    icon=folium.Icon(color='green', icon='train', prefix='fa')
                ).add_to(m)
            
            if len(points) > 1:
                folium.PolyLine(
                    points,
                    color=line_color,
                    weight=4,
                    opacity=0.8,
                    popup=f"{selected_line} ({selected_city})"
                ).add_to(m)
    
    elif selected_city:
        city_df = df[df['city'] == selected_city]
        lines = city_df['line'].unique().tolist()
        
        if selected_city in CITY_COORDINATES:
            base_lat, base_lon = CITY_COORDINATES[selected_city]
            
            for line_idx, line in enumerate(lines):
                line_df = city_df[city_df['line'] == line]
                stations = line_df['station'].unique().tolist()
                line_color = LINE_COLORS[line_idx % len(LINE_COLORS)]
                
                angle_offset = (line_idx / len(lines)) * 2 * 3.14159
                radius_base = 0.04 + line_idx * 0.005
                
                points = []
                for i, station in enumerate(stations):
                    angle = angle_offset + (i / len(stations)) * 3.14159
                    radius = radius_base + (i % 2) * 0.01
                    lat = base_lat + radius * np.cos(angle)
                    lon = base_lon + radius * np.sin(angle)
                    points.append((lat, lon))
                    
                    popup_html = f"""
                    <div style="font-family: 'Microsoft YaHei', sans-serif; padding: 10px;">
                        <h4 style="color: #1b5e20; margin: 0 0 8px 0;">🚇 {station}</h4>
                        <p style="margin: 4px 0;"><strong>城市:</strong> {selected_city}</p>
                        <p style="margin: 4px 0;"><strong>线路:</strong> {line}</p>
                    </div>
                    """
                    folium.Marker(
                        [lat, lon],
                        popup=folium.Popup(popup_html, max_width=300),
                        tooltip=f"{station} ({line})",
                        icon=folium.Icon(color='green', icon='train', prefix='fa')
                    ).add_to(m)
                
                if len(points) > 1:
                    folium.PolyLine(
                        points,
                        color=line_color,
                        weight=3,
                        opacity=0.7,
                        popup=f"{line} - {len(stations)}站"
                    ).add_to(m)
    
    else:
        df_city, _ = get_city_stats(df)
        
        for _, row in df_city.iterrows():
            city = row['city']
            if city in CITY_COORDINATES:
                lat, lon = CITY_COORDINATES[city]
                line_count = row['line_count']
                station_count = row['station_count']
                
                popup_html = f"""
                <div style="font-family: 'Microsoft YaHei', sans-serif; padding: 10px;">
                    <h4 style="color: #1b5e20; margin: 0 0 8px 0;">🏙️ {city}</h4>
                    <p style="margin: 4px 0;"><strong>线路数量:</strong> {line_count} 条</p>
                    <p style="margin: 4px 0;"><strong>站点数量:</strong> {station_count} 个</p>
                </div>
                """
                
                folium.CircleMarker(
                    [lat, lon],
                    radius=10 + line_count * 0.5,
                    popup=folium.Popup(popup_html, max_width=300),
                    tooltip=city,
                    color='#2e7d32',
                    fill=True,
                    fill_color='#4caf50',
                    fill_opacity=0.7
                ).add_to(m)
    
    return m

def show_home_page(df):
    st.title("🚇 地铁站点数据可视化分析")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("城市数量", f"{df['city'].nunique()} 个")
    with col2:
        st.metric("线路数量", f"{df['line'].nunique()} 条")
    with col3:
        st.metric("站点总数", f"{len(df)} 个")
    with col4:
        unique_stations = df.groupby(['city', 'station']).ngroups
        st.metric("独立站点", f"{unique_stations} 个")
    
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("📊 各城市地铁线路数量")
        df_city, _ = get_city_stats(df)
        fig = px.bar(
            df_city.head(15),
            x='city',
            y='line_count',
            color='line_count',
            color_continuous_scale='Greens',
            labels={'city': '城市', 'line_count': '线路数量'},
            title='线路数量最多的15个城市'
        )
        fig.update_layout(plot_bgcolor='#f0f9f0', paper_bgcolor='#f0f9f0')
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("🏙️ 各城市站点数量分布")
        fig = px.bar(
            df_city.head(15),
            x='city',
            y='station_count',
            color='station_count',
            color_continuous_scale='Blues',
            labels={'city': '城市', 'station_count': '站点数量'},
            title='站点数量最多的15个城市'
        )
        fig.update_layout(plot_bgcolor='#f0f9f0', paper_bgcolor='#f0f9f0')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("🗺️ 全国地铁城市分布")
    m = create_map_view(df, map_type='2D')
    folium_static(m, width=1000, height=600)
    
    st.markdown("---")
    
    st.subheader("📋 数据预览")
    st.dataframe(df.head(20), use_container_width=True)

def show_statistics_page(df):
    st.title("📊 统计分析")
    st.markdown("---")
    
    df_city, df_line = get_city_stats(df)
    df_station, df_station_city = get_station_stats(df)
    
    tab1, tab2, tab3, tab4 = st.tabs(["城市统计", "线路统计", "站点分析", "命名特点"])
    
    with tab1:
        st.subheader("🏙️ 按城市统计")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("线路数量统计")
            fig = px.pie(
                df_city.head(10),
                values='line_count',
                names='city',
                title='Top 10 城市线路数量占比',
                color_discrete_sequence=px.colors.sequential.Greens_r
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("站点数量统计")
            fig = px.pie(
                df_city.head(10),
                values='station_count',
                names='city',
                title='Top 10 城市站点数量占比',
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.subheader("📋 城市详细数据")
        
        sort_option = st.selectbox(
            "排序方式",
            ["按线路数量降序", "按站点数量降序", "按城市名称"]
        )
        
        if sort_option == "按线路数量降序":
            display_df = df_city
        elif sort_option == "按站点数量降序":
            display_df = df_city.sort_values(by='station_count', ascending=False)
        else:
            display_df = df_city.sort_values(by='city')
        
        display_df = display_df.reset_index(drop=True)
        display_df.index = display_df.index + 1
        st.dataframe(display_df, use_container_width=True)
    
    with tab2:
        st.subheader("🚇 线路统计")
        
        df_line_stations = df_line.copy()
        df_line_stations = df_line_stations.sort_values(by='station', ascending=False)
        
        st.subheader("站点最多的线路")
        top_lines = df_line_stations.head(20)
        
        fig = px.bar(
            top_lines,
            x='station',
            y='line',
            color='station',
            color_continuous_scale='Greens',
            orientation='h',
            labels={'station': '站点数量', 'line': '线路', 'city': '城市'},
            title='站点最多的20条线路',
            hover_data=['city']
        )
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.subheader("📋 线路详细数据")
        
        df_line_display = df_line_stations.copy()
        df_line_display = df_line_display.rename(columns={'station': 'station_count'})
        df_line_display = df_line_display.reset_index(drop=True)
        df_line_display.index = df_line_display.index + 1
        st.dataframe(df_line_display, use_container_width=True)
    
    with tab3:
        st.subheader("🔍 站点搜索")
        
        search_term = st.text_input("输入站点名称关键词进行搜索:")
        
        if search_term:
            result = df[df['station'].str.contains(search_term, case=False)]
            if len(result) > 0:
                st.success(f"找到 {len(result)} 个匹配的站点记录")
                
                result_df = result[['city', 'line', 'station']].drop_duplicates()
                result_df = result_df.reset_index(drop=True)
                result_df.index = result_df.index + 1
                st.dataframe(result_df, use_container_width=True)
                
                st.markdown("---")
                st.subheader("📊 搜索结果统计")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    city_counts = result['city'].value_counts()
                    fig = px.bar(
                        x=city_counts.index,
                        y=city_counts.values,
                        color=city_counts.values,
                        color_continuous_scale='Greens',
                        labels={'x': '城市', 'y': '站点数量'},
                        title='各城市匹配站点数量'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    line_counts = result['line'].value_counts().head(10)
                    fig = px.pie(
                        values=line_counts.values,
                        names=line_counts.index,
                        title='匹配最多的10条线路',
                        color_discrete_sequence=px.colors.sequential.Blues_r
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(f"未找到包含 '{search_term}' 的站点")
        
        st.markdown("---")
        st.subheader("🔄 换乘站分析")
        
        station_counts = df.groupby(['city', 'station']).agg({'line': 'nunique'}).reset_index()
        station_counts = station_counts.rename(columns={'line': 'line_count'})
        transfer_stations = station_counts[station_counts['line_count'] > 1]
        transfer_stations = transfer_stations.sort_values(by='line_count', ascending=False)
        
        st.metric("换乘站总数", f"{len(transfer_stations)} 个")
        
        if len(transfer_stations) > 0:
            st.subheader("换乘最多的站点")
            top_transfer = transfer_stations.head(20)
            
            fig = px.bar(
                top_transfer,
                x='station',
                y='line_count',
                color='line_count',
                color_continuous_scale='Reds',
                labels={'station': '站点', 'line_count': '换乘线路数'},
                title='换乘线路最多的站点',
                hover_data=['city']
            )
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            st.subheader("📋 换乘站详细列表")
            transfer_stations = transfer_stations.reset_index(drop=True)
            transfer_stations.index = transfer_stations.index + 1
            st.dataframe(transfer_stations, use_container_width=True)
    
    with tab4:
        st.subheader("📝 地铁站命名特点分析")
        
        all_chars = []
        for station in df['station']:
            for char in station:
                if '\u4e00' <= char <= '\u9fff':
                    all_chars.append(char)
        
        char_counts = Counter(all_chars)
        top_chars = char_counts.most_common(20)
        
        st.subheader("地铁站名最常用的字")
        
        chars = [x[0] for x in top_chars]
        counts = [x[1] for x in top_chars]
        
        fig = px.bar(
            x=chars,
            y=counts,
            color=counts,
            color_continuous_scale='Greens',
            labels={'x': '汉字', 'y': '出现次数'},
            title='地铁站名最常用的20个汉字'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🚪 含'门'字的站点")
            door_stations = df[df['station'].str.contains('门')]
            door_by_city = door_stations.groupby('city')['station'].nunique().sort_values(ascending=False)
            
            st.metric("含'门'字的站点数", f"{door_stations['station'].nunique()} 个")
            
            if len(door_by_city) > 0:
                fig = px.bar(
                    x=door_by_city.index,
                    y=door_by_city.values,
                    color=door_by_city.values,
                    color_continuous_scale='Oranges',
                    labels={'x': '城市', 'y': '站点数量'},
                    title='各城市含"门"字的站点数量'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🛤️ 含'路'字的站点")
            road_stations = df[df['station'].str.contains('路')]
            road_by_city = road_stations.groupby('city')['station'].nunique().sort_values(ascending=False)
            
            st.metric("含'路'字的站点数", f"{road_stations['station'].nunique()} 个")
            
            if len(road_by_city) > 0:
                fig = px.bar(
                    x=road_by_city.index,
                    y=road_by_city.values,
                    color=road_by_city.values,
                    color_continuous_scale='Blues',
                    labels={'x': '城市', 'y': '站点数量'},
                    title='各城市含"路"字的站点数量'
                )
                st.plotly_chart(fig, use_container_width=True)

def show_city_overview_page(df):
    st.title("🏙️ 城市线路概览")
    st.markdown("---")
    
    cities = sorted(df['city'].unique())
    selected_city = st.selectbox("选择城市", cities, index=0)
    
    if selected_city:
        city_df = df[df['city'] == selected_city]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("线路数量", f"{city_df['line'].nunique()} 条")
        with col2:
            st.metric("站点总数", f"{len(city_df)} 个")
        with col3:
            unique_stations = city_df['station'].nunique()
            st.metric("独立站点", f"{unique_stations} 个")
        with col4:
            station_counts = city_df.groupby('station')['line'].nunique()
            transfer_count = len(station_counts[station_counts > 1])
            st.metric("换乘站", f"{transfer_count} 个")
        
        st.markdown("---")
        
        lines = sorted(city_df['line'].unique())
        
        st.subheader(f"🚇 {selected_city} 地铁线路列表")
        
        line_data = []
        for line in lines:
            line_df = city_df[city_df['line'] == line]
            stations = sorted(line_df['station'].unique())
            line_data.append({
                '线路名称': line,
                '站点数量': len(stations),
                '站点列表': '、'.join(stations)
            })
        
        line_df = pd.DataFrame(line_data)
        line_df = line_df.sort_values(by='站点数量', ascending=False)
        line_df = line_df.reset_index(drop=True)
        line_df.index = line_df.index + 1
        
        st.dataframe(line_df, use_container_width=True)
        
        st.markdown("---")
        
        selected_line = st.selectbox(f"选择 {selected_city} 的线路查看详情", ["全部"] + lines)
        
        if selected_line and selected_line != "全部":
            line_df = city_df[city_df['line'] == selected_line]
            stations = sorted(line_df['station'].unique())
            
            st.subheader(f"📋 {selected_line} 站点详情 ({len(stations)} 站)")
            
            cols = st.columns(3)
            for idx, station in enumerate(stations):
                with cols[idx % 3]:
                    st.markdown(f"""
                    <div style="
                        background-color: white;
                        padding: 10px;
                        border-radius: 8px;
                        margin: 5px 0;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                        border-left: 4px solid #4caf50;
                    ">
                        <span style="color: #1b5e20; font-weight: bold;">{idx + 1}.</span> {station}
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.subheader(f"📊 {selected_city} 各线路站点数量")
        
        line_counts = city_df.groupby('line').agg({'station': 'count'}).reset_index()
        line_counts = line_counts.sort_values(by='station', ascending=False)
        
        fig = px.bar(
            line_counts,
            x='line',
            y='station',
            color='station',
            color_continuous_scale='Greens',
            labels={'line': '线路', 'station': '站点数量'},
            title=f'{selected_city} 各线路站点数量分布'
        )
        st.plotly_chart(fig, use_container_width=True)

def show_map_page(df):
    st.title("🗺️ 地铁地图交互")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        cities = ["全部城市"] + sorted(df['city'].unique())
        selected_city = st.selectbox("选择城市", cities)
    
    with col2:
        if selected_city and selected_city != "全部城市":
            city_df = df[df['city'] == selected_city]
            lines = ["全部线路"] + sorted(city_df['line'].unique())
        else:
            lines = ["全部线路"]
        selected_line = st.selectbox("选择线路", lines)
    
    with col3:
        map_type = st.radio("地图类型", ["2D地图", "卫星图"], horizontal=True)
    
    st.markdown("---")
    
    city_param = selected_city if selected_city != "全部城市" else None
    line_param = selected_line if selected_line != "全部线路" else None
    
    if city_param and line_param:
        st.subheader(f"📍 {city_param} - {line_param} 线路图")
        
        city_df = df[(df['city'] == city_param) & (df['line'] == line_param)]
        stations = sorted(city_df['station'].unique())
        
        col_info, col_map = st.columns([1, 3])
        
        with col_info:
            st.metric("站点数量", f"{len(stations)} 站")
            
            st.markdown("### 📋 站点列表")
            for idx, station in enumerate(stations):
                st.markdown(f"""
                <div style="
                    background-color: white;
                    padding: 8px;
                    border-radius: 5px;
                    margin: 3px 0;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                    border-left: 3px solid #4caf50;
                ">
                    <span style="color: #1b5e20; font-weight: bold;">{idx + 1}.</span> {station}
                </div>
                """, unsafe_allow_html=True)
        
        with col_map:
            m = create_map_view(df, city_param, line_param, '2D' if map_type == '2D地图' else '卫星')
            folium_static(m, width=700, height=500)
    
    elif city_param:
        st.subheader(f"🏙️ {city_param} 地铁线路分布图")
        
        city_df = df[df['city'] == city_param]
        lines = sorted(city_df['line'].unique())
        
        col_info, col_map = st.columns([1, 3])
        
        with col_info:
            st.metric("线路数量", f"{len(lines)} 条")
            st.metric("站点总数", f"{len(city_df)} 个")
            
            st.markdown("### 🚇 线路列表")
            for line in lines:
                line_df = city_df[city_df['line'] == line]
                station_count = line_df['station'].nunique()
                st.markdown(f"""
                <div style="
                    background-color: white;
                    padding: 10px;
                    border-radius: 8px;
                    margin: 5px 0;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    border-left: 4px solid #4caf50;
                ">
                    <div style="font-weight: bold; color: #1b5e20;">{line}</div>
                    <div style="font-size: 12px; color: #666;">{station_count} 个站点</div>
                </div>
                """, unsafe_allow_html=True)
        
        with col_map:
            m = create_map_view(df, city_param, None, '2D' if map_type == '2D地图' else '卫星')
            folium_static(m, width=700, height=600)
    
    else:
        st.subheader("🗺️ 全国地铁城市分布图")
        
        m = create_map_view(df, None, None, '2D' if map_type == '2D地图' else '卫星')
        folium_static(m, width=1000, height=600)
        
        st.markdown("---")
        
        st.subheader("📊 城市地铁统计")
        df_city, _ = get_city_stats(df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(
                df_city,
                x='line_count',
                y='station_count',
                size='station_count',
                color='line_count',
                hover_name='city',
                color_continuous_scale='Greens',
                labels={'line_count': '线路数量', 'station_count': '站点数量'},
                title='城市线路数 vs 站点数'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.treemap(
                df_city,
                path=['city'],
                values='station_count',
                color='line_count',
                color_continuous_scale='Blues',
                title='各城市站点数量占比'
            )
            st.plotly_chart(fig, use_container_width=True)

def main():
    df = load_data()
    
    with st.sidebar:
        st.title("🚇 地铁分析系统")
        st.markdown("---")
        
        page = st.radio(
            "选择功能模块",
            ["🏠 首页", "📊 统计分析", "🏙️ 城市概览", "🗺️ 地图交互"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### 📋 数据信息")
        st.info(f"""
        - 城市: {df['city'].nunique()} 个
        - 线路: {df['line'].nunique()} 条
        - 站点: {len(df)} 个
        """)
    
    if page == "🏠 首页":
        show_home_page(df)
    elif page == "📊 统计分析":
        show_statistics_page(df)
    elif page == "🏙️ 城市概览":
        show_city_overview_page(df)
    elif page == "🗺️ 地图交互":
        show_map_page(df)

if __name__ == "__main__":
    main()
