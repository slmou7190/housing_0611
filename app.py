import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="房價分析",page_icon="🏪",
                   layout="wide")

st.title("🏪房價分析")
# load data
@st.cache_data
def load_data():
    df = pd.read_csv("boston_housing.csv")
    return df
df0 = load_data() #得到原始資料表

#左側Sidebar: 安排3個條件選取器
st.sidebar.write("### 房價特徵篩選器")

#條件A:房間數量
min_rm = int(df0['RM'].min())
max_rm = int(df0['RM'].max())
rm_num = st.sidebar.slider("選擇房間數量",min_rm, max_rm,
                           (min_rm,max_rm),step=1)

#條件B:最高犯罪率的上限
max_crim = float(df0['CRIM'].max())
crim_num = st.sidebar.slider("設定容許最高犯罪率",0.0, max_crim,
                             6.5)

#條件C:是否鄰近河邊
chas_ops = st.sidebar.selectbox("是否鄰近河邊", ["皆可", "是", "否"])

#右側顯示統計/篩選結果
df_ab = df0[
    (df0['RM']>=rm_num[0]) & (df0['RM']>=rm_num[1]) &
    (df0['CRIM']<=crim_num)
]
if chas_ops == "是":
    df_ab = df_ab[df_ab['CHAS']==1.0]
elif chas_ops == "否":
    df_ab = df_ab[df_ab['CHAS']==0.0]

#計算
total_num = len(df_ab)
avg_price = np.mean(df_ab['target']) if total_num>0 else 0
avg_crim = np.mean(df_ab['CRIM']) if total_num>0 else 0
#顯示結果
st.write("#### 符合條件的城鎮數", total_num)
st.write("#### 平均房價(萬美金)", avg_price)
st.write("#### 平均犯罪率", avg_crim)

st.markdown("---")#加上分隔線

#繪製圖表
st.subheader("房價特徵與分佈情形")
#防亂碼
plt.rcParams['font.family']=['Microsoft JhengHei', 'Arial', 'sans-serif']

#分二欄排列
col_chart1, col_chart2 = st.columns(2)
with col_chart1:
    st.write("### 📉 房間數量與房價關係 (散佈圖 + 趨勢線)")
    if total_num > 1:
        fig, ax = plt.subplots(figsize=(7, 5))
        x = df_ab['RM'].values
        y = df_ab['target'].values
        
        # 繪製真實數據點散佈圖
        ax.scatter(x, y, alpha=0.6, color='royalblue', edgecolors='k', label='Town Data')
        m, b = np.polyfit(x, y, 1)
        ax.plot(x, m*x + b, color='crimson', linewidth=2, label=f'Trendline (y={m:.2f}x+{b:.2f})')
        
        ax.set_xlabel('Average Number of Rooms (RM)')#圖表的部分不用中文
        ax.set_ylabel('Median Home Price in $1000s (Target)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig)
    else:
        st.info("目前的資料筆數不足以繪製散佈圖與趨勢線。")

with col_chart2:
    st.write("### 🏠 房價分佈狀況 (直方圖)")
    if total_num > 0:
        fig, ax = plt.subplots(figsize=(7, 5))
        # 繪製直方圖觀察房屋價格區間的分佈頻率
        ax.hist(df_ab['target'].values, bins=15, color='mediumaquamarine', 
                edgecolor='black', alpha=0.7)
        ax.set_xlabel('Median Home Price in $1000s')
        ax.set_ylabel('Frequency (Count)')
        ax.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig)
    else:
        st.info("目前無數據可顯示直方圖。")

st.markdown("---")
st.subheader("📋 篩選後的波士頓房價明細數據")
st.dataframe(df_ab, use_container_width=True)