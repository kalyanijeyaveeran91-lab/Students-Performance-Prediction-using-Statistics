import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import os

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.main{
    background-color:#f8f9fa;
}
h1,h2,h3{
    color:#1e3a8a;
}
.metric-card{
    background:white;
    padding:20px;
    border-radius:10px;
    box-shadow:0px 3px 10px rgba(0,0,0,0.1);
}
</style>
""",unsafe_allow_html=True)

# ================= TITLE =================
st.title("🎓 Student Performance Prediction Dashboard")
st.markdown("### Data Analytics & Machine Learning using Streamlit")

# ================= LOAD DATA =================
@st.cache_data
def load_data():
    df = pd.read_csv("StudentsPerformance.csv")
    return df

df = load_data()

# ================= SIDEBAR =================
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "🏠 Overview",
        "📊 Exploratory Data Analysis",
        "📈 Statistical Analysis",
        "🤖 Regression Model",
        "🎯 Live Prediction"
    ]
)

# ================= OVERVIEW =================
if page=="🏠 Overview":

    st.header("Dataset Overview")

    c1,c2,c3,c4=st.columns(4)

    with c1:
        st.metric("Students",len(df))

    with c2:
        st.metric("Columns",len(df.columns))

    with c3:
        st.metric("Average Math Score",
                  round(df["math score"].mean(),2))

    with c4:
        st.metric("Average Reading Score",
                  round(df["reading score"].mean(),2))

    st.subheader("Dataset")

    st.dataframe(df.head(10),use_container_width=True)

    st.subheader("Dataset Information")

    st.write(df.describe())

# ================= EDA =================
elif page=="📊 Exploratory Data Analysis":

    st.header("Exploratory Data Analysis")

    tab1,tab2,tab3=st.tabs(
        ["Distribution","Box Plot","Correlation"]
    )

    with tab1:

        option=st.selectbox(
            "Choose Score",
            [
                "math score",
                "reading score",
                "writing score"
            ]
        )

        fig=px.histogram(
            df,
            x=option,
            color="gender",
            marginal="box",
            title=f"{option} Distribution"
        )

        st.plotly_chart(fig,use_container_width=True)

    with tab2:

        fig=px.box(
            df,
            x="gender",
            y="math score",
            color="gender",
            title="Math Score by Gender"
        )

        st.plotly_chart(fig,use_container_width=True)

    with tab3:

        numeric=df[
            [
                "math score",
                "reading score",
                "writing score"
            ]
        ]

        fig=px.imshow(
            numeric.corr(),
            text_auto=True,
            color_continuous_scale="RdBu"
        )

        st.plotly_chart(fig,use_container_width=True)
# ================= STATISTICAL ANALYSIS =================
elif page=="📈 Statistical Analysis":

    st.header("Statistical Analysis")

    test = st.selectbox(
        "Select Statistical Test",
        [
            "T-Test",
            "ANOVA",
            "Chi-Square"
        ]
    )

    # ---------- T TEST ----------
    if test=="T-Test":

        st.subheader("T-Test : Math Score by Gender")

        male = df[df["gender"]=="male"]["math score"]
        female = df[df["gender"]=="female"]["math score"]

        t_stat,p_value = stats.ttest_ind(male,female)

        st.success(f"T Statistic : {t_stat:.4f}")
        st.success(f"P Value : {p_value:.6f}")

        if p_value < 0.05:
            st.info("There is a significant difference between male and female math scores.")
        else:
            st.info("There is no significant difference between male and female math scores.")

    # ---------- ANOVA ----------
    elif test=="ANOVA":

        st.subheader("ANOVA : Math Score by Parental Education")

        groups = [
            group["math score"].values
            for _,group in df.groupby("parental level of education")
        ]

        f_stat,p_value = stats.f_oneway(*groups)

        st.success(f"F Statistic : {f_stat:.4f}")
        st.success(f"P Value : {p_value:.6f}")

        if p_value < 0.05:
            st.info("There is a significant difference among education groups.")
        else:
            st.info("No significant difference among education groups.")

    # ---------- CHI SQUARE ----------
    else:

        st.subheader("Chi Square Test")

        table = pd.crosstab(
            df["gender"],
            df["test preparation course"]
        )

        chi2,p,dof,expected = stats.chi2_contingency(table)

        st.success(f"Chi Square : {chi2:.4f}")
        st.success(f"P Value : {p:.6f}")

        st.dataframe(table)


# ================= REGRESSION MODEL =================
elif page=="🤖 Regression Model":

    st.header("Student Performance Prediction")

    X = df.drop(["math score"],axis=1)

    X = pd.get_dummies(X,drop_first=True)

    y = df["math score"]

    x_train,x_test,y_train,y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = LinearRegression()

    model.fit(x_train,y_train)

    prediction = model.predict(x_test)

    r2 = r2_score(y_test,prediction)

    rmse = np.sqrt(mean_squared_error(y_test,prediction))

    c1,c2 = st.columns(2)

    with c1:
        st.metric("R² Score",round(r2,4))

    with c2:
        st.metric("RMSE",round(rmse,2))

    st.subheader("Actual vs Predicted")

    result = pd.DataFrame({
        "Actual":y_test.values,
        "Predicted":prediction
    })

    st.dataframe(result.head(20),use_container_width=True)

    fig = px.scatter(
        result,
        x="Actual",
        y="Predicted",
        trendline="ols",
        title="Actual vs Predicted"
    )

    st.plotly_chart(fig,use_container_width=True)

    if st.button("💾 Save Model"):

        joblib.dump(
            model,
            "student_performance_regression_model.pkl"
        )

        st.success("Model Saved Successfully!")
# ================= LIVE PREDICTION =================
elif page=="🎯 Live Prediction":

    st.header("🎯 Predict Student Math Score")

    try:
        model = joblib.load("student_performance_regression_model.pkl")

        gender = st.selectbox(
            "Gender",
            ["female","male"]
        )

        race = st.selectbox(
            "Race / Ethnicity",
            sorted(df["race/ethnicity"].unique())
        )

        education = st.selectbox(
            "Parental Level of Education",
            sorted(df["parental level of education"].unique())
        )

        lunch = st.selectbox(
            "Lunch",
            sorted(df["lunch"].unique())
        )

        preparation = st.selectbox(
            "Test Preparation Course",
            sorted(df["test preparation course"].unique())
        )

        reading = st.slider(
            "Reading Score",
            0,
            100,
            60
        )

        writing = st.slider(
            "Writing Score",
            0,
            100,
            60
        )

        if st.button("Predict Math Score", type="primary"):

            sample = pd.DataFrame({

                "gender":[gender],
                "race/ethnicity":[race],
                "parental level of education":[education],
                "lunch":[lunch],
                "test preparation course":[preparation],
                "reading score":[reading],
                "writing score":[writing]

            })

            sample = pd.get_dummies(sample)

            X = pd.get_dummies(
                df.drop(["math score"],axis=1),
                drop_first=True
            )

            sample = sample.reindex(
                columns=X.columns,
                fill_value=0
            )

            prediction = model.predict(sample)[0]

            st.success(
                f"🎓 Predicted Math Score : {prediction:.2f}"
            )

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prediction,
                axis={"range":[0,100]},
                title={"text":"Predicted Math Score"}
            ))

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except:

        st.error("Please train and save the model first from the Regression Model page.")


# ================= FOOTER =================

st.sidebar.markdown("---")

st.sidebar.info(
"""
### Student Performance Prediction

Developed using:

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-Learn
- Machine Learning
"""
)

st.markdown("---")

st.markdown(
"""
<center>

### 🎓 Student Performance Prediction Dashboard

Developed using **Python, Streamlit & Machine Learning**

</center>
""",
unsafe_allow_html=True
)