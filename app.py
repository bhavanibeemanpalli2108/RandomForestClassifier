import pickle

import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris


st.set_page_config(
    page_title="Iris Species Classification",
    layout="wide"
)

st.markdown(
    """
    <style>
    :root {
        --lavender-bg: #f7f1ff;
        --lavender-panel: #ffffff;
        --lavender-soft: #efe3ff;
        --lavender-mid: #b98cff;
        --lavender-strong: #7b3fe4;
        --lavender-text: #24123a;
    }

    .stApp {
        background: var(--lavender-bg);
        color: var(--lavender-text);
    }

    h1, h2, h3, p, label, span, div {
        color: var(--lavender-text);
    }

    [data-testid="stHeader"] {
        background: rgba(247, 241, 255, 0.92);
    }

    [data-testid="stMetric"],
    [data-testid="stDataFrame"],
    [data-testid="stNumberInput"] input,
    [data-baseweb="select"] > div,
    [data-testid="stTabs"] [role="tabpanel"] {
        background-color: var(--lavender-panel);
        border-color: #e3d2ff;
    }

    [data-testid="stMetric"] {
        border: 1px solid #e3d2ff;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 8px 22px rgba(123, 63, 228, 0.08);
    }

    [data-testid="stNumberInput"] input,
    [data-baseweb="select"] > div {
        border-radius: 8px;
    }

    .stRadio [role="radiogroup"] label {
        background: var(--lavender-soft);
        border: 1px solid #e3d2ff;
        border-radius: 8px;
        padding: 8px 12px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: var(--lavender-soft);
        border-radius: 8px 8px 0 0;
        color: var(--lavender-text);
        padding: 10px 14px;
    }

    .stTabs [aria-selected="true"] {
        background: var(--lavender-strong);
        color: #ffffff;
    }

    .stTabs [aria-selected="true"] p {
        color: #ffffff;
    }

    [data-testid="stMetricValue"] {
        color: var(--lavender-strong);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load model
with open('artifacts/model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load Iris dataset for user choices and visualizations
dataset = load_iris()

df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

df['species'] = dataset.target

feature_names = dataset.feature_names

target_names = dataset.target_names
species_options = ["All species", *target_names.tolist()]

sample_df = df.sample(
    n=min(150, len(df)),
    random_state=42
)

st.title("Iris Species Classification")
st.caption("Use a RandomForestClassifier on the Iris dataset to predict the species from flower measurements.")

input_tab, data_tab, visual_tab = st.tabs([
    "Prediction",
    "Data Preview",
    "Visualizations"
])

with input_tab:
    left_column, right_column = st.columns([0.9, 1.1])

    with left_column:
        st.subheader("Flower Measurements")

        input_mode = st.radio(
            "Input mode",
            ["Choose a dataset row", "Enter values manually"],
            horizontal=True
        )

        species_filter = st.selectbox(
            "Species filter",
            species_options,
            disabled=input_mode == "Enter values manually"
        )

        if species_filter == "All species":
            available_rows = df.index
        else:
            species_index = target_names.tolist().index(species_filter)
            available_rows = df[df['species'] == species_index].index

        selected_row = st.selectbox(
            "Dataset row",
            available_rows,
            format_func=lambda row_index: f"Row {row_index} | Actual species: {target_names[df.loc[row_index, 'species']]}",
            disabled=input_mode == "Enter values manually"
        )

        row_values = df.loc[selected_row, feature_names]
        use_dataset_row = input_mode == "Choose a dataset row"

        sepal_length = st.number_input(
            "Sepal length (cm)",
            min_value=float(df['sepal length (cm)'].min()),
            max_value=float(df['sepal length (cm)'].max()),
            value=float(row_values['sepal length (cm)']),
            step=0.1,
            key=f"sepal_length_{input_mode}_{selected_row}",
            disabled=use_dataset_row
        )

        sepal_width = st.number_input(
            "Sepal width (cm)",
            min_value=float(df['sepal width (cm)'].min()),
            max_value=float(df['sepal width (cm)'].max()),
            value=float(row_values['sepal width (cm)']),
            step=0.1,
            key=f"sepal_width_{input_mode}_{selected_row}",
            disabled=use_dataset_row
        )

        petal_length = st.number_input(
            "Petal length (cm)",
            min_value=float(df['petal length (cm)'].min()),
            max_value=float(df['petal length (cm)'].max()),
            value=float(row_values['petal length (cm)']),
            step=0.1,
            key=f"petal_length_{input_mode}_{selected_row}",
            disabled=use_dataset_row
        )

        petal_width = st.number_input(
            "Petal width (cm)",
            min_value=float(df['petal width (cm)'].min()),
            max_value=float(df['petal width (cm)'].max()),
            value=float(row_values['petal width (cm)']),
            step=0.05,
            key=f"petal_width_{input_mode}_{selected_row}",
            disabled=use_dataset_row
        )

    with right_column:
        st.subheader("Prediction Result")

        input_data = pd.DataFrame(
            [[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]],
            columns=feature_names
        )

        prediction = model.predict(input_data)[0]
        prediction_label = target_names[prediction]

        probabilities = model.predict_proba(input_data)[0]
        top_class_probability = max(probabilities)
        probability_df = pd.DataFrame(
            {
                "species": target_names,
                "probability": probabilities
            }
        )

        st.metric(
            "Predicted species",
            prediction_label
        )
        st.metric(
            "Confidence",
            f"{top_class_probability * 100:.1f}%"
        )

        if input_mode == "Choose a dataset row":
            actual_label = target_names[df.loc[selected_row, 'species']]
            st.metric(
                "Actual species",
                actual_label,
                delta="Correct" if actual_label == prediction_label else "Incorrect"
            )

        st.write("Selected input")
        st.dataframe(
            input_data,
            width='stretch',
            hide_index=True
        )

        st.write("Class probabilities")
        st.dataframe(
            probability_df,
            width='stretch',
            hide_index=True
        )

with data_tab:
    st.subheader("Iris Dataset Preview")
    display_df = df.copy()
    display_df['species_name'] = display_df['species'].map(lambda x: target_names[x])
    st.dataframe(display_df, use_container_width=True)

with visual_tab:
    st.subheader("Feature Overview")
    st.markdown("This section shows how the Iris features vary across the three species.")
    st.bar_chart(df[feature_names])
