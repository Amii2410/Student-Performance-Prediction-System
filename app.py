
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json
from validation import validate_student_input


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.html("""
<style>

.stApp {
    background-color: #0b1120;

    background-image:
        linear-gradient(
            rgba(11, 17, 32, 0.55),
            rgba(11, 17, 32, 0.75)
        ),
        url("https://images.pexels.com/photos/9159641/pexels-photo-9159641.jpeg?auto=compress&dpr=1&h=750&w=1260");

    background-size: cover;
    background-position: center center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1320px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

/* Hero Section */

.hero {
    background: linear-gradient(
        120deg,
        rgba(49, 46, 129, 0.92),
        rgba(67, 56, 202, 0.88),
        rgba(109, 40, 217, 0.85)
    );

    padding: 38px;
    border-radius: 22px;
    margin-bottom: 25px;
    border: 1px solid rgba(165, 180, 252, 0.30);

    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);

    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.20);
}

.hero h1 {
    color: #ffffff;
    font-size: 36px;
    font-weight: 750;
    margin: 8px 0 12px;
    padding: 0;
    letter-spacing: -1px;
}

.hero p {
    color: #e0e7ff;
    font-size: 15px;
    margin: 0;
    max-width: 750px;
    line-height: 1.7;
}

/* Model Performance Cards */

[data-testid="stMetric"] {
    background: rgba(19, 29, 48, 0.78);
    border: 1px solid rgba(165, 180, 252, 0.18);

    padding: 22px;
    border-radius: 16px;
    min-height: 115px;

    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);

    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);

    transition: transform 0.2s ease,
                border-color 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: rgba(129, 140, 248, 0.6);
}

[data-testid="stMetricLabel"] {
    color: #a5b4fc;
}

[data-testid="stMetricValue"] {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 700;
}

/* Student Input Form */

[data-testid="stForm"] {
    background: rgba(19, 29, 48, 0.82);
    border: 1px solid rgba(165, 180, 252, 0.20);
    border-radius: 18px;
    padding: 25px;

    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);

    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.18);
}

/* Prediction Button */

.stFormSubmitButton button {
    background: linear-gradient(
        100deg,
        #6366f1,
        #8b5cf6
    );

    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 650;

    transition: all 0.2s ease;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(
        100deg,
        #4f46e5,
        #7c3aed
    );

    color: white;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.40);
}

/* Prediction Result Card */

.result-card {
    background: rgba(19, 29, 48, 0.82);
    border: 1px solid rgba(165, 180, 252, 0.20);
    padding: 32px 24px;
    border-radius: 18px;
    text-align: center;

    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);

    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.18);
}

.result-title {
    color: #a5b4fc;
    font-weight: 600;
    font-size: 13px;
    margin-bottom: 26px;
    letter-spacing: 1px;
}

.result-card h3 {
    color: #f8fafc;
    font-size: 21px;
    margin-top: 15px;
}

/* Circular Performance Score */

.score-ring {
    width: 200px;
    height: 200px;
    margin: 10px auto 25px;
    border-radius: 50%;

    display: flex;
    align-items: center;
    justify-content: center;
}

.score-inner {
    background: #131d30;

    width: 170px;
    height: 170px;
    border-radius: 50%;

    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;

    box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.15);
}

.score-value {
    color: #ffffff;
    font-weight: 750;
    font-size: 44px;
    line-height: 1.2;
}

.score-unit {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 5px;
}

.result-description {
    color: #94a3b8;
    font-size: 14px;
    line-height: 1.7;
    margin: 8px 0;
}

.placeholder-ring {
    width: 200px;
    height: 200px;
    border: 13px solid #334155;
    border-radius: 50%;
    margin: 10px auto 25px;

    display: flex;
    align-items: center;
    justify-content: center;

    font-size: 44px;
    color: #94a3b8;
    box-sizing: border-box;
}

/* Additional Information */

[data-testid="stExpander"] {
    background: rgba(19, 29, 48, 0.80);
    border: 1px solid rgba(165, 180, 252, 0.18);
    border-radius: 12px;
    backdrop-filter: blur(14px);
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

h1, h2, h3, h4 {
    color: #f8fafc;
}

[data-testid="stCaptionContainer"] {
    color: #a5b4fc;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Responsive Layout */

@media (max-width: 640px) {

    .block-container {
        padding-top: 2rem;
    }

    .hero {
        padding: 22px;
    }

    .hero h1 {
        font-size: 27px;
    }

    [data-testid="stForm"] {
        padding: 15px;
    }

    [data-testid="stMetricValue"] {
        font-size: 22px;
    }

}

</style>
""")


# --------------------------------------------------
# LOAD TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).resolve().parent
        / "Models"
        / "student_performance_model.pkl"
    )

    return joblib.load(model_path)


try:
    model = load_model()

except Exception as error:

    st.error("Unable to load the trained model.")
    st.error(str(error))
    st.stop()


# --------------------------------------------------
# HEADER SECTION
# --------------------------------------------------

st.html("""
<div class="hero">

    <h1>🎓 Student Performance Predictor</h1>

    <p>
        Explore how academic habits, previous scores and lifestyle
        factors relate to student performance through machine
        learning-based predictions.
    </p>

</div>
""")


# --------------------------------------------------
# MODEL PERFORMANCE METRICS
# --------------------------------------------------

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric("Selected Model", "Linear Regression")

with metric2:
    st.metric("Test R² Score", "0.9884")

with metric3:
    st.metric("Mean Absolute Error", "1.647")

with metric4:
    st.metric("Training Records", "7,898")


st.write("")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# --------------------------------------------------
# VALIDATED PREDICTION FUNCTION
# --------------------------------------------------

def generate_prediction(payload):
    """Validate student inputs and return the prediction and profile."""
    validated_data = validate_student_input(payload)
    input_data = pd.DataFrame([validated_data])

    prediction = float(model.predict(input_data)[0])

    if not np.isfinite(prediction):
        raise ValueError("The model returned an invalid prediction.")

    prediction = float(np.clip(prediction, 10, 100))

    return {
        "score": round(prediction, 2),
        "hours": validated_data["Hours Studied"],
        "previous": validated_data["Previous Scores"],
        "sleep": validated_data["Sleep Hours"],
        "papers": validated_data["Sample Question Papers Practiced"],
        "activities": (
            "Yes" if validated_data["Extracurricular Activities"] == 1
            else "No"
        )
    }


def reject_duplicate_keys(pairs):
    """Reject repeated field names in uploaded JSON."""
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON field: {key}")
        data[key] = value
    return data


# --------------------------------------------------
# MAIN DASHBOARD LAYOUT
# --------------------------------------------------

input_col, result_col = st.columns(
    [1.35, 1],
    gap="large"
)


# --------------------------------------------------
# STUDENT INPUT SECTION
# --------------------------------------------------

with input_col:

    st.subheader("Student Profile")

    st.caption(
        "Enter the student's academic and lifestyle information."
    )

    with st.form("prediction_form"):

        st.markdown("#### Academic Information")

        hours_studied = st.slider(
            "Hours Studied",
            min_value=1,
            max_value=9,
            value=5,
            help="Number of hours spent studying."
        )

        previous_scores = st.slider(
            "Previous Scores",
            min_value=40,
            max_value=99,
            value=70,
            help="Previous academic examination score."
        )

        practice_papers = st.slider(
            "Sample Question Papers Practiced",
            min_value=0,
            max_value=9,
            value=4,
            help="Number of sample question papers completed."
        )

        st.divider()

        st.markdown("#### Lifestyle and Activities")

        sleep_hours = st.slider(
            "Sleep Hours",
            min_value=4,
            max_value=9,
            value=7,
            help="Number of hours spent sleeping."
        )

        activities = st.radio(
            "Extracurricular Activities",
            options=["Yes", "No"],
            horizontal=True,
            help="Whether the student participates in extracurricular activities."
        )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            type="primary",
            use_container_width=True
        )


    # Generate prediction from manual input

    if submitted:

        payload = {
            "Hours Studied": hours_studied,
            "Previous Scores": previous_scores,
            "Extracurricular Activities": 1 if activities == "Yes" else 0,
            "Sleep Hours": sleep_hours,
            "Sample Question Papers Practiced": practice_papers
        }

        st.session_state.prediction_result = None

        try:
            st.session_state.prediction_result = generate_prediction(payload)
            st.success("Input validation successful!")

        except ValueError as error:
            st.error(str(error).replace("\n", "\n\n"))

        except Exception:
            st.error("Prediction failed. Please check the input and try again.")


    # --------------------------------------------------
    # JSON FILE UPLOAD AND PREDICTION
    # --------------------------------------------------

    st.write("")

    with st.expander("Predict Using JSON File"):

        st.caption(
            "Download the sample JSON, edit the five inputs, "
            "and upload it to validate and predict. "
            "For extracurricular activities, use 1 for Yes or 0 for No."
        )

        sample_data = {
            "Hours Studied": 7,
            "Previous Scores": 85,
            "Extracurricular Activities": 1,
            "Sleep Hours": 8,
            "Sample Question Papers Practiced": 5
        }

        st.download_button(
            label="Download Sample JSON",
            data=json.dumps(sample_data, indent=4),
            file_name="sample_input.json",
            mime="application/json",
            use_container_width=True
        )

        uploaded_file = st.file_uploader(
            "Upload Student JSON File",
            type=["json"],
            help="Upload a JSON object with all five required fields (max 10 KB)."
        )

        if st.button("Validate and Predict", use_container_width=True):

            # Clear old results when a new prediction is attempted.
            st.session_state.prediction_result = None

            if uploaded_file is None:
                st.warning("Please upload a JSON file.")

            else:

                try:
                    if uploaded_file.size > 10240:
                        raise ValueError("JSON file must be 10 KB or smaller.")

                    payload = json.loads(
                        uploaded_file.getvalue(),
                        object_pairs_hook=reject_duplicate_keys
                    )

                    st.session_state.prediction_result = generate_prediction(
                        payload
                    )

                    st.success("JSON validated successfully. Prediction generated!")

                except (json.JSONDecodeError, UnicodeDecodeError):
                    st.error(
                        "Invalid JSON format. Please upload a correctly "
                        "formatted JSON file."
                    )

                except ValueError as error:
                    st.error(
                        "Validation failed:\n\n"
                        + str(error).replace("\n", "\n\n")
                    )

                except Exception:
                    st.error("An unexpected prediction error occurred.")


# --------------------------------------------------
# PREDICTION RESULT SECTION
# --------------------------------------------------

with result_col:

    st.subheader("Prediction Results")

    st.caption(
        "Estimated academic performance."
    )

    result = st.session_state.prediction_result


    # Before Prediction

    if result is None:

        st.html("""
        <div class="result-card">

            <div class="result-title">
                PREDICTED PERFORMANCE INDEX
            </div>

            <div class="placeholder-ring">
                —
            </div>

            <h3>Awaiting Prediction</h3>

            <div class="result-description">
                Complete the student profile or upload a valid JSON file
                to view the estimated result.
            </div>

        </div>
        """)


    # After Prediction

    else:

        score = result["score"]

        st.html(f"""
        <div class="result-card">

            <div class="result-title">
                PREDICTED PERFORMANCE INDEX
            </div>

            <div class="score-ring"
                style="background: conic-gradient(
                    #6366f1 0%,
                    #a78bfa {score}%,
                    #27364e {score}%,
                    #27364e 100%
                );">

                <div class="score-inner">

                    <div class="score-value">
                        {score:.2f}
                    </div>

                    <div class="score-unit">
                        out of 100
                    </div>

                </div>

            </div>

            <h3>Prediction Complete</h3>

            <div class="result-description">
                Estimated Performance Index based on
                the submitted student profile.
            </div>

        </div>
        """)


        st.write("")

        st.markdown("#### Submitted Profile")

        profile = pd.DataFrame({

            "Factor": [
                "Hours Studied",
                "Previous Scores",
                "Sleep Hours",
                "Practice Papers",
                "Extracurricular Activities"
            ],

            "Value": [
                f'{result["hours"]} hours',
                str(result["previous"]),
                f'{result["sleep"]} hours',
                str(result["papers"]),
                result["activities"]
            ]

        })

        st.dataframe(
            profile,
            hide_index=True,
            use_container_width=True
        )


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

st.write("")
st.divider()

with st.expander("About the Prediction Model"):

    st.markdown("""
    ### Model Overview

    **Linear Regression** was selected as the final
    machine learning model based on its cross-validation
    performance.

    The model predicts student academic performance
    using five input features.

    #### Input Features

    - Hours Studied
    - Previous Scores
    - Extracurricular Activities
    - Sleep Hours
    - Sample Question Papers Practiced

    #### Dataset Information

    - Original records: 10,000
    - Cleaned records: 9,873
    - Training records: 7,898
    - Testing records: 1,975

    #### Model Evaluation

    """)

    evaluation = pd.DataFrame({

        "Evaluation Metric": [
            "Mean Absolute Error (MAE)",
            "Mean Squared Error (MSE)",
            "Root Mean Squared Error (RMSE)",
            "R² Score"
        ],

        "Value": [
            1.6470,
            4.3059,
            2.0751,
            0.9884
        ]

    })

    st.dataframe(
        evaluation,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("""
    #### Limitations

    The model was trained using a synthetic student
    performance dataset. Its predictions are educational
    estimates and should not be used for real academic decisions.
    """)
