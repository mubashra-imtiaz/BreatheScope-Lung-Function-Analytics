"""Member 1: individual and bulk record entry."""
import pandas as pd
import streamlit as st


def render_entry():

    # Standardized BreatheScope columns
    columns = [
        "participant_id",
        "age",
        "sex",
        "race_ethnicity",
        "height_cm",
        "weight_kg",
        "bmi",
        "smoked_100_cigarettes",
        "current_smoking_frequency",
        "age_started_smoking",
        "age_last_smoked_regularly",
        "cigarettes_per_day_when_quit",
        "quit_smoking_duration",
        "quit_smoking_unit",
        "fev1",
        "fvc",
        "spirometry_status",
        "fev1_quality",
        "fvc_quality"
    ]

    # Columns that should contain numeric values
    numeric_columns = [
        col for col in columns
        if col not in ["participant_id", "quit_smoking_unit", "sex",
                       "race_ethnicity", "fev1_quality", "fvc_quality"]
    ]

    # Initialize session storage
    if "individual_entries" not in st.session_state:
        st.session_state.individual_entries = pd.DataFrame(
            columns=columns
        )

    if "bulk_entries" not in st.session_state:
        st.session_state.bulk_entries = pd.DataFrame(
            columns=columns
        )

    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []

    individual_tab, bulk_tab = st.tabs(["Individual Entry", "Bulk Entry"])

    # -----------------------------------------
    # TAB 2: INDIVIDUAL PARTICIPANT ENTRY
    # -----------------------------------------

    with individual_tab:

        st.subheader("Enter participant information")

        st.caption(
            "Enter the available information for one participant. "
            "You can leave unavailable values blank."
        )

        field_labels = {
            "participant_id": "Participant ID",
            "age": "Age",
            "sex": "Sex",
            "race_ethnicity": "Race / Ethnicity",
            "height_cm": "Height (cm)",
            "weight_kg": "Weight (kg)",
            "bmi": "BMI",
            "smoked_100_cigarettes": "Smoked 100 cigarettes",
            "current_smoking_frequency": "Current smoking frequency",
            "age_started_smoking": "Age started smoking",
            "age_last_smoked_regularly": "Age last smoked regularly",
            "cigarettes_per_day_when_quit": "Cigarettes per day when quit",
            "quit_smoking_duration": "Quit smoking duration",
            "quit_smoking_unit": "Quit smoking duration unit",
            "fev1": "FEV1",
            "fvc": "FVC",
            "spirometry_status": "Spirometry status",
            "fev1_quality": "FEV1 quality",
            "fvc_quality": "FVC quality"
        }

        with st.form("individual_entry_form"):

            st.markdown("**Participant details**")

            input_columns = st.columns(3)

            participant_values = {}

            for i, column in enumerate(columns):

                with input_columns[i % 3]:

                    participant_values[column] = st.text_input(
                        field_labels[column],
                        key=f"individual_{column}"
                    )

            submitted = st.form_submit_button(
                "Add Participant",
                width="stretch"
            )

            if submitted:

                if not any(
                    str(value).strip()
                    for value in participant_values.values()
                ):
                    st.warning(
                        "Please enter at least one participant value."
                    )

                else:

                    new_row = pd.DataFrame(
                        [participant_values],
                        columns=columns
                    )

                    for column in numeric_columns:
                        new_row[column] = pd.to_numeric(
                            new_row[column],
                            errors="coerce"
                        )

                    st.session_state.individual_entries = pd.concat(
                        [
                            st.session_state.individual_entries,
                            new_row
                        ],
                        ignore_index=True
                    )

                    st.success("Participant added successfully!")

        if not st.session_state.individual_entries.empty:

            st.markdown("**Entered participants**")

            st.dataframe(
                st.session_state.individual_entries,
                width="stretch",
                hide_index=True
            )

            st.caption(
                f"Participants entered: "
                f"{len(st.session_state.individual_entries)}"
            )

    # -----------------------------------------
    # TAB 3: BULK PARTICIPANT ENTRY
    # -----------------------------------------

    with bulk_tab:

        st.subheader("Enter multiple participants")

        st.caption(
            "Add participant records directly into the table. "
            "Use the plus button to add rows."
        )

        bulk_data = st.data_editor(
            st.session_state.bulk_entries,
            column_config={
                "participant_id": st.column_config.TextColumn(
                    "Participant ID"
                ),
                "quit_smoking_unit": st.column_config.TextColumn(
                    "Quit smoking duration unit"
                )
            },
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key="bulk_entry_editor"
        )

        if st.button(
            "Save Bulk Entries",
            width="stretch"
        ):

            bulk_data = bulk_data.copy()

            # Convert empty strings to missing values
            bulk_data = bulk_data.replace(r"^\s*$", pd.NA, regex=True)

            # Remove completely empty rows
            bulk_data = bulk_data.dropna(how="all")

            # Convert numeric columns
            for column in numeric_columns:
                bulk_data[column] = pd.to_numeric(
                    bulk_data[column],
                    errors="coerce"
                )

            st.session_state.bulk_entries = bulk_data.reset_index(
                drop=True
            )

            st.success(
                f"{len(bulk_data)} participant record(s) saved."
            )

        if not st.session_state.bulk_entries.empty:

            st.markdown("**Saved participant records**")

            st.dataframe(
                st.session_state.bulk_entries,
                width="stretch",
                hide_index=True
            )
